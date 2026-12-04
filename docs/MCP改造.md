# MCP Server 方案设计（YoloWebAgentStarter）

## 一、背景与目标

为项目对外提供一套 MCP（Model Context Protocol）服务，让 ZCode、Claude Desktop、Cursor 等外部 MCP 客户端能直接使用本平台的数据集/训练/模型/评估能力。已确认三个决策：**对外提供 MCP Server**、**挂载到现有 FastAPI（streamable HTTP）**、**只读 + 受管写入**（写入依赖 MCP 客户端侧的人工审批弹窗）。

**核心思路：最大程度复用现有 Agent MVP 工具层。** `app/agent/` 已有一套与传输无关的工具注册表（`AgentToolRegistry`，17 个只读工具 + 3 个受管写入工具，带 JSON Schema 参数定义、输出 bounding、preflight 校验），且 handler 是纯函数 `Callable[[Session, dict], dict]`，不依赖 FastAPI——MCP 层只需做协议适配，不重复实现业务逻辑。

## 二、架构

```
MCP 客户端（ZCode / Claude Desktop / Cursor / Inspector）
   │ streamable HTTP (JSON-RPC) → http://127.0.0.1:8000/mcp
   ▼
FastAPI app（现有 uvicorn 进程，同 DB 同队列，状态一致）
   └─ app.mount("/mcp") → mcp SDK StreamableHTTPSessionManager（+可选 Bearer Token 校验）
        │  list_tools / call_tool
        ▼
MCP catalog（backend/app/mcp_server/）
   ├─ 读工具：透传 AgentToolRegistry 的 read handler（输出 bounding 复用）
   └─ 写工具：normalize + preflight（复用 agent/write_tools.py）→ 共享执行器创建受管任务
        ▼
领域服务（TrainingService / ModelService / AutoAnnotationService / YoloEvaluationRunner）
   + 审计表 mcp_tool_calls（新 Alembic migration）
```

- **SDK**：官方 `mcp` Python SDK，用 low-level `mcp.server.lowlevel.Server` + `StreamableHTTPSessionManager`（`json_response=True`，进程内会话管理，lifespan 中 `session_manager.run()`）。不用 FastMCP 高层 API，因为它从函数签名推导 schema，会与 agent 注册表的 JSON Schema 产生两份来源；low-level 可直接把 `spec.parameters` 映射为 MCP `inputSchema`。
- **鉴权**：新增环境变量 `YWA_MCP_TOKEN`（默认空=不鉴权，本地 127.0.0.1 场景够用）；配置后 `/mcp` 请求须带 `Authorization: Bearer <token>`，否则 401。生产部署（绑内网 IP）建议配置。
- **配置**：`config.py` 新增 `mcp_enabled`（`YWA_MCP_ENABLED`，默认 true）、`mcp_token`（`YWA_MCP_TOKEN`，默认空）。

## 三、工具清单（v1，与 Agent MVP 工具面 1:1）

**只读（17 个，直接透传 agent registry handler）：**
- 数据集：`global_summary`、`dataset_summary`、`dataset_quality_report`、`dataset_validate`、`dataset_readiness`
- 训练：`training_list`、`training_status`、`training_latest_result`、`training_logs`、`training_nodes`、`training_diagnose_failure`
- 模型/评估：`model_list`、`model_latest_for_dataset`、`model_get`、`model_compare`、`model_comparability`、`evaluation_list`、`evaluation_summary`、`evaluation_error_summary`

**受管写入（3 个，客户端审批后执行）：**
- `create_training_task` → `TrainingService.create_task`（task_id 前缀 `train_`）
- `create_model_evaluation` → `ModelService.create_evaluation` + `YoloEvaluationRunner.start_task`（前缀 `eval_`）
- `create_auto_annotation_task` → `AutoAnnotationService.create_task`（前缀 `auto_`）

写入工具的执行路径：`normalize_write_payload`（Pydantic 重校验、剔除不可信字段）→ `preflight_write_payload`（任务类型匹配、模型族校验、split 非空等）→ 创建受管任务。registry 中的 legacy 别名（`expose_to_provider=False`）不暴露。

## 四、实现步骤

### 1. 抽取共享写入执行器（先做，降低重复）
- 新建 `backend/app/agent/write_execution.py`：把 `AgentService._execute_approved_payload`（service.py:956）中三个分支的派发逻辑抽为 `execute_write_payload(session, *, tool_name, payload, task_id, settings, training_service, model_service, evaluation_runner, auto_annotation_service) -> tuple[task_id, summary]`。
- `AgentService._execute_approved_payload` 改为薄封装调用它（审批回滚、幂等语义留在 AgentService）。现有 15+ 个 `test_agent_*` 测试保护此重构。

### 2. 数据模型 + 迁移
- `backend/app/core/models.py`：新增 `McpToolCall` 模型，字段：`id`（`new_id("mcp")`）、`tool_name`、`tool_kind`（CHECK read/write）、`arguments_json`（经 `agent/redaction.py::redact_tool_arguments` 脱敏）、`status`（CHECK ok/error）、`error_message`（脱敏后的通用错误）、`result_task_id`、`duration_ms`、`client_name`/`client_version`（来自 initialize 的 clientInfo，可空）、`created_at`（TimestampMixin）。
- 新建 `backend/alembic/versions/0041_mcp_tool_calls.py`，按 0040 的模式（String(64) 主键 + CheckConstraint + 中文 docstring）。审计行与工具执行同 session 一次 commit。

### 3. MCP 模块 `backend/app/mcp_server/`
- `catalog.py`：`build_mcp_catalog(storage, session_factory, settings, services...)`——用 `build_default_registry(...)`（同 `api/dependencies.py::get_agent_service` 的构造方式）构建 agent registry，遍历 `list_tools()` 生成 MCP 目录：read 项透传 handler；write 项包装「normalize → preflight → `execute_write_payload`（`new_id(reserved_id_prefix(tool))` 生成任务 ID）」，并微调 write 工具描述为「经 MCP 客户端人工确认后执行」。
- `server.py`：构建 low-level `Server("yolowebagent")`：
  - `@server.list_tools()`：目录 → `Tool(name, description, inputSchema=spec.parameters)`；
  - `@server.call_tool()`：查目录 → `anyio.to_thread.run_sync` 执行（handler 为同步 DB 调用）→ 返回 `[TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]`；域错误（`ValidationError`/`NotFoundError`）捕获后返回 `isError` 内容；全程写审计行。
- `transport.py`：`build_mcp_runtime(...)` 返回 `{asgi_app, session_manager}`——ASGI 包装层做可选 token 校验后委托 `StreamableHTTPSessionManager.handle_request`。
- `__init__.py` 导出公共入口。

### 4. 接线 `backend/app/main.py` + `config.py`
- `config.py`：新增 `mcp_enabled`、`mcp_token` 两个字段及 `from_env` 解析（带 clamp/strip，风格同现有字段）。
- `main.py::create_app`：`mcp_enabled` 时构造 catalog + server + session manager，`app.mount("/mcp", asgi_app)`；lifespan 中 `async with session_manager.run():` 包裹 yield（启动序列在迁移之后，与现有恢复逻辑并列）。

### 5. 依赖与部署
- `backend/requirements.txt`：新增 `mcp==<实现时锁定当前 1.x 稳定版>`（其依赖 pydantic≥2.8/starlette/anyio 4/httpx 0.27+/sse-starlette 与现栈兼容；实现时先 `pip install` 验证无冲突再锁版本）。
- `docker-compose.yml`：检查环境变量传递方式，若显式枚举则补 `YWA_MCP_ENABLED`/`YWA_MCP_TOKEN` 两条。
- `docs/mcp.md`：设计说明 + 工具清单 + 客户端接入示例（ZCode http MCP 配置、Claude Desktop `mcpServers` http 条目、`npx @modelcontextprotocol/inspector` 调试法）+ token 说明 + 「写入工具跨重试不幂等」注意事项。

### 6. 测试 `backend/tests/test_mcp_server.py`
沿用 `conftest.py::client` fixture 与 `test_agent_*` 模式（session_factory 播种 ORM + monkeypatch 外部 IO）：
- 目录构建：工具数量、legacy 别名排除、write 工具 schema 与 agent registry 一致；
- 写执行器：播种数据集后调用 `execute_write_payload` 创建训练任务（参照现有 agent 审批测试对 queue/service 的 stub 方式），验证受管任务落库 + 审计行；
- 审计：参数脱敏、错误路径记录 status=error；
- 配置：`mcp_enabled`/`mcp_token` 解析；token 校验 401；
- 传输冒烟：`with TestClient(create_app(settings))` 触发 lifespan，POST initialize → tools/list → tools/call `global_summary`（tmp SQLite 上跑迁移，速度可接受）。

## 五、验证

```bash
PYTHONPATH=backend .venv/Scripts/pytest.exe backend/tests   # 本机为 Windows，用 Scripts/ 而非 bin/
npm --prefix frontend test        # 前端无改动，回归确认
npm --prefix frontend run build
```
端到端手工验证：启动后端 → 用 MCP Inspector 或 ZCode 连 `http://127.0.0.1:8000/mcp` → tools/list 看到 20 个工具 → 调 `global_summary` → 配置 `YWA_MCP_TOKEN` 后验证 401 → 客户端审批弹窗确认后提交一个训练任务，Web 页训练列表可见，SQLite 中 `mcp_tool_calls` 有审计记录。

## 六、范围外（明确不做）

- 不暴露 source_dataset / algorithm_test / SAM 等超出 Agent MVP 边界的能力（后续版本可按同一 catalog 模式扩展）；
- v1 不做 MCP 资源（resources）、订阅、SSE 推送、服务端主动消息；
- 前端不改（MCP 状态/审计可视化、设置页 MCP 卡片留作后续）；
- Agent 内置 LLM 对话流程不受影响，仅抽取共享执行器。

## 七、实现状态（2026-12-04 完成）

- 已按本方案落地并提交；使用说明见 `docs/mcp.md`。
- 与本文差异：审计迁移实际编号为 **0048**（方案起草时为 0041，迁移序列已前移）；SDK 锁定 `mcp==1.12.4`；工具实际总数 **22 个**（只读 19 + 受管写入 3，正文第三节清单为准，文首"17 个"为起草时旧数）。
- 实现中发现并修复：Starlette mount 对裸 `/mcp` 会 307 重定向，多数 MCP 客户端不跟随 POST 307——`transport.py::McpRootPathMiddleware` 在路由层前原地重写为 `/mcp/`；未注册工具曾绕过审计错误路径（`server.py` 已让 get_tool 进入同一 try 记录 `status=error`）。
- 验证：`tests/test_mcp_server.py` 7 个用例（目录/执行器/审计/配置/401/传输冒烟+裸路径防回归）+ 真实 uvicorn 进程端到端（initialize → tools/list 22 → global_summary → 审计行落库）。