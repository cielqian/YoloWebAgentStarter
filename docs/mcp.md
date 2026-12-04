# MCP Server 使用说明

本平台在现有 FastAPI 进程上挂载了一个 MCP（Model Context Protocol）Server，外部 MCP 客户端（ZCode、Claude Desktop、Cursor、MCP Inspector 等）可以直接使用平台的数据集/训练/模型/评估能力。设计背景与完整方案见 `docs/MCP改造.md`。

## 一、端点与架构

- **端点**：`http://<后端地址>:8000/mcp`，传输方式 streamable HTTP（JSON 响应，不依赖 SSE 长连接）。
- **同进程同状态**：MCP 与 Web API 共享同一数据库与训练队列——MCP 创建的训练任务会立刻出现在 Web 训练页。
- **只读 + 受管写入**：读工具直接查询；写工具（创建训练任务/评估/自动标注）只做参数校验与预检，真正执行依赖 **MCP 客户端侧的人工审批**（客户端弹窗确认后才创建任务）。
- **审计**：每次 `tools/call` 落一行到数据库表 `mcp_tool_calls`（工具名、类型、脱敏后的参数、状态、耗时、来源客户端），敏感键（api_key/token/password 等）入库前自动替换为 `[REDACTED]`。

## 二、配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `YWA_MCP_ENABLED` | `true` | 设为 `false` 时 `/mcp` 不挂载（返回 404） |
| `YWA_MCP_TOKEN` | 空 | 为空时不鉴权（本地 127.0.0.1 场景）；配置后所有 `/mcp` 请求必须带 `Authorization: Bearer <token>`，否则 401 |

docker-compose 部署时两条变量已透传，在 `.env` 里写 `YWA_MCP_TOKEN=...` 即可。**生产部署（绑内网 IP）建议配置 token。**

## 三、工具清单（v1，与内置 Agent MVP 工具面 1:1）

**只读（19 个）：**

| 分组 | 工具 |
|---|---|
| 数据集 | `global_summary`、`dataset_summary`、`dataset_quality_report`、`dataset_validate`、`dataset_readiness` |
| 训练 | `training_list`、`training_status`、`training_latest_result`、`training_logs`、`training_nodes`、`training_diagnose_failure` |
| 模型/评估 | `model_list`、`model_latest_for_dataset`、`model_get`、`model_compare`、`model_comparability`、`evaluation_list`、`evaluation_summary`、`evaluation_error_summary` |

连接后 `tools/list` 返回 22 个工具（19 只读 + 3 受管写入）。

**受管写入（3 个，客户端审批后执行）：**

| 工具 | 效果 |
|---|---|
| `create_training_task` | 创建训练任务（本地或远程节点），任务 ID 前缀 `train_` |
| `create_model_evaluation` | 对指定模型发起评估，前缀 `eval_` |
| `create_auto_annotation_task` | 对数据集发起自动标注，结果须人工审核，前缀 `auto_` |

参数 schema 与内置 Agent 工具完全一致（`tools/list` 的 `inputSchema` 即权威定义）。工具的 legacy 别名（如 `get_dataset`、`list_models`）不对外暴露。

## 四、客户端接入

### ZCode（HTTP MCP）

```json
{
  "mcpServers": {
    "yolowebagent": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp",
      "headers": { "Authorization": "Bearer <YWA_MCP_TOKEN>" }
    }
  }
}
```

### Claude Desktop（`claude_desktop_config.json`）

```json
{
  "mcpServers": {
    "yolowebagent": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp",
      "headers": { "Authorization": "Bearer <YWA_MCP_TOKEN>" }
    }
  }
}
```

未配置 token 时省略 `headers` 即可。

### MCP Inspector 调试

```bash
npx @modelcontextprotocol/inspector
# Transport 选 Streamable HTTP,URL 填 http://127.0.0.1:8000/mcp
# 配置了 token 时在 Authentication 里填 Bearer token
# 连接后 tools/list 应看到 22 个工具(19 只读 + 3 受管写入)
```

## 五、注意事项

- **写入工具跨重试不幂等**：MCP 客户端若在网络超时后自动重试 `tools/call`（写工具），可能创建出重复任务（MCP 层没有 Agent 审批流那样的预留任务 ID 幂等保护）。建议客户端对写工具失败后**先查询**（`training_list` / `evaluation_list`）确认是否已创建，再决定是否重试。
- 写入任务与 Web 页面同一套队列与状态：训练任务可在训练页查看进度，评估结果在模型详情页，自动标注结果须人工审核后才生效。
- 内置 Agent 的 LLM 对话流程不受影响；MCP 只是复用了同一工具层，两条通道的写入执行逻辑完全一致（`app/agent/write_execution.py`）。
