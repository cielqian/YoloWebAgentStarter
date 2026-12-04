"""MCP Server 测试:目录构建、写执行器、审计、配置与传输冒烟。

沿用 test_agent_* 的模式:client fixture(tmp SQLite 跑迁移)播种数据,
monkeypatch 外部 IO;/mcp 冒烟走 TestClient 的 JSON-RPC。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.agent.write_execution import execute_write_payload
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationError
from app.main import create_app
from app.mcp_server.catalog import build_mcp_catalog

WRITE_TOOLS = {"create_training_task", "create_model_evaluation", "create_auto_annotation_task"}
INITIALIZE_PARAMS = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "pytest-mcp", "version": "1.0"},
}


def _png_bytes(color: str = "#4477aa", size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _prepared_dataset(client: TestClient) -> str:
    """可训练数据集:类别 + train/val 各一张已标注图片(训练预检要求)。"""
    dataset = client.post("/api/datasets", json={"name": "mcp-write", "task_type": "detect"}).json()
    dataset_id = dataset["id"]
    class_id = client.post(f"/api/datasets/{dataset_id}/classes", json={"name": "object"}).json()["id"]
    for split in ("train", "val"):
        uploaded = client.post(
            f"/api/datasets/{dataset_id}/images/upload",
            data={"split": split},
            # 内容随 split 变化,避免第二张被 md5 去重跳过
            files={"files": (f"{split}.png", _png_bytes(color="#22c55e" if split == "train" else "#f97316"), "image/png")},
        )
        image_id = uploaded.json()["items"][0]["id"]
        annotated = client.put(
            f"/api/datasets/{dataset_id}/images/{image_id}/annotations",
            json={"annotations": [{"type": "bbox", "class_id": class_id, "bbox": {"x": 5, "y": 5, "width": 25, "height": 20}}]},
        )
        assert annotated.status_code == 200, annotated.text
    return dataset_id


def _mcp_post(client: TestClient, payload: dict, session_id: str | None = None, headers_extra: dict | None = None):
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    if headers_extra:
        headers.update(headers_extra)
    return client.post("/mcp", content=json.dumps(payload), headers=headers)


def _audit_rows(client: TestClient):
    from sqlalchemy import select

    from app.core.models import McpToolCall

    with client.app.state.database.session_factory() as db:
        return list(db.scalars(select(McpToolCall).order_by(McpToolCall.created_at)))


# ---------------------------------------------------------------------------
# 配置解析
# ---------------------------------------------------------------------------


def test_mcp_config_from_env(monkeypatch):
    monkeypatch.setenv("YWA_MCP_ENABLED", "off")
    monkeypatch.setenv("YWA_MCP_TOKEN", "  tok  ")
    settings = Settings.from_env()
    assert settings.mcp_enabled is False
    assert settings.mcp_token == "tok"

    monkeypatch.setenv("YWA_MCP_ENABLED", "true")
    monkeypatch.delenv("YWA_MCP_TOKEN", raising=False)
    settings = Settings.from_env()
    assert settings.mcp_enabled is True
    assert settings.mcp_token is None


# ---------------------------------------------------------------------------
# 目录构建:与 agent registry 1:1,排除 legacy 别名
# ---------------------------------------------------------------------------


def test_catalog_mirrors_agent_registry(client):
    app = client.app
    catalog = build_mcp_catalog(app.state.database.session_factory, app.state.storage, app.state.settings)
    specs = catalog.list_tools()
    names = {spec.name for spec in specs}
    assert WRITE_TOOLS <= names
    assert "global_summary" in names

    # legacy 别名(与 LLM 提供方口径一致)不暴露
    hidden = [spec for spec in catalog.registry.list_tools() if not spec.expose_to_provider]
    assert hidden, "registry should still keep legacy aliases"
    assert all(spec.name not in names for spec in hidden)

    # write 工具 schema 与 agent registry 完全一致
    for name in WRITE_TOOLS:
        mcp_spec = catalog.get_tool(name)
        agent_spec = catalog.registry.get(name)
        assert mcp_spec.kind == "write"
        assert mcp_spec.parameters == agent_spec.parameters

    # 未注册工具统一 404 语义
    with pytest.raises(NotFoundError) as excinfo:
        catalog.get_tool("no_such_tool")
    assert excinfo.value.error_code == "mcp_tool_not_found"


# ---------------------------------------------------------------------------
# 共享写执行器(与 Agent 审批流同一段派发逻辑)
# ---------------------------------------------------------------------------


def test_execute_write_payload_creates_training_task(client, monkeypatch):
    monkeypatch.setattr("app.training.runtime.queue.training_queue.submit", lambda *args, **kwargs: None)
    dataset_id = _prepared_dataset(client)
    app = client.app
    factory = app.state.database.session_factory

    with factory() as session:
        task_id, summary = execute_write_payload(
            session,
            tool_name="create_training_task",
            payload={"dataset_id": dataset_id, "name": "mcp-train"},
            session_factory=factory,
            storage=app.state.storage,
        )
    assert task_id.startswith("train_")
    assert "已确认并创建训练任务" in summary

    from app.core.models import TrainingTask

    with factory() as session:
        task = session.get(TrainingTask, task_id)
        assert task is not None
        assert task.dataset_id == dataset_id


def test_execute_write_payload_rejects_unknown_tool(client):
    from app.core.models import TrainingTask  # noqa: F401  确认模型可导入即可

    factory = client.app.state.database.session_factory
    with factory() as session, pytest.raises(ValidationError) as excinfo:
        execute_write_payload(
            session,
            tool_name="delete_everything",
            payload={},
            session_factory=factory,
            storage=client.app.state.storage,
        )
    assert excinfo.value.error_code == "unsupported_agent_write_tool"


# ---------------------------------------------------------------------------
# 传输冒烟:initialize → tools/list → tools/call + 审计
# ---------------------------------------------------------------------------


def test_mcp_smoke_initialize_list_call(client):
    # 裸 /mcp 在路由层被重写为 /mcp/,不得 307 重定向(真实 MCP 客户端不跟随)
    no_redirect = client.post(
        "/mcp",
        content=json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": INITIALIZE_PARAMS}),
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
        follow_redirects=False,
    )
    assert no_redirect.status_code == 200, no_redirect.status_code

    init = _mcp_post(client, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE_PARAMS})
    assert init.status_code == 200, init.text
    session_id = init.headers.get("mcp-session-id")
    assert session_id, "streamable HTTP should issue a session id"

    # initialized 通知:无 id,不应报错
    notified = _mcp_post(client, {"jsonrpc": "2.0", "method": "notifications/initialized"}, session_id)
    assert notified.status_code == 202

    listed = _mcp_post(client, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, session_id)
    assert listed.status_code == 200, listed.text
    tool_names = {item["name"] for item in listed.json()["result"]["tools"]}
    assert WRITE_TOOLS <= tool_names
    assert "get_dataset" not in tool_names  # legacy 别名不暴露

    # 只读调用(无参数):成功路径落审计
    called = _mcp_post(
        client,
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "global_summary", "arguments": {}}},
        session_id,
    )
    assert called.status_code == 200, called.text
    result = called.json()["result"]
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert isinstance(payload, dict)

    # 未注册工具:isError 内容(领域错误码不外泄堆栈)
    missing = _mcp_post(
        client,
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
        session_id,
    )
    assert missing.status_code == 200
    assert missing.json()["result"]["isError"] is True
    assert "mcp_tool_not_found" in missing.json()["result"]["content"][0]["text"]

    # 合法参数里夹带密码值:错误路径落审计,且入库前值被脱敏
    # (工具 schema additionalProperties=false,额外键在 SDK 校验层就被拒,进不了审计;
    #  因此用合法键携带敏感值验证 redact_tool_arguments 的入库脱敏)
    leaky = _mcp_post(
        client,
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "dataset_summary", "arguments": {"dataset_id": "ds_x password=hunter2"}}},
        session_id,
    )
    assert leaky.status_code == 200
    assert leaky.json()["result"]["isError"] is True

    rows = _audit_rows(client)
    ok_rows = [row for row in rows if row.tool_name == "global_summary" and row.status == "ok"]
    assert ok_rows and ok_rows[0].tool_kind == "read"
    assert ok_rows[0].client_name == "pytest-mcp"
    assert ok_rows[0].client_version == "1.0"
    assert ok_rows[0].duration_ms >= 0
    leak_rows = [row for row in rows if row.tool_name == "dataset_summary" and row.status == "error"]
    assert leak_rows, "error path should be audited"
    assert "hunter2" not in json.dumps(leak_rows[0].arguments_json)
    assert "[REDACTED]" in leak_rows[0].arguments_json["dataset_id"]
    assert "dataset_not_found" in (leak_rows[0].error_message or "")
    unknown_rows = [row for row in rows if row.tool_name == "no_such_tool" and row.status == "error"]
    assert unknown_rows and "mcp_tool_not_found" in (unknown_rows[0].error_message or "")


# ---------------------------------------------------------------------------
# 鉴权与开关
# ---------------------------------------------------------------------------


def _isolate_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        project_root=Path(__file__).resolve().parents[2],
        data_dir=tmp_path / "data",
        import_root=tmp_path / "imports",
        database_url=f"sqlite:///{tmp_path / 'starter.db'}",
        **overrides,
    )


def test_mcp_token_rejects_without_bearer(tmp_path):
    settings = _isolate_settings(tmp_path, mcp_token="s3cret")
    initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE_PARAMS}
    with TestClient(create_app(settings)) as client:
        denied = _mcp_post(client, initialize)
        assert denied.status_code == 401
        wrong = _mcp_post(client, initialize, headers_extra={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        allowed = _mcp_post(client, initialize, headers_extra={"Authorization": "Bearer s3cret"})
        assert allowed.status_code == 200, allowed.text


def test_mcp_disabled_leaves_endpoint_absent(tmp_path):
    settings = _isolate_settings(tmp_path, mcp_enabled=False)
    with TestClient(create_app(settings)) as client:
        assert client.app.state.mcp_runtime is None
        response = _mcp_post(client, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE_PARAMS})
        assert response.status_code == 404
