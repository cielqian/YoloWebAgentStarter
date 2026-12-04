from __future__ import annotations

"""MCP low-level Server 组装:list_tools / call_tool 两个能力。

call_tool 在工作线程中执行(工具 handler 全部是同步 DB 调用),并把每次调用
写入 mcp_tool_calls 审计(参数与错误信息脱敏)。领域错误以异常抛出,
由 mcp SDK 转换为 isError=True 的 CallToolResult。
"""

import json
import logging
from time import monotonic
from typing import Any

import anyio.to_thread
from mcp.server.lowlevel import Server
from mcp.types import TextContent, Tool
from sqlalchemy.orm import sessionmaker

from app.agent.redaction import redact_text, redact_tool_arguments
from app.core.errors import DomainError
from app.core.ids import new_id
from app.core.models import McpToolCall
from app.mcp_server.catalog import McpCatalog

logger = logging.getLogger("ywa.mcp")

REDACTED = "[REDACTED]"


def _client_info(server: Server) -> tuple[str | None, str | None]:
    """从 initialize 握手取客户端标识;状态机不可用时留空。"""
    try:
        params = server.request_context.session.client_params
    except Exception:  # noqa: BLE001 - 无请求上下文/未初始化时忽略
        return None, None
    info = getattr(params, "clientInfo", None)
    if info is None:
        return None, None
    return getattr(info, "name", None), getattr(info, "version", None)


def _failure_message(exc: BaseException) -> str:
    if isinstance(exc, DomainError):
        return redact_text(f"{exc.error_code}: {exc.message}")
    # 未知异常不外泄细节,与 Agent 失败文案同一口径
    logger.exception("mcp tool call failed unexpectedly")
    return "mcp_tool_failed: internal error"


def build_mcp_server(catalog: McpCatalog) -> Server:
    server: Server = Server("yolowebagent-starter")
    session_factory = catalog.session_factory

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=spec.name,
                # 写工具向 MCP 客户端声明审批语义:客户端弹窗确认后平台才创建任务
                description=(
                    f"{spec.description} Execution creates a managed task after the MCP client's human approval."
                    if spec.kind == "write"
                    else spec.description
                ),
                inputSchema=spec.parameters,
            )
            for spec in catalog.list_tools()
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any] | None) -> list[TextContent]:
        started = monotonic()
        client_name, client_version = _client_info(server)
        record = McpToolCall(
            id=new_id("mcp"),
            tool_name=name,
            tool_kind="read",
            arguments_json=redact_tool_arguments(arguments),
            status="ok",
            duration_ms=0,
            client_name=client_name,
            client_version=client_version,
        )

        def execute() -> dict[str, Any]:
            with session_factory() as session:
                try:
                    # 工具不存在也走同一错误路径:审计行必须记录 status=error
                    spec = catalog.get_tool(name)
                    record.tool_kind = spec.kind
                    result = catalog.call_tool(session, name, arguments)
                    record.status = "ok"
                    record.result_task_id = result.get("task_id") if isinstance(result, dict) else None
                    return result
                except BaseException as exc:
                    session.rollback()
                    record.status = "error"
                    record.error_message = _failure_message(exc)
                    raise

        try:
            result = await anyio.to_thread.run_sync(execute)
        except BaseException as exc:
            record.duration_ms = int((monotonic() - started) * 1000)
            with session_factory() as session:
                session.add(record)
                session.commit()
            message = record.error_message or _failure_message(exc)
            # mcp SDK 会把 handler 抛出的异常转换为 isError=True 的 CallToolResult
            raise RuntimeError(message) from exc

        record.duration_ms = int((monotonic() - started) * 1000)
        with session_factory() as session:
            session.add(record)
            session.commit()
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, default=str))]

    return server
