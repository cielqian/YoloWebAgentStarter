from __future__ import annotations

"""MCP 传输层:streamable HTTP 会话管理 + 可选 Bearer Token 校验。

以纯 ASGI 应用挂载到 FastAPI(app.mount("/mcp", ...)),与 Web API 共享
同一进程/数据库/训练队列。json_response=True 让所有响应走普通 JSON,
不依赖 SSE 长连接,便于反向代理与本地单用户场景。
"""

import hmac
from dataclasses import dataclass
from typing import Any

from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

Scope = dict[str, Any]
Receive = Any
Send = Any


@dataclass(frozen=True)
class McpRuntime:
    asgi_app: Any
    session_manager: StreamableHTTPSessionManager


def _header(scope: Scope, name: str) -> str | None:
    target = name.encode("latin-1")
    for key, value in scope.get("headers") or []:
        if key.lower() == target:
            return value.decode("latin-1")
    return None


def _authorized(scope: Scope, token: str) -> bool:
    provided = _header(scope, "authorization") or ""
    expected = f"Bearer {token}"
    return hmac.compare_digest(provided.strip(), expected)


async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
    body = b'{"error": "unauthorized"}'
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("latin-1")),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class McpRootPathMiddleware:
    """把无尾斜杠的 /mcp 重写为 /mcp/。

    Starlette 的 mount 对裸 ``/mcp`` 会 307 重定向到 ``/mcp/``,而多数 MCP 客户端
    (httpx/urllib)不会跟随 POST 的 307——必须在路由层之前原地重写。
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") == "/mcp":
            scope = dict(scope, path="/mcp/")
        await self.app(scope, receive, send)


def build_mcp_runtime(server: Server, *, token: str | None = None) -> McpRuntime:
    session_manager = StreamableHTTPSessionManager(app=server, json_response=True)

    async def asgi_app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        if token and not _authorized(scope, token):
            await _reject(scope, receive, send)
            return
        await session_manager.handle_request(scope, receive, send)

    return McpRuntime(asgi_app=asgi_app, session_manager=session_manager)


def configure_mcp(
    session_factory,
    storage,
    settings,
) -> McpRuntime | None:
    """按配置构建 MCP 运行时;未启用时返回 None。

    返回的 session_manager 必须在应用 lifespan 中以
    ``async with runtime.session_manager.run():`` 方式运行。
    """
    from app.mcp_server.catalog import build_mcp_catalog
    from app.mcp_server.server import build_mcp_server

    if not settings.mcp_enabled:
        return None
    catalog = build_mcp_catalog(session_factory, storage, settings)
    server = build_mcp_server(catalog)
    return build_mcp_runtime(server, token=settings.mcp_token)
