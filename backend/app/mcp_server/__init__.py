"""MCP Server:把数据集/训练/模型能力以 MCP 协议暴露给外部客户端。

工具面与内置 Agent MVP 完全一致(复用 AgentToolRegistry):
- 只读工具直接透传 agent 的 read handler;
- 受管写入工具(normalize + preflight + 共享执行器)经 MCP 客户端的
  人工确认后创建受管任务。每次 tools/call 写入 mcp_tool_calls 审计。
"""

from app.mcp_server.catalog import McpCatalog, build_mcp_catalog
from app.mcp_server.server import build_mcp_server
from app.mcp_server.transport import McpRuntime, build_mcp_runtime, configure_mcp

__all__ = [
    "McpCatalog",
    "build_mcp_catalog",
    "build_mcp_server",
    "McpRuntime",
    "build_mcp_runtime",
    "configure_mcp",
]
