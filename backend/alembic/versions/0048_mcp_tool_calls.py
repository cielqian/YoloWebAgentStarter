"""MCP Server tool-call audit table.

Revision ID: 0048_mcp_tool_calls
Revises: 0047_source_tag_template_id
Create Date: 2026-12-04

MCP Server(挂载在 /mcp 的 streamable HTTP 端点)工具调用审计表:
每次 tools/call 落一行,记录工具名/类型、脱敏后的参数、执行状态与
来源客户端信息。只读与受管写入(经 MCP 客户端人工确认)均在此留痕。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0048_mcp_tool_calls"
down_revision: str | None = "0047_source_tag_template_id"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "mcp_tool_calls",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("tool_kind", sa.String(length=16), nullable=False),
        sa.Column("arguments_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, index=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("result_task_id", sa.String(length=64), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("client_name", sa.String(length=128), nullable=True),
        sa.Column("client_version", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint("tool_kind IN ('read', 'write')", name="ck_mcp_tool_call_kind"),
        sa.CheckConstraint("status IN ('ok', 'error')", name="ck_mcp_tool_call_status"),
    )


def downgrade() -> None:
    op.drop_table("mcp_tool_calls")
