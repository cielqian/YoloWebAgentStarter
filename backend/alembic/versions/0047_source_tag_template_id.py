"""Source tags link to tag library templates by id (rename propagation).

Revision ID: 0047_source_tag_template_id
Revises: 0046_image_result_payloads
Create Date: 2026-12-03

标签库改名/枚举值变更实时传播(替代旧版按名字匹配导致的"新旧标签并存"):
- source_tags.template_id:数据源标签对标签库模板的软引用(无外键,自建标签为空);
- 存量数据按名字回填(tag_templates.name 全局唯一,子查询至多命中一行)。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0047_source_tag_template_id"
down_revision: str | None = "0046_image_result_payloads"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("source_tags", sa.Column("template_id", sa.String(64), nullable=True))
    op.execute("UPDATE source_tags SET template_id = (SELECT t.id FROM tag_templates t WHERE t.name = source_tags.name)")
    op.create_index("ix_source_tags_template_id", "source_tags", ["template_id"])


def downgrade() -> None:
    op.drop_index("ix_source_tags_template_id", table_name="source_tags")
    op.drop_column("source_tags", "template_id")
