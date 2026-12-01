"""Per-image request/response payload columns for algorithm test results.

Revision ID: 0046_image_result_payloads
Revises: 0045_test_annotation_point_fields
Create Date: 2026-12-01

每图结果展示请求参数与回调结果:
- algorithm_test_image_results.request_payload:渲染后的调用请求(url/method/headers/body)
- algorithm_test_image_results.response_payload:同步应答体或附录N 回调体(原始 JSON)
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import JSON

revision: str = "0046_image_result_payloads"
down_revision: str | None = "0045_test_annotation_point_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _recreate() -> str:
    return "always" if op.get_bind().dialect.name == "sqlite" else "auto"


def upgrade() -> None:
    with op.batch_alter_table("algorithm_test_image_results", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("request_payload", JSON(), nullable=True))
        batch.add_column(sa.Column("response_payload", JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("algorithm_test_image_results", recreate=_recreate()) as batch:
        batch.drop_column("response_payload")
        batch.drop_column("request_payload")
