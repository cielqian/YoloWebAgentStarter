"""Appendix-N async callback support columns.

Revision ID: 0042_appendix_n_callback_columns
Revises: 0041_test_dataset_import_state
Create Date: 2026-11-25

附录N 异步协议支持:
- algorithm_test_image_results.request_id:回调按 requestId 关联每图调用
- test_images.normal_image_id:判别基准图(imageNormalUrlPath)
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0042_appendix_n_callback_columns"
down_revision: str | None = "0041_test_dataset_import_state"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _recreate() -> str:
    return "always" if op.get_bind().dialect.name == "sqlite" else "auto"


def upgrade() -> None:
    with op.batch_alter_table("algorithm_test_image_results", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("request_id", sa.String(length=64), nullable=True))
    op.create_index("ix_algo_test_image_results_request", "algorithm_test_image_results", ["request_id"])
    with op.batch_alter_table("test_images", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("normal_image_id", sa.String(length=64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("test_images", recreate=_recreate()) as batch:
        batch.drop_column("normal_image_id")
    op.drop_index("ix_algo_test_image_results_request", table_name="algorithm_test_image_results")
    with op.batch_alter_table("algorithm_test_image_results", recreate=_recreate()) as batch:
        batch.drop_column("request_id")
