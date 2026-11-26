"""Algorithm service deploy log column.

Revision ID: 0043_algorithm_service_deploy_log
Revises: 0042_appendix_n_callback_columns
Create Date: 2026-11-26

算法服务部署日志:记录部署管线各步骤(组包/上传/启动/健康探测)与异常,
与 agent 侧容器日志分开查看;失败时可直接看到部署阶段异常。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0043_algorithm_service_deploy_log"
down_revision: str | None = "0042_appendix_n_callback_columns"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _recreate() -> str:
    return "always" if op.get_bind().dialect.name == "sqlite" else "auto"


def upgrade() -> None:
    with op.batch_alter_table("algorithm_services", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("deploy_log", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("algorithm_services", recreate=_recreate()) as batch:
        batch.drop_column("deploy_log")
