"""Algorithm service algo_name column; model_id becomes nullable (legacy only).

Revision ID: 0044_algorithm_service_algo_name
Revises: 0043_algorithm_service_deploy_log
Create Date: 2026-11-26

部署来源切换:新增算法服务改为填写「算法服务名」(SVN models/ 与 FTP
ipp/suanfa_ipp/ 下的算法目录名),部署时拉最新工程化代码 + FTP 模型覆盖;
不再关联平台模型记录,model_id 仅旧数据保留(nullable)。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0044_algorithm_service_algo_name"
down_revision: str | None = "0043_algorithm_service_deploy_log"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _recreate() -> str:
    return "always" if op.get_bind().dialect.name == "sqlite" else "auto"


def upgrade() -> None:
    with op.batch_alter_table("algorithm_services", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("algo_name", sa.String(255), nullable=True))
        batch.alter_column("model_id", existing_type=sa.String(128), nullable=True)


def downgrade() -> None:
    with op.batch_alter_table("algorithm_services", recreate=_recreate()) as batch:
        batch.alter_column("model_id", existing_type=sa.String(128), nullable=False)
        batch.drop_column("algo_name")
