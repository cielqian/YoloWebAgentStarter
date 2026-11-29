"""Test annotation point fields for status/reading datasets (升压站点位类测试).

Revision ID: 0045_test_annotation_point_fields
Revises: 0044_algorithm_service_algo_name
Create Date: 2026-11-29

点位类任务(附录N 4.1 设备状态识别):按标注框裁剪点位图逐点调用算法。
- status(状态识别:指示灯/压板/刀闸):标注 = 框 + 类别(状态名),复用现有列
- reading(读数识别:表计/红外温度):标注 = 框 + 类别(表计/点位名) + 期望读数,
  point_tolerance 为点位级容差(缺省用任务级 tolerance)
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import CheckConstraint, Column, DateTime, Float, Integer, String, Table, Text

from app.core.time import UTCDateTime

revision: str = "0045_test_annotation_point_fields"
down_revision: str | None = "0044_algorithm_service_algo_name"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _recreate() -> str:
    return "always" if op.get_bind().dialect.name == "sqlite" else "auto"


# test_datasets 现表结构(copy_from:SQLite 重建表才能改 CHECK 约束)
_TEST_DATASETS = Table(
    "test_datasets",
    sa.MetaData(),
    Column("id", String(64), primary_key=True),
    Column("name", String(255), nullable=False),
    Column("task_type", String(16), nullable=False),
    Column("source", String(16), nullable=False),
    Column("version", String(64), nullable=False),
    Column("purpose_tag", String(64), nullable=True),
    Column("status", String(16), nullable=False),
    Column("ftp_dir", String(1024), nullable=True),
    Column("notes", Text(), nullable=True),
    Column("image_count", Integer(), nullable=False),
    Column("class_count", Integer(), nullable=False),
    Column("marked_count", Integer(), nullable=False),
    Column("import_state", String(16), nullable=True),
    Column("import_progress", Float(), nullable=False),
    Column("import_message", Text(), nullable=True),
    Column("created_at", UTCDateTime(), nullable=False),
    Column("updated_at", UTCDateTime(), nullable=False),
    CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify')", name="ck_test_dataset_task_type"),
    CheckConstraint("source IN ('local', 'ftp')", name="ck_test_dataset_source"),
    CheckConstraint("status IN ('ready', 'annotating', 'locked')", name="ck_test_dataset_status"),
)

_OLD_TASK_TYPES = "('detect', 'segment', 'obb', 'classify')"
_NEW_TASK_TYPES = "('detect', 'segment', 'obb', 'classify', 'status', 'reading')"


def upgrade() -> None:
    with op.batch_alter_table("test_annotations", recreate=_recreate()) as batch:
        batch.add_column(sa.Column("expected_value", sa.Float(), nullable=True))
        batch.add_column(sa.Column("point_tolerance", sa.Float(), nullable=True))
    # 点位类任务类型放开 CHECK(SQLite 需整表重建,copy_from 给出现表结构)
    with op.batch_alter_table("test_datasets", recreate=_recreate(), copy_from=_TEST_DATASETS) as batch:
        batch.drop_constraint("ck_test_dataset_task_type", type_="check")
        batch.create_check_constraint("ck_test_dataset_task_type", f"task_type IN {_NEW_TASK_TYPES}")


def downgrade() -> None:
    with op.batch_alter_table("test_datasets", recreate=_recreate(), copy_from=_TEST_DATASETS) as batch:
        batch.drop_constraint("ck_test_dataset_task_type", type_="check")
        batch.create_check_constraint("ck_test_dataset_task_type", f"task_type IN {_OLD_TASK_TYPES}")
    with op.batch_alter_table("test_annotations", recreate=_recreate()) as batch:
        batch.drop_column("point_tolerance")
        batch.drop_column("expected_value")
