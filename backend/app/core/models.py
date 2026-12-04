from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.core.time import UTCDateTime, utc_now


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, onupdate=utc_now, nullable=False)


class Dataset(Base, TimestampMixin):
    __tablename__ = "datasets"
    __table_args__ = (CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_dataset_task_type"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    task_type: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    # pose 数据集的骨架配置：kpt_count / kpt_dim / kpt_names / skeleton；其余任务为 NULL。
    pose_config_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    class_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # 数据集压缩包异步导入状态：None=正常，importing/completed/failed
    import_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    import_progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    import_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    classes: Mapped[list["ClassLabel"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    images: Mapped[list["ImageItem"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    annotations: Mapped[list["Annotation"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    training_profiles: Mapped[list["TrainingProfile"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    training_tasks: Mapped[list["TrainingTask"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    auto_annotation_tasks: Mapped[list["AutoAnnotationTask"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    model_versions: Mapped[list["ModelVersion"]] = relationship(back_populates="dataset")
    versions: Mapped[list["DatasetVersion"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")


class ClassLabel(Base, TimestampMixin):
    __tablename__ = "class_labels"
    __table_args__ = (
        UniqueConstraint("dataset_id", "class_index", name="uq_class_label_dataset_index"),
        UniqueConstraint("dataset_id", "name", name="uq_class_label_dataset_name"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#22c55e", nullable=False)
    sam3_prompt: Mapped[str | None] = mapped_column(String(255), nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="classes")
    annotations: Mapped[list["Annotation"]] = relationship(back_populates="class_label")


class ClassTemplate(Base, TimestampMixin):
    """Reusable class library shared across datasets; sam3_prompt is the English
    concept prompt consumed by the remote SAM3 service for text-prompted segmentation."""

    __tablename__ = "class_templates"
    __table_args__ = (UniqueConstraint("name", name="uq_class_template_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#22c55e", nullable=False)
    sam3_prompt: Mapped[str | None] = mapped_column(String(255), nullable=True)


class ImageItem(Base, TimestampMixin):
    __tablename__ = "image_items"
    __table_args__ = (
        UniqueConstraint("dataset_id", "storage_name", name="uq_image_item_dataset_storage"),
        CheckConstraint("split IN ('train', 'val', 'test')", name="ck_image_item_split"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_name: Mapped[str] = mapped_column(String(512), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    split: Mapped[str] = mapped_column(String(16), default="train", index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="unannotated", index=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="image", nullable=False)
    source_file: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_group_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    source_video_task_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    source_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[float | None] = mapped_column(Float, nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class VideoImportTask(Base, TimestampMixin):
    __tablename__ = "video_import_tasks"
    __table_args__ = (
        CheckConstraint("status IN ('pending', 'running', 'completed', 'failed')", name="ck_video_import_task_status"),
        CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_video_import_task_type"),
        CheckConstraint("split IN ('train', 'val', 'test')", name="ck_video_import_task_split"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False)
    split: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)
    start_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    checkpoint_next_frame_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    checkpoint_next_sample_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    output_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    source_file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    source_storage_name: Mapped[str] = mapped_column(String(512), nullable=False)
    source_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    video_info_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    total_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    generated_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    logs_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class DatasetVersion(Base, TimestampMixin):
    """Immutable snapshot of a dataset's classes, images, and annotations.

    The snapshot payload lives in a JSON file under the dataset directory;
    activating a version rewrites the live workspace tables from that file.
    """

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_number", name="uq_dataset_version_number"),
        UniqueConstraint("dataset_id", "version_label", name="uq_dataset_version_label"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    version_label: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    annotation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    class_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    dataset: Mapped[Dataset] = relationship(back_populates="versions")


class Annotation(Base, TimestampMixin):
    __tablename__ = "annotations"
    __table_args__ = (CheckConstraint("type IN ('bbox', 'polygon', 'obb', 'classify', 'pose')", name="ck_annotation_type"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    image_id: Mapped[str] = mapped_column(ForeignKey("image_items.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    class_id: Mapped[str] = mapped_column(ForeignKey("class_labels.id", ondelete="RESTRICT"), index=True, nullable=False)
    type: Mapped[str] = mapped_column(String(16), nullable=False)
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[float | None] = mapped_column(Float, nullable=True)
    height: Mapped[float | None] = mapped_column(Float, nullable=True)
    polygon: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    obb: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # pose 标注的关键点：[[x, y, v], ...] 绝对像素，v 0=未标注 1=遮挡 2=可见；长度由数据集 kpt_count 决定。
    keypoints: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="manual", nullable=False)

    dataset: Mapped[Dataset] = relationship(back_populates="annotations")
    image: Mapped[ImageItem] = relationship(back_populates="annotations")
    class_label: Mapped[ClassLabel] = relationship(back_populates="annotations")


class TrainingProfile(Base, TimestampMixin):
    __tablename__ = "training_profiles"
    __table_args__ = (CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_training_profile_task_type"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), default="yolo11n.pt", nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, default=50, nullable=False)
    img_size: Mapped[int] = mapped_column(Integer, default=640, nullable=False)
    batch_size: Mapped[int] = mapped_column(Integer, default=16, nullable=False)
    device: Mapped[str] = mapped_column(String(64), default="auto", nullable=False)
    workers: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    val_ratio: Mapped[float] = mapped_column(Float, default=0.2, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    optimizer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lr0: Mapped[float | None] = mapped_column(Float, nullable=True)
    patience: Mapped[int | None] = mapped_column(Integer, nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="training_profiles")


class TrainingTask(Base, TimestampMixin):
    __tablename__ = "training_tasks"
    __table_args__ = (
        CheckConstraint("status IN ('pending', 'dispatching', 'running', 'completed', 'failed', 'stopped')", name="ck_training_task_status"),
        CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_training_task_type"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_version_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    include_unannotated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    hsv_h: Mapped[float | None] = mapped_column(Float, nullable=True)
    degrees: Mapped[float | None] = mapped_column(Float, nullable=True)
    mixup: Mapped[float | None] = mapped_column(Float, nullable=True)
    fliplr: Mapped[float | None] = mapped_column(Float, nullable=True)
    profile_id: Mapped[str | None] = mapped_column(ForeignKey("training_profiles.id", ondelete="SET NULL"), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_path: Mapped[str] = mapped_column(Text, nullable=False)
    # 留空的参数存 NULL:不进入训练命令,由 Ultralytics 默认值接管。
    epochs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    img_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batch_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    device: Mapped[str] = mapped_column(String(64), nullable=False)
    node_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    workers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    optimizer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lr0: Mapped[float | None] = mapped_column(Float, nullable=True)
    patience: Mapped[int | None] = mapped_column(Integer, nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    command_args_json: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    command_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    export_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    data_yaml_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    export_stats_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    run_dir: Mapped[str | None] = mapped_column(Text, nullable=True)
    logs_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    best_model_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_model_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress_epoch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_total_epochs: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="training_tasks")
    profile: Mapped[TrainingProfile | None] = relationship()
    model_versions: Mapped[list["ModelVersion"]] = relationship(back_populates="training_task")


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("training_task_id", "artifact_type", name="uq_model_version_training_artifact"),
        CheckConstraint("source IN ('training_task', 'exported')", name="ck_model_version_source"),
        CheckConstraint("artifact_type IN ('best', 'last', 'onnx')", name="ck_model_version_artifact_type"),
        CheckConstraint("format IN ('pt', 'onnx', 'om')", name="ck_model_version_format"),
        CheckConstraint("status IN ('active', 'archived')", name="ck_model_version_status"),
        CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_model_version_task_type"),
    )

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="v1", nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), index=True, nullable=True)
    training_task_id: Mapped[str | None] = mapped_column(ForeignKey("training_tasks.id", ondelete="SET NULL"), index=True, nullable=True)
    source_model_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id", ondelete="SET NULL"), index=True, nullable=True)
    source: Mapped[str] = mapped_column(String(32), default="training_task", nullable=False)
    artifact_type: Mapped[str] = mapped_column(String(32), default="best", nullable=False)
    format: Mapped[str] = mapped_column(String(16), default="pt", nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), default="detect", nullable=False)
    engine_type: Mapped[str] = mapped_column(String(32), default="ultralytics", nullable=False)
    model_path: Mapped[str] = mapped_column(Text, nullable=False)
    base_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="active", index=True, nullable=False)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    map50: Mapped[float | None] = mapped_column(Float, nullable=True)
    map50_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    dataset: Mapped[Dataset | None] = relationship(back_populates="model_versions")
    training_task: Mapped[TrainingTask | None] = relationship(back_populates="model_versions", foreign_keys=[training_task_id])
    source_model: Mapped["ModelVersion | None"] = relationship(remote_side=[id], foreign_keys=[source_model_id])
    auto_annotation_tasks: Mapped[list["AutoAnnotationTask"]] = relationship(back_populates="model", passive_deletes=True)


class ModelTestRecord(Base, TimestampMixin):
    __tablename__ = "model_test_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(128), ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False)
    file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    model: Mapped["ModelVersion"] = relationship()


class ModelEvaluationRecord(Base, TimestampMixin):
    __tablename__ = "model_evaluation_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(128), ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    split: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    iou: Mapped[float] = mapped_column(Float, nullable=False)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    export_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    data_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_dir: Mapped[str | None] = mapped_column(Text, nullable=True)
    logs_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    model: Mapped["ModelVersion"] = relationship()


class AutoAnnotationTask(Base, TimestampMixin):
    __tablename__ = "auto_annotation_tasks"
    __table_args__ = (
        CheckConstraint("status IN ('pending', 'running', 'completed', 'failed', 'stopped')", name="ck_auto_annotation_task_status"),
        CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'pose')", name="ck_auto_annotation_task_type"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), ForeignKey("model_versions.id", ondelete="CASCADE"), index=True, nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)
    clean_old_annotations: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    skip_annotated_images: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    iou: Mapped[float] = mapped_column(Float, default=0.45, nullable=False)
    class_mapping: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    total_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_annotations: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    logs_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    dataset: Mapped[Dataset] = relationship(back_populates="auto_annotation_tasks")
    model: Mapped["ModelVersion"] = relationship(back_populates="auto_annotation_tasks")


class AgentSession(Base, TimestampMixin):
    __tablename__ = "agent_sessions"
    __table_args__ = (Index("ix_agent_sessions_updated_id", "updated_at", "id"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), default="New chat", nullable=False)
    profile_id: Mapped[str] = mapped_column(String(32), default="global", nullable=False)
    profile_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    context_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    messages: Mapped[list["AgentMessage"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    runs: Mapped[list["AgentRun"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class AgentRun(Base, TimestampMixin):
    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_agent_runs_session_created_id", "session_id", "created_at", "id"),
        CheckConstraint(
            "status IN ('pending', 'running', 'awaiting_approval', 'completed', 'failed', 'cancelled')",
            name="ck_agent_run_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    read_only: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    context_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    inference_steps_json: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    profile_id: Mapped[str] = mapped_column(String(32), default="global", nullable=False)
    profile_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    session: Mapped[AgentSession] = relationship(back_populates="runs")
    messages: Mapped[list["AgentMessage"]] = relationship(back_populates="run")
    tool_calls: Mapped[list["AgentToolCall"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    approvals: Mapped[list["AgentApproval"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class AgentMessage(Base, TimestampMixin):
    __tablename__ = "agent_messages"
    __table_args__ = (
        Index("ix_agent_messages_session_sequence", "session_id", "sequence"),
        CheckConstraint("role IN ('user', 'assistant', 'system', 'tool')", name="ck_agent_message_role"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), index=True, nullable=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)

    session: Mapped[AgentSession] = relationship(back_populates="messages")
    run: Mapped[AgentRun | None] = relationship(back_populates="messages")


class AgentToolCall(Base, TimestampMixin):
    __tablename__ = "agent_tool_calls"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'awaiting_approval')",
            name="ck_agent_tool_call_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    arguments_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)

    run: Mapped[AgentRun] = relationship(back_populates="tool_calls")
    approvals: Mapped[list["AgentApproval"]] = relationship(back_populates="tool_call")


class AgentApproval(Base, TimestampMixin):
    __tablename__ = "agent_approvals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'approved', 'executing', 'rejected', 'expired', 'executed')",
            name="ck_agent_approval_status",
        ),
        UniqueConstraint("idempotency_key", name="uq_agent_approval_idempotency_key"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    tool_call_id: Mapped[str | None] = mapped_column(ForeignKey("agent_tool_calls.id", ondelete="SET NULL"), index=True, nullable=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    decided_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    result_task_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    run: Mapped[AgentRun] = relationship(back_populates="approvals")
    tool_call: Mapped[AgentToolCall | None] = relationship(back_populates="approvals")


class SourceDataset(Base, TimestampMixin):
    """Raw image pool kept separate from annotation datasets; images arrive by
    local upload or FTP sync and carry free-form tags for retrieval."""

    __tablename__ = "source_datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tag_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # 素材类型(多选),取值为素材类型库中的名称,如 ["可见光图片", "红外视频"]
    material_types: Mapped[list | None] = mapped_column(JSON, nullable=True)

    images: Mapped[list["SourceImage"]] = relationship(back_populates="source_dataset", cascade="all, delete-orphan")
    tags: Mapped[list["SourceTag"]] = relationship(back_populates="source_dataset", cascade="all, delete-orphan")


class SourceImage(Base, TimestampMixin):
    __tablename__ = "source_images"
    __table_args__ = (
        UniqueConstraint("source_dataset_id", "storage_name", name="uq_source_image_dataset_storage"),
        CheckConstraint("source_type IN ('upload', 'ftp')", name="ck_source_image_type"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_dataset_id: Mapped[str] = mapped_column(ForeignKey("source_datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_name: Mapped[str] = mapped_column(String(512), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    source_type: Mapped[str] = mapped_column(String(16), default="upload", nullable=False)

    source_dataset: Mapped[SourceDataset] = relationship(back_populates="images")
    tag_links: Mapped[list["SourceImageTag"]] = relationship(back_populates="image", cascade="all, delete-orphan", order_by="SourceImageTag.tag_id")


class TagTemplate(Base, TimestampMixin):
    """Reusable tag library shared across source datasets; values is the enum
    value list for two-level tags (e.g. 光线 = [强, 弱])."""

    __tablename__ = "tag_templates"
    __table_args__ = (UniqueConstraint("name", name="uq_tag_template_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#3157d5", nullable=False)
    values: Mapped[list | None] = mapped_column(JSON, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 关联的素材类型(多选,取值为素材类型库中的名称);数据源只同步与其素材类型匹配的标签
    material_types: Mapped[list | None] = mapped_column(JSON, nullable=True)


class MaterialType(Base, TimestampMixin):
    """素材类型库:数据源多选属性的全局取值范围(如 可见光图片/红外视频/航拍)。"""

    __tablename__ = "material_types"
    __table_args__ = (UniqueConstraint("name", name="uq_material_type_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)


class SourceTag(Base, TimestampMixin):
    __tablename__ = "source_tags"
    __table_args__ = (UniqueConstraint("source_dataset_id", "name", name="uq_source_tag_dataset_name"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_dataset_id: Mapped[str] = mapped_column(ForeignKey("source_datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    # 关联的标签库模板 id(软引用,无外键约束;历史数据由 0047 迁移按名字回填,数据源自建标签为空)。
    # 标签库改名/改枚举值时按它实时传播到所有数据源标签及历史标注,替代旧的按名字匹配。
    template_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#3157d5", nullable=False)
    # 枚举标签的取值列表(如 ["强", "弱"]);普通标签为空
    values: Mapped[list | None] = mapped_column(JSON, nullable=True)

    source_dataset: Mapped[SourceDataset] = relationship(back_populates="tags")
    image_links: Mapped[list["SourceImageTag"]] = relationship(back_populates="tag", cascade="all, delete-orphan")


class SourceImageTag(Base):
    __tablename__ = "source_image_tags"

    image_id: Mapped[str] = mapped_column(ForeignKey("source_images.id", ondelete="CASCADE"), primary_key=True)
    tag_id: Mapped[str] = mapped_column(ForeignKey("source_tags.id", ondelete="CASCADE"), primary_key=True)
    # 枚举标签时记录所选取值(如"强");普通标签为空
    value: Mapped[str | None] = mapped_column(String(255), nullable=True)

    image: Mapped[SourceImage] = relationship(back_populates="tag_links")
    tag: Mapped[SourceTag] = relationship(back_populates="image_links")


# ---------------------------------------------------------------------------
# 算法测试模块(端到端算法服务指标测试)。测试数据集与训练数据集(datasets/image_items/
# annotations)完全独立;完整设计见 docs/算法测试模块设计.md。
# ---------------------------------------------------------------------------


class TestDataset(Base, TimestampMixin):
    """测试数据集:预期结果(ground truth)载体,任务执行时按 FTP 相对路径分发给算法服务。"""

    __tablename__ = "test_datasets"
    __table_args__ = (
        CheckConstraint("task_type IN ('detect', 'segment', 'obb', 'classify', 'status', 'reading')", name="ck_test_dataset_task_type"),
        CheckConstraint("source IN ('local', 'ftp')", name="ck_test_dataset_source"),
        CheckConstraint("status IN ('ready', 'annotating', 'locked')", name="ck_test_dataset_status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    source: Mapped[str] = mapped_column(String(16), default="local", nullable=False)
    # 数据集版本号(如 v1.2)与用途标签(回归基线/扩充集/难例集/验收集)
    version: Mapped[str] = mapped_column(String(64), default="v1", nullable=False)
    purpose_tag: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # 任务运行中锁定,禁止改动标注
    status: Mapped[str] = mapped_column(String(16), default="ready", nullable=False)
    # 图片分发目录(FTP 相对路径);任务 preparing 阶段上传至此
    ftp_dir: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    class_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    marked_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # FTP 异步建集状态:None=正常,importing/completed/failed/stopped
    import_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    import_progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    import_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    classes: Mapped[list["TestClassLabel"]] = relationship(back_populates="test_dataset", cascade="all, delete-orphan")
    images: Mapped[list["TestImage"]] = relationship(back_populates="test_dataset", cascade="all, delete-orphan")


class TestClassLabel(Base, TimestampMixin):
    __tablename__ = "test_class_labels"
    __table_args__ = (
        UniqueConstraint("test_dataset_id", "class_index", name="uq_test_class_label_dataset_index"),
        UniqueConstraint("test_dataset_id", "name", name="uq_test_class_label_dataset_name"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    test_dataset_id: Mapped[str] = mapped_column(ForeignKey("test_datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#22c55e", nullable=False)

    test_dataset: Mapped[TestDataset] = relationship(back_populates="classes")
    annotations: Mapped[list["TestAnnotation"]] = relationship(back_populates="class_label")


class TestImage(Base, TimestampMixin):
    __tablename__ = "test_images"
    __table_args__ = (
        UniqueConstraint("test_dataset_id", "storage_name", name="uq_test_image_dataset_storage"),
        CheckConstraint("status IN ('unmarked', 'marked')", name="ck_test_image_status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    test_dataset_id: Mapped[str] = mapped_column(ForeignKey("test_datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    file_name: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_name: Mapped[str] = mapped_column(String(512), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="unmarked", index=True, nullable=False)
    # 上传内容 MD5,同数据集内去重
    source_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # 巡视点位 ID,任务执行时替换 {{object_id}} 占位符;可空
    point_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # 判别基准图(附录N imageNormalUrlPath):引用同数据集另一张图,可空
    normal_image_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # 任务 preparing 阶段上传后回填的 FTP 相对路径;空=未上传
    ftp_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    ftp_uploaded_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    test_dataset: Mapped[TestDataset] = relationship(back_populates="images")
    annotations: Mapped[list["TestAnnotation"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class TestAnnotation(Base, TimestampMixin):
    """预期结果标注:几何结构与训练 Annotation 同构(bbox/polygon/obb/classify),便于复用标注前端。"""

    __tablename__ = "test_annotations"
    __table_args__ = (CheckConstraint("type IN ('bbox', 'polygon', 'obb', 'classify')", name="ck_test_annotation_type"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    test_image_id: Mapped[str] = mapped_column(ForeignKey("test_images.id", ondelete="CASCADE"), index=True, nullable=False)
    test_dataset_id: Mapped[str] = mapped_column(ForeignKey("test_datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    test_class_id: Mapped[str] = mapped_column(ForeignKey("test_class_labels.id", ondelete="RESTRICT"), index=True, nullable=False)
    type: Mapped[str] = mapped_column(String(16), nullable=False)
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[float | None] = mapped_column(Float, nullable=True)
    height: Mapped[float | None] = mapped_column(Float, nullable=True)
    polygon: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    obb: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # 难例:参与匹配但单列统计,不计入主指标
    difficult: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source: Mapped[str] = mapped_column(String(16), default="manual", nullable=False)
    # 整图替换时的输入顺序,保证标注列表/画布渲染顺序稳定(同一 flush 内 created_at 可能相同)
    sort_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # 点位读数类(reading)标注:期望读数与点位级容差(缺省用任务级 tolerance);
    # 状态类(status)标注复用 test_class_id 表达状态名(亮/灭/分/合…)
    expected_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    point_tolerance: Mapped[float | None] = mapped_column(Float, nullable=True)

    image: Mapped[TestImage] = relationship(back_populates="annotations")
    class_label: Mapped[TestClassLabel] = relationship(back_populates="annotations")


class AlgorithmService(Base, TimestampMixin):
    """算法服务:模型经 compute-agent 以 Docker 容器部署后的 HTTP 调用入口(含调用与解析配置)。"""

    __tablename__ = "algorithm_services"
    __table_args__ = (
        CheckConstraint(
            "status IN ('creating', 'starting', 'running', 'stopped', 'failed', 'deleting')",
            name="ck_algorithm_service_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    # 部署来源:新版 = algo_name(SVN models/ 与 FTP ipp/suanfa_ipp/ 下的算法目录名);model_id 仅旧数据保留
    model_id: Mapped[str | None] = mapped_column(String(128), ForeignKey("model_versions.id", ondelete="RESTRICT"), index=True, nullable=True)
    algo_name: Mapped[str | None] = mapped_column(String(255), index=True, nullable=True)
    node_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    host: Mapped[str | None] = mapped_column(String(255), nullable=True)
    port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="creating", index=True, nullable=False)
    # Step1 调用与解析:{method,url_template,headers,body_template} / {root_path,label_path,score_path,bbox_path,bbox_format}
    request_config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    parse_config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    # Step2 节点配置:{base_image,container_name,container_port,start_cmd,health_timeout_s,restart_policy,gpu_device,response_mode,task_type_map}
    deploy_config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    container_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_health_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_health_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 平台侧部署管线日志(组包/上传/启动/健康探测/异常),与 agent 容器日志分开
    deploy_log: Mapped[str | None] = mapped_column(Text, nullable=True)

    model: Mapped["ModelVersion"] = relationship()


class AlgorithmTestTask(Base, TimestampMixin):
    __tablename__ = "algorithm_test_tasks"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'preparing', 'running', 'computing', 'completed', 'failed', 'canceled')",
            name="ck_algorithm_test_task_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    service_id: Mapped[str] = mapped_column(ForeignKey("algorithm_services.id", ondelete="CASCADE"), index=True, nullable=False)
    test_dataset_id: Mapped[str] = mapped_column(ForeignKey("test_datasets.id", ondelete="RESTRICT"), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True, nullable=False)
    progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    # {confidence,iou,warmup_discard}
    params: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    # 任务创建时的服务配置快照(request_config+parse_config+服务地址),保证重跑可复现
    snapshot: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    service: Mapped[AlgorithmService] = relationship()


class AlgorithmTestRecord(Base, TimestampMixin):
    """测试记录:任务完成后生成;重跑产生新任务与新记录,历史不可变。"""

    __tablename__ = "algorithm_test_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("algorithm_test_tasks.id", ondelete="CASCADE"), index=True, nullable=False)
    service_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    test_dataset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    test_dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    test_dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    params: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    # 自动匹配口径指标(§6);复核后另有 metrics_reviewed
    metrics_auto: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    metrics_reviewed: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    latency_stats: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class AlgorithmTestImageResult(Base, TimestampMixin):
    __tablename__ = "algorithm_test_image_results"
    __table_args__ = (
        CheckConstraint("status IN ('ok', 'call_failed', 'parse_failed', 'skipped')", name="ck_algorithm_test_image_result_status"),
        Index("ix_algo_test_image_results_record", "record_id", "test_image_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    record_id: Mapped[str] = mapped_column(ForeignKey("algorithm_test_records.id", ondelete="CASCADE"), index=True, nullable=False)
    test_image_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # 本次调用的 requestId(附录N 异步回调按它关联);同步调用为空
    request_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="ok", nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    # 解析出的原始预测 [{label,score,bbox/polygon}] 与匹配明细 [{pred_idx,gt_idx,iou,outcome}]
    predictions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    matches: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    # 渲染后的调用请求 {url,method,headers,body} 与原始响应(同步应答体/附录N 回调体)
    request_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    response_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class AlgorithmTestReviewMark(Base, TimestampMixin):
    """TP/FP 人工复核标记(P4):对预测或漏检逐个确认,复核口径指标据此重算。"""

    __tablename__ = "algorithm_test_review_marks"
    __table_args__ = (
        CheckConstraint("target IN ('prediction', 'match')", name="ck_algorithm_test_review_target"),
        CheckConstraint(
            "mark IN ('confirm_tp', 'confirm_fp', 'ignore', 'missed_confirm')",
            name="ck_algorithm_test_review_mark",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    record_id: Mapped[str] = mapped_column(ForeignKey("algorithm_test_records.id", ondelete="CASCADE"), index=True, nullable=False)
    image_result_id: Mapped[str] = mapped_column(ForeignKey("algorithm_test_image_results.id", ondelete="CASCADE"), index=True, nullable=False)
    target: Mapped[str] = mapped_column(String(16), nullable=False)
    target_index: Mapped[int] = mapped_column(Integer, nullable=False)
    mark: Mapped[str] = mapped_column(String(16), nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


class McpToolCall(Base, TimestampMixin):
    """MCP Server 工具调用审计:每次 tools/call 落一行,参数与错误信息已脱敏。"""

    __tablename__ = "mcp_tool_calls"
    __table_args__ = (
        CheckConstraint("tool_kind IN ('read', 'write')", name="ck_mcp_tool_call_kind"),
        CheckConstraint("status IN ('ok', 'error')", name="ck_mcp_tool_call_status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    arguments_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="ok", index=True, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_task_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    client_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    client_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
