from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.schemas import BBox, OBB

# 算法测试模块不支持 OCR 与 pose:任务类型限定六类。
# detect/segment/obb/classify = 整图调用 + IoU/标签比对;
# status/reading = 升压站点位类(附录N 4.1 设备状态识别):按标注框裁剪点位图
# 逐点调用,value 直接比对(状态名 / 读数±容差)
TestTaskType = Literal["detect", "segment", "obb", "classify", "status", "reading"]
# 用途标签:回归基线 / 扩充集 / 难例集 / 验收集
TestPurposeTag = Literal["regression", "augment", "hard", "acceptance"]
TestImageStatus = Literal["unmarked", "marked"]
TestAnnotationType = Literal["bbox", "polygon", "obb", "classify"]

TEST_PURPOSE_LABELS: dict[str, str] = {
    "regression": "回归基线",
    "augment": "扩充集",
    "hard": "难例集",
    "acceptance": "验收集",
}


class TestDatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    task_type: TestTaskType
    purpose_tag: TestPurposeTag | None = None
    ftp_dir: str | None = Field(default=None, max_length=1024)
    notes: str | None = Field(default=None, max_length=4000)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name cannot be blank")
        return cleaned

    @field_validator("ftp_dir")
    @classmethod
    def normalize_ftp_dir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not cleaned.startswith("/"):
            raise ValueError("ftp_dir must be an absolute FTP path starting with /")
        return cleaned.rstrip("/") or "/"


class TestDatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    version: str | None = Field(default=None, min_length=1, max_length=64)
    purpose_tag: TestPurposeTag | None = None
    ftp_dir: str | None = Field(default=None, max_length=1024)
    notes: str | None = Field(default=None, max_length=4000)


class TestDatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    task_type: TestTaskType
    source: Literal["local", "ftp"]
    version: str
    purpose_tag: TestPurposeTag | None
    status: Literal["ready", "annotating", "locked"]
    ftp_dir: str | None
    notes: str | None
    image_count: int
    class_count: int
    marked_count: int
    marked_percent: float = 0.0
    # FTP 异步建集:None=正常,importing/completed/failed/stopped
    import_state: str | None = None
    import_progress: float = 0.0
    import_message: str | None = None
    created_at: datetime
    updated_at: datetime


class TestClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    color: str = Field(default="#22c55e", pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("class name cannot be blank")
        if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
            raise ValueError("class name cannot contain path separators")
        return cleaned


class TestClassUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("class name cannot be blank")
        if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
            raise ValueError("class name cannot contain path separators")
        return cleaned


class TestClassResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    test_dataset_id: str
    class_index: int
    name: str
    color: str
    created_at: datetime
    updated_at: datetime


class TestClassImportRequest(BaseModel):
    template_ids: list[str] = Field(min_length=1, max_length=200)


class TestClassImportResponse(BaseModel):
    imported: list[TestClassResponse]
    skipped_names: list[str]


class TestImageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    test_dataset_id: str
    file_name: str
    width: int
    height: int
    status: TestImageStatus
    point_id: str | None
    normal_image_id: str | None = None
    ftp_path: str | None
    created_at: datetime


class TestImagePage(BaseModel):
    items: list[TestImageResponse]
    total: int
    offset: int
    limit: int


class TestImageUpdate(BaseModel):
    point_id: str | None = Field(default=None, max_length=255)
    normal_image_id: str | None = Field(default=None, max_length=64)


class TestUploadResponse(BaseModel):
    imported: int
    duplicates: list[str]
    items: list[TestImageResponse]


class TestSourceImportRequest(BaseModel):
    """从数据源同步图片到测试数据集:与开发数据集同一套标签筛选口径,无 split。"""

    source_dataset_id: str
    image_ids: list[str] | None = None
    tag_ids: list[str] | None = None
    tag_match: Literal["all", "any"] = "all"
    tag_values: dict[str, str] | None = None


class TestSourceImportResponse(BaseModel):
    imported: int
    duplicates: int
    skipped: int


class TestFtpImportCreate(BaseModel):
    """从 FTP 目录/压缩包异步建测试数据集。"""

    name: str = Field(min_length=1, max_length=255)
    task_type: TestTaskType
    purpose_tag: TestPurposeTag | None = None
    ftp_dir: str | None = Field(default=None, max_length=1024)
    notes: str | None = Field(default=None, max_length=4000)
    path: str = Field(min_length=1, max_length=2048)
    source: Literal["zip", "dir"] = "zip"

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name cannot be blank")
        return cleaned


class TestImageNeighborsResponse(BaseModel):
    previous: TestImageResponse | None
    next: TestImageResponse | None
    index: int
    total: int


class TestAnnotationInput(BaseModel):
    type: TestAnnotationType
    class_id: str
    bbox: BBox | None = None
    polygon: list[tuple[float, float]] | None = None
    obb: OBB | None = None
    difficult: bool = False
    # 点位读数类(reading):期望读数与点位级容差(覆盖任务级 tolerance)
    expected_value: float | None = None
    point_tolerance: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def shape_matches_type(self) -> "TestAnnotationInput":
        if self.type == "bbox" and self.bbox is None:
            raise ValueError("bbox is required for bbox annotations")
        if self.type == "polygon" and self.polygon is None:
            raise ValueError("polygon is required for polygon annotations")
        if self.type == "obb" and self.obb is None:
            raise ValueError("obb is required for oriented bounding-box annotations")
        return self


class ReplaceTestAnnotationsRequest(BaseModel):
    annotations: list[TestAnnotationInput] = Field(max_length=10000)


class ServiceRequestConfig(BaseModel):
    """Step1 调用与解析:URL/请求体模板 + JSONPath 绑定。"""

    method: Literal["POST", "PUT"] = "POST"
    url_template: str = Field(min_length=1, max_length=2048)
    headers: dict[str, str] = Field(default_factory=dict)
    body_template: dict | None = None


class ServiceParseConfig(BaseModel):
    root_path: str = Field(default="$.detections[*]")
    label_path: str = "label"
    score_path: str = "score"
    bbox_path: str = "bbox"
    bbox_format: Literal["xyxy", "xywh_topleft", "xywh_center"] = "xyxy"
    polygon_path: str | None = None
    # 附录N 回调模式:结果 type → 预期类别名 的映射(未映射则用 type 原文);
    # 右值可逗号分隔多个类别名(1=class_0,class_1),比对时这些类别视为等价组
    type_class_map: dict[str, str] = Field(default_factory=dict)
    # 服务返回样例:仅作为解析对象树的编辑辅助存档,不参与实际解析
    sample_response: str | None = Field(default=None, max_length=20000)


class ServiceDeployConfig(BaseModel):
    """Step2 节点配置:容器运行参数。"""

    base_image: str = Field(min_length=1, max_length=255)
    container_name: str = Field(default="", max_length=128)
    container_port: int | None = Field(default=None, ge=1, le=65535)
    host_port: int | None = Field(default=None, ge=1, le=65535)
    # 空 = 使用镜像自带 ENTRYPOINT/CMD(如 goldwind runtime 镜像);非空以 sh -c 执行
    start_cmd: str = Field(default="", max_length=2048)
    # 旧字段:模型目录现由算法服务名决定(models/<算法服务名>),仅旧数据兼容保留
    model_target_dir: str = Field(default="", max_length=512)
    health_timeout_s: int = Field(default=120, ge=1, le=3600)
    restart_policy: Literal["no", "on-failure", "always", "unless-stopped"] = "no"
    gpu_device: str | None = Field(default=None, max_length=64)
    # 复用宿主机网络的 docker 网络名(节点上预建,如 macvlan);空 = 默认桥接+端口映射。
    # 填了则不做宿主端口映射,接口地址 = 容器IP:容器端口(容器直接进节点所在网段)
    network: str = Field(default="", max_length=128)
    response_mode: Literal["sync", "callback"] = "sync"
    # 附录N 回调模式的等待超时(秒)
    callback_timeout_s: int = Field(default=120, ge=1, le=3600)
    task_type_map: dict[str, str] = Field(default_factory=dict)
    # 容器环境变量(部署时 -e 注入);平台 FTP 设置(FTP_*)作为默认值,同名键以这里为准
    env: dict[str, str] = Field(default_factory=dict)


class AlgorithmServiceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    # 算法服务名:SVN models/ 与 FTP ipp/suanfa_ipp/ 下的算法目录名,部署时按它拉代码+模型
    algo_name: str = Field(min_length=1, max_length=255)
    node_id: str = Field(min_length=1)
    request_config: ServiceRequestConfig
    parse_config: ServiceParseConfig = Field(default_factory=ServiceParseConfig)
    deploy_config: ServiceDeployConfig


class AlgorithmServiceUpdate(BaseModel):
    """编辑服务配置:全部可选,缺省保留原值;容器参数变化时后端自动重新部署。"""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    algo_name: str | None = Field(default=None, min_length=1, max_length=255)
    node_id: str | None = Field(default=None, min_length=1)
    request_config: ServiceRequestConfig | None = None
    parse_config: ServiceParseConfig | None = None
    deploy_config: ServiceDeployConfig | None = None


class AlgorithmServiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    algo_name: str | None
    model_id: str | None
    node_id: str
    host: str | None
    port: int | None
    status: str
    request_config: dict
    parse_config: dict
    deploy_config: dict
    last_health_at: datetime | None
    last_health_error: str | None
    created_at: datetime
    updated_at: datetime


class ServicePrecheckRequest(BaseModel):
    algo_name: str = Field(min_length=1, max_length=255)
    node_id: str = Field(min_length=1)
    base_image: str = Field(min_length=1, max_length=255)
    port: int | None = Field(default=None, ge=1, le=65535)


class ServiceValidateRequest(BaseModel):
    """试跑校验:选一张测试集图片走完整链路。"""

    test_dataset_id: str = Field(min_length=1)
    image_id: str = Field(min_length=1)
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.5, ge=0, le=1)
    # 读数类数据集试跑的容差(标注级 point_tolerance 优先)
    tolerance: float = Field(default=0.0, ge=0)


class ParsedDetection(BaseModel):
    label: str
    score: float
    bbox: list[float] | None = None
    polygon: list[list[float]] | None = None


class TestTaskCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    service_id: str = Field(min_length=1)
    test_dataset_id: str = Field(min_length=1)
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.5, ge=0, le=1)
    warmup_discard: int = Field(default=3, ge=0, le=100)
    # 读数类任务:|算法值-期望值| ≤ tolerance 判正确(标注级 point_tolerance 优先)
    tolerance: float = Field(default=0.0, ge=0)


class TestTaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    service_id: str
    test_dataset_id: str
    status: str
    progress: float
    params: dict
    snapshot: dict
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime


class TestRecordSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    service_id: str
    model_id: str
    model_name: str
    model_version: str
    test_dataset_id: str
    test_dataset_name: str
    test_dataset_version: str
    params: dict
    map50: float | None = None
    map50_95: float | None = None
    top1_accuracy: float | None = None
    p95_latency_ms: float | None = None
    created_at: datetime


class ServiceValidateResponse(BaseModel):
    request_url: str
    request_body: dict
    http_status: int
    latency_ms: float
    detections: list[ParsedDetection]
    skipped_placeholders: list[str]
    matched: int
    missed: int
    false_alarms: int
    image_accuracy: float
    # 附录N 异步模式:picAnalyseRetNotify 回调原文(同步模式为 None)
    callback_payload: dict | None = None
    # 算法原始返回:picAnalyse 响应体原样透传(回调模式为 ACK 应答体)
    raw_response: Any | None = None


class TestAnnotationResponse(BaseModel):
    id: str
    image_id: str
    test_dataset_id: str
    class_id: str
    class_index: int
    label: str
    color: str
    type: TestAnnotationType
    bbox: BBox | None = None
    polygon: list[tuple[float, float]] | None = None
    obb: OBB | None = None
    difficult: bool
    # 点位读数类(reading):期望读数与点位级容差
    expected_value: float | None = None
    point_tolerance: float | None = None
    source: str
    created_at: datetime
    updated_at: datetime
