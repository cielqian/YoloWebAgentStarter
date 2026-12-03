from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import get_session, get_settings, get_storage
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.storage import Storage
from app.core.models import TestAnnotation, TestClassLabel, TestDataset, TestImage
from app.algorithm_test import datasets as test_datasets
from app.algorithm_test import deploy_service
from app.algorithm_test import expected_annotations as test_annotations
from app.algorithm_test.metrics import POINT_TASK_TYPES as METRIC_POINT_TASK_TYPES
from app.algorithm_test.ftp_import import request_cancel as request_import_cancel, run_async_test_import
from app.algorithm_test.schemas import (
    AlgorithmServiceCreate,
    AlgorithmServiceUpdate,
    AlgorithmServiceResponse,
    ParsedDetection,
    ReplaceTestAnnotationsRequest,
    ServicePrecheckRequest,
    ServiceValidateRequest,
    ServiceValidateResponse,
    TestClassCreate,
    TestClassImportRequest,
    TestClassImportResponse,
    TestClassResponse,
    TestClassUpdate,
    TestDatasetCreate,
    TestDatasetResponse,
    TestDatasetUpdate,
    TestFtpImportCreate,
    TestImageNeighborsResponse,
    TestImagePage,
    TestImageResponse,
    TestImageUpdate,
    TestTaskCreate,
    TestUploadResponse,
    TestSourceImportRequest,
    TestSourceImportResponse,
)
from app.algorithm_test import task_runner
from app.algorithm_test import review as test_review
from app.algorithm_test import service_invoke
from app.algorithm_deploy import remote_client
from app.core.models import AlgorithmTestImageResult, AlgorithmTestRecord, AlgorithmTestTask
from app.settings.schemas import TrainingNodeCreate, TrainingNodeTestRequest

router = APIRouter(prefix="/algorithm-test", tags=["algorithm-test"])
# 图片文件/缩略图独立前缀:路径短、无鉴权耦合,与数据集 file_router 同套路。
file_router = APIRouter(prefix="/algorithm-test/images", tags=["algorithm-test"])


def _dataset_response(dataset: TestDataset) -> TestDatasetResponse:
    response = TestDatasetResponse.model_validate(dataset)
    response.marked_percent = round(dataset.marked_count * 100.0 / dataset.image_count, 1) if dataset.image_count else 0.0
    return response


def _image_response(image: TestImage) -> TestImageResponse:
    return TestImageResponse.model_validate(image)


def _media_type(path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "application/octet-stream")


@router.get("/datasets", response_model=list[TestDatasetResponse])
def list_datasets(session: Session = Depends(get_session)) -> list[TestDatasetResponse]:
    return [_dataset_response(item) for item in test_datasets.list_test_datasets(session)]


@router.post("/datasets", response_model=TestDatasetResponse, status_code=201)
def post_dataset(payload: TestDatasetCreate, session: Session = Depends(get_session)) -> TestDatasetResponse:
    return _dataset_response(test_datasets.create_test_dataset(session, payload))


@router.post("/datasets/from-ftp", response_model=TestDatasetResponse, status_code=201)
def create_dataset_from_ftp(
    payload: TestFtpImportCreate,
    request: Request,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> TestDatasetResponse:
    """从 FTP 目录/压缩包异步建测试数据集:占位立即返回,进度轮询列表。"""

    if payload.source == "zip" and not payload.path.lower().endswith(".zip"):
        raise ValidationError("ftp_import_not_zip", "FTP 建集仅支持 .zip 文件或 YOLO 目录。")
    placeholder = TestDataset(
        id=new_id("tds"),
        name=payload.name,
        task_type=payload.task_type,
        source="ftp",
        purpose_tag=payload.purpose_tag,
        ftp_dir=payload.ftp_dir,
        notes=payload.notes,
        import_state="importing",
        import_progress=0.0,
    )
    session.add(placeholder)
    session.commit()
    session.refresh(placeholder)
    run_async_test_import(
        request.app.state.database.session_factory,
        storage,
        settings,
        test_dataset_id=placeholder.id,
        ftp_path=payload.path,
        ftp_source=payload.source,
    )
    return _dataset_response(placeholder)


@router.post("/datasets/{test_dataset_id}/import/cancel", response_model=TestDatasetResponse)
def cancel_dataset_import(test_dataset_id: str, session: Session = Depends(get_session)) -> TestDatasetResponse:
    dataset = test_datasets.get_test_dataset(session, test_dataset_id)
    if dataset.import_state != "importing":
        return _dataset_response(dataset)
    request_import_cancel(test_dataset_id)
    dataset.import_state = "stopped"
    dataset.import_progress = 0.0
    dataset.import_message = "导入已停止。"
    session.commit()
    session.refresh(dataset)
    return _dataset_response(dataset)


@router.get("/datasets/{test_dataset_id}", response_model=TestDatasetResponse)
def get_dataset_detail(test_dataset_id: str, session: Session = Depends(get_session)) -> TestDatasetResponse:
    return _dataset_response(test_datasets.get_test_dataset(session, test_dataset_id))


@router.patch("/datasets/{test_dataset_id}", response_model=TestDatasetResponse)
def patch_dataset(test_dataset_id: str, payload: TestDatasetUpdate, session: Session = Depends(get_session)) -> TestDatasetResponse:
    return _dataset_response(test_datasets.update_test_dataset(session, test_dataset_id, payload))


@router.delete("/datasets/{test_dataset_id}", status_code=204, response_class=Response, response_model=None)
def remove_dataset(test_dataset_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> None:
    test_datasets.delete_test_dataset(session, storage, test_dataset_id)


# ---------------------------------------------------------------------------
# 测试类别库
# ---------------------------------------------------------------------------


@router.get("/datasets/{test_dataset_id}/classes", response_model=list[TestClassResponse])
def get_classes(test_dataset_id: str, session: Session = Depends(get_session)) -> list[TestClassResponse]:
    return [TestClassResponse.model_validate(item) for item in test_datasets.list_test_classes(session, test_dataset_id)]


@router.post("/datasets/{test_dataset_id}/classes", response_model=TestClassResponse, status_code=201)
def post_class(test_dataset_id: str, payload: TestClassCreate, session: Session = Depends(get_session)) -> TestClassResponse:
    return TestClassResponse.model_validate(test_datasets.create_test_class(session, test_dataset_id, payload.name, payload.color))


@router.post("/datasets/{test_dataset_id}/classes/import", response_model=TestClassImportResponse)
def import_classes(test_dataset_id: str, payload: TestClassImportRequest, session: Session = Depends(get_session)) -> TestClassImportResponse:
    imported, skipped = test_datasets.import_templates_into_test_dataset(session, test_dataset_id, payload.template_ids)
    return TestClassImportResponse(imported=[TestClassResponse.model_validate(item) for item in imported], skipped_names=skipped)


@router.patch("/datasets/{test_dataset_id}/classes/{class_id}", response_model=TestClassResponse)
def patch_class(test_dataset_id: str, class_id: str, payload: TestClassUpdate, session: Session = Depends(get_session)) -> TestClassResponse:
    return TestClassResponse.model_validate(test_datasets.update_test_class(session, test_dataset_id, class_id, payload))


@router.delete("/datasets/{test_dataset_id}/classes/{class_id}", status_code=204, response_class=Response, response_model=None)
def remove_class(test_dataset_id: str, class_id: str, session: Session = Depends(get_session)) -> None:
    test_datasets.delete_test_class(session, test_dataset_id, class_id)


# ---------------------------------------------------------------------------
# 测试图片
# ---------------------------------------------------------------------------


@router.post("/datasets/{test_dataset_id}/images/upload", response_model=TestUploadResponse, status_code=201)
async def upload_images(
    test_dataset_id: str,
    files: list[UploadFile] = File(...),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> TestUploadResponse:
    uploads: list[tuple[str, bytes]] = []
    total = 0
    for file in files:
        content = await file.read(settings.max_upload_bytes - total + 1)
        total += len(content)
        if total > settings.max_upload_bytes:
            raise ValidationError("upload_too_large", "The combined image upload exceeds the configured limit.")
        uploads.append((file.filename or "image", content))
    items, duplicates = test_datasets.add_uploaded_test_images(session, storage, test_dataset_id, uploads)
    return TestUploadResponse(imported=len(items), duplicates=duplicates, items=[_image_response(item) for item in items])


@router.post("/datasets/{test_dataset_id}/images/from-source", response_model=TestSourceImportResponse, status_code=201)
def import_images_from_source(
    test_dataset_id: str,
    payload: TestSourceImportRequest,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> TestSourceImportResponse:
    """从数据源同步:按标签筛选数据源图片复制进测试数据集(MD5 去重),不影响数据源原图。"""

    imported, duplicates, skipped = test_datasets.add_test_images_from_source(
        session,
        storage,
        test_dataset_id,
        payload.source_dataset_id,
        image_ids=payload.image_ids,
        tag_ids=payload.tag_ids,
        tag_match=payload.tag_match,
        tag_values=payload.tag_values,
    )
    return TestSourceImportResponse(imported=imported, duplicates=duplicates, skipped=skipped)


@router.get("/datasets/{test_dataset_id}/images", response_model=TestImagePage)
def get_images(
    test_dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1000),
    status: str | None = Query(default=None, pattern="^(unmarked|marked)$"),
    anchor: str | None = Query(default=None),
    session: Session = Depends(get_session),
) -> TestImagePage:
    items, total, resolved = test_datasets.list_test_images_page(session, test_dataset_id, offset=offset, limit=limit, status=status, anchor=anchor)
    return TestImagePage(items=[_image_response(item) for item in items], total=total, offset=resolved, limit=limit)


@router.get("/datasets/{test_dataset_id}/images/{image_id}/neighbors", response_model=TestImageNeighborsResponse)
def get_image_neighbors(test_dataset_id: str, image_id: str, session: Session = Depends(get_session)) -> TestImageNeighborsResponse:
    neighbors = test_datasets.get_test_image_neighbors(session, test_dataset_id, image_id)
    return TestImageNeighborsResponse(
        previous=_image_response(neighbors["previous"]) if neighbors["previous"] else None,
        next=_image_response(neighbors["next"]) if neighbors["next"] else None,
        index=neighbors["index"],
        total=neighbors["total"],
    )


@router.patch("/datasets/{test_dataset_id}/images/{image_id}", response_model=TestImageResponse)
def patch_image(test_dataset_id: str, image_id: str, payload: TestImageUpdate, session: Session = Depends(get_session)) -> TestImageResponse:
    return _image_response(test_datasets.update_test_image(session, test_dataset_id, image_id, payload.point_id, payload.normal_image_id))


@router.delete("/datasets/{test_dataset_id}/images/{image_id}", status_code=204, response_class=Response, response_model=None)
def remove_image(test_dataset_id: str, image_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> None:
    test_datasets.delete_test_image(session, storage, test_dataset_id, image_id)


# ---------------------------------------------------------------------------
# 预期结果标注
# ---------------------------------------------------------------------------


@router.get("/datasets/{test_dataset_id}/images/{image_id}/annotations")
def get_image_annotations(test_dataset_id: str, image_id: str, session: Session = Depends(get_session)):
    return test_annotations.list_test_annotations(session, test_dataset_id, image_id)


@router.put("/datasets/{test_dataset_id}/images/{image_id}/annotations")
def put_image_annotations(
    test_dataset_id: str,
    image_id: str,
    payload: ReplaceTestAnnotationsRequest,
    session: Session = Depends(get_session),
):
    return test_annotations.replace_test_annotations(session, test_dataset_id, image_id, payload.annotations)


# ---------------------------------------------------------------------------
# 算法服务管理
# ---------------------------------------------------------------------------


@router.get("/services", response_model=list[AlgorithmServiceResponse])
def list_services(session: Session = Depends(get_session), settings: Settings = Depends(get_settings)) -> list[AlgorithmServiceResponse]:
    return [AlgorithmServiceResponse.model_validate(item) for item in deploy_service.list_services(session, settings)]


@router.post("/services/precheck")
def precheck_service(payload: ServicePrecheckRequest, session: Session = Depends(get_session), settings: Settings = Depends(get_settings)):
    return deploy_service.precheck(session, settings, payload.algo_name, payload.node_id, payload.base_image, payload.port)


@router.post("/services", response_model=AlgorithmServiceResponse, status_code=201)
def post_service(
    payload: AlgorithmServiceCreate,
    request: Request,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> AlgorithmServiceResponse:
    service = deploy_service.create_service(
        request.app.state.database.session_factory,
        storage,
        settings,
        name=payload.name,
        algo_name=payload.algo_name,
        node_id=payload.node_id,
        request_config=payload.request_config.model_dump(),
        parse_config=payload.parse_config.model_dump(),
        deploy_config=payload.deploy_config.model_dump(),
        port=payload.deploy_config.host_port,
    )
    return AlgorithmServiceResponse.model_validate(service)


@router.get("/services/{service_id}", response_model=AlgorithmServiceResponse)
def get_service(service_id: str, session: Session = Depends(get_session), settings: Settings = Depends(get_settings)) -> AlgorithmServiceResponse:
    service = deploy_service.get_service(session, service_id)
    return AlgorithmServiceResponse.model_validate(deploy_service.sync_service_status(session, settings, service))


@router.patch("/services/{service_id}", response_model=AlgorithmServiceResponse)
def patch_service(
    service_id: str,
    payload: AlgorithmServiceUpdate,
    request: Request,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> AlgorithmServiceResponse:
    """编辑服务配置;容器参数变化时自动重新部署,仅调用/解析变化则即时生效。"""

    service = deploy_service.update_service(
        request.app.state.database.session_factory,
        storage,
        settings,
        service_id,
        name=payload.name,
        algo_name=payload.algo_name,
        node_id=payload.node_id,
        # exclude_unset:PATCH 只更新显式传入的键,其余配置保留原值
        request_config=payload.request_config.model_dump(exclude_unset=True) if payload.request_config else None,
        parse_config=payload.parse_config.model_dump(exclude_unset=True) if payload.parse_config else None,
        deploy_config=payload.deploy_config.model_dump(exclude_unset=True) if payload.deploy_config else None,
        port=payload.deploy_config.host_port if payload.deploy_config else None,
    )
    return AlgorithmServiceResponse.model_validate(service)


@router.get("/services/{service_id}/deploy-logs")
def get_service_deploy_logs(service_id: str, session: Session = Depends(get_session)):
    """平台侧部署日志(组包/上传/启动/异常),与容器日志分开。"""

    return {"service_id": service_id, "logs": deploy_service.deploy_logs(session, service_id)}


@router.post("/services/{service_id}/start", response_model=AlgorithmServiceResponse)
def start_service(service_id: str, session: Session = Depends(get_session), settings: Settings = Depends(get_settings)) -> AlgorithmServiceResponse:
    return AlgorithmServiceResponse.model_validate(deploy_service.start_service(session, settings, service_id))


@router.post("/services/{service_id}/stop", response_model=AlgorithmServiceResponse)
def stop_service(service_id: str, session: Session = Depends(get_session), settings: Settings = Depends(get_settings)) -> AlgorithmServiceResponse:
    return AlgorithmServiceResponse.model_validate(deploy_service.stop_service(session, settings, service_id))


@router.post("/services/{service_id}/redeploy", response_model=AlgorithmServiceResponse)
def redeploy_service(
    service_id: str,
    request: Request,
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> AlgorithmServiceResponse:
    """手动重新部署:清旧容器后重新拉 SVN 最新工程代码 + FTP 最新模型并启动。"""

    return AlgorithmServiceResponse.model_validate(deploy_service.redeploy_service(
        request.app.state.database.session_factory,
        storage,
        settings,
        service_id,
    ))


@router.get("/services/{service_id}/logs")
def get_service_logs(service_id: str, tail: int = Query(default=400, ge=1, le=10000), session: Session = Depends(get_session), settings: Settings = Depends(get_settings)):
    return {"service_id": service_id, "logs": deploy_service.service_logs(session, settings, service_id, tail=tail)}


@router.delete("/services/{service_id}", status_code=204, response_class=Response, response_model=None)
def remove_service(service_id: str, session: Session = Depends(get_session), settings: Settings = Depends(get_settings), storage: Storage = Depends(get_storage)) -> None:
    deploy_service.delete_service(session, settings, storage, service_id)


def _run_point_validate(
    session: Session,
    settings: Settings,
    storage: Storage,
    service,
    test_dataset: TestDataset,
    image: TestImage,
    ftp_tmp_dir: str,
    tolerance: float = 0.0,
) -> ServiceValidateResponse:
    """点位类试跑:该图全部点位逐个「裁剪 → 上传 → 调用 → 结论比对」。

    状态:实际(经类别映射)与期望状态名比对;读数:|实际-期望| ≤ 容差
    (点位级 point_tolerance 优先)。detections 的 label 为实际结论,不符时
    以「实际 (期望:X)」呈现;计数 matched/missed = 正确/错误点位数。
    """

    import time as _time

    from app.algorithm_test import callback_registry, service_invoke
    from app.algorithm_test.jsonpath import render_request
    from app.algorithm_test.metrics import build_label_groups, canonical_label, resolve_prediction_label

    annotations = list(
        session.scalars(
            select(TestAnnotation).where(TestAnnotation.test_image_id == image.id).order_by(TestAnnotation.sort_order, TestAnnotation.id)
        )
    )
    class_names = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == test_dataset.id))}
    label_groups = build_label_groups((service.parse_config or {}).get("type_class_map") or {}, class_names)
    response_mode = str((service.deploy_config or {}).get("response_mode") or "sync")
    parse_config = dict(service.parse_config or {})
    if response_mode == "callback":
        parse_config["point_mode"] = test_dataset.task_type

    rows: list[dict] = []
    detections: list[dict] = []
    url, body, skipped = "", {}, []
    http_status, response, callback_payload = 200, None, None
    total_latency = 0.0
    for point_index, annotation in enumerate(annotations, start=1):
        bbox = [float(annotation.x or 0), float(annotation.y or 0), float(annotation.width or 0), float(annotation.height or 0)] if annotation.x is not None else None
        if test_dataset.task_type == "reading":
            expected = "" if annotation.expected_value is None else str(annotation.expected_value)
        else:
            expected = canonical_label(resolve_prediction_label(class_names.get(annotation.test_class_id, ""), class_names, label_groups), label_groups)
        row = {"expected": expected, "actual": None, "ok": False, "reason": ""}
        rows.append(row)
        if bbox is None:
            row["reason"] = "标注无框"
            detections.append({"label": "(无框,未调用)", "score": 0.0, "bbox": None, "polygon": None})
            continue
        try:
            crop = service_invoke.render_point_crop(storage, test_dataset.id, image.storage_name, tuple(bbox))
            point_url = service_invoke.ensure_point_image_on_ftp(settings, ftp_tmp_dir, f"valpt{point_index}_{annotation.id}.jpg", crop)
        except Exception as exc:  # noqa: BLE001 - 单点位失败不中断其余点位
            row["reason"] = f"点位图准备失败:{exc.__class__.__name__}"
            detections.append({"label": "(点位图失败)", "score": 0.0, "bbox": bbox, "polygon": None})
            continue
        context = service_invoke.build_point_call_context(
            host=service.host or "127.0.0.1", test_dataset=test_dataset, point_id=annotation.id,
            image_url=point_url, deploy_config=service.deploy_config, settings=settings, port=service.port,
        )
        url, _headers, body, skipped = render_request(service.request_config, context)
        request_id = str(context.get("request_id") or "")
        waiting = response_mode == "callback"
        if waiting:
            callback_registry.register_validate(request_id, parse_config)
        try:
            started = _time.perf_counter()
            http_status, latency_ms, response = service_invoke.call_service(service.request_config, context)
            if http_status >= 400:
                row["reason"] = f"HTTP {http_status}"
                detections.append({"label": f"(HTTP {http_status})", "score": 0.0, "bbox": bbox, "polygon": None})
                continue
            if waiting:
                timeout_s = float((service.deploy_config or {}).get("callback_timeout_s") or 120)
                outcome = callback_registry.wait_validate(request_id, timeout_s)
                if outcome is None:
                    row["reason"] = f"回调超时({timeout_s:.0f}s)"
                    detections.append({"label": "(回调超时)", "score": 0.0, "bbox": bbox, "polygon": None})
                    continue
                if outcome.get("error"):
                    row["reason"] = str(outcome["error"])
                    detections.append({"label": "(调用失败)", "score": 0.0, "bbox": bbox, "polygon": None})
                    continue
                callback_payload = outcome.get("payload")
                point_detections = outcome.get("detections") or []
                latency_ms = (_time.perf_counter() - started) * 1000
            else:
                point_detections = service_invoke.parse_detections(service.parse_config, response)
            total_latency += latency_ms or 0.0
            actual = str(point_detections[0].get("label") or "") if point_detections else ""
            row["actual"] = actual or None
            if test_dataset.task_type == "reading":
                try:
                    ok = abs(float(actual) - float(expected)) <= (annotation.point_tolerance if annotation.point_tolerance is not None else tolerance)
                except ValueError:
                    ok = False
            else:
                actual_canonical = canonical_label(resolve_prediction_label(actual, class_names, label_groups), label_groups)
                ok = bool(actual) and actual_canonical == expected
                actual = actual_canonical
            row["ok"] = ok
            detections.append({
                "label": actual if ok or not expected else f"{actual or '(无返回)'} (期望:{expected})",
                "score": float(point_detections[0].get("score") or 0.0) if point_detections else 0.0,
                "bbox": bbox,
                "polygon": None,
            })
        finally:
            if waiting:
                callback_registry.discard_validate(request_id)
    ok_count = sum(1 for row in rows if row["ok"])
    total = len(rows)
    return ServiceValidateResponse(
        request_url=url,
        request_body=body,
        http_status=http_status,
        latency_ms=round(total_latency / total, 2) if total else 0.0,
        detections=[ParsedDetection(**item) for item in detections],
        skipped_placeholders=skipped,
        matched=ok_count,
        missed=total - ok_count,
        false_alarms=0,
        image_accuracy=round(ok_count / total, 4) if total else 1.0,
        callback_payload=callback_payload,
        raw_response=response,
    )


@router.post("/services/{service_id}/validate", response_model=ServiceValidateResponse)
def validate_service(
    service_id: str,
    payload: ServiceValidateRequest,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> ServiceValidateResponse:
    """试跑校验:一张测试图片走完整链路(FTP 分发 → 渲染 → 真实调用 → 解析 → 与预期比对)。

    图片分发到按次创建的临时目录(/AnalyseData/ywa_tmp_val_...),调用结束后整目录删除;
    附录N 异步服务在应答后才下载图片,延迟 2 分钟删,避免抢在容器取图之前。
    附录N 异步模式:picAnalyse 只回 ACK,等待 picAnalyseRetNotify 回调取真实结果比对。
    """

    import time as _time

    from app.algorithm_test import callback_registry, service_invoke

    service = deploy_service.get_service(session, service_id)
    if service.status != "running":
        raise ValidationError("algorithm_service_not_running", "服务不在运行状态,无法试跑。")
    test_dataset = test_datasets.get_test_dataset(session, payload.test_dataset_id)
    image = test_datasets.get_test_image_in_dataset(session, payload.test_dataset_id, payload.image_id)
    ftp_tmp_dir = service_invoke.new_ftp_tmp_dir("val")
    waiting = False  # finally 里要用:赋值前就异常时按同步清理
    context: dict = {}
    try:
        service_invoke.ensure_ftp_tmp_dir(settings, ftp_tmp_dir)
        if (test_dataset.task_type or "detect") in METRIC_POINT_TASK_TYPES:
            # 点位类(状态/读数):按标注框裁剪点位图逐点调用,value 直接比对
            return _run_point_validate(session, settings, storage, service, test_dataset, image, ftp_tmp_dir, payload.tolerance)
        service_invoke.ensure_image_on_ftp(settings, storage, image, ftp_dir=ftp_tmp_dir)
        session.commit()
        context = service_invoke.build_call_context(host=service.host or "127.0.0.1", test_dataset=test_dataset, image=image, deploy_config=service.deploy_config, settings=settings, port=service.port)
        from app.algorithm_test.jsonpath import render_request

        url, _headers, body, skipped = render_request(service.request_config, context)
        response_mode = str((service.deploy_config or {}).get("response_mode") or "sync")
        # 先登记回调等待再发起调用:回调可能抢在应答返回前到达
        waiting = response_mode == "callback"
        if waiting:
            callback_registry.register_validate(str(context.get("request_id") or ""), service.parse_config or {})
        started = _time.perf_counter()
        http_status, latency_ms, response = service_invoke.call_service(service.request_config, context)
        callback_payload = None
        if http_status >= 400:
            raise ValidationError("algorithm_service_call_failed", f"服务返回 HTTP {http_status}。")
        if waiting:
            # picAnalyse 只应答 ACK;真实结果等 picAnalyseRetNotify 回调(进程内等待)
            timeout_s = float((service.deploy_config or {}).get("callback_timeout_s") or 120)
            outcome = callback_registry.wait_validate(str(context.get("request_id") or ""), timeout_s)
            if outcome is None:
                raise ValidationError("appendix_n_callback_timeout", f"等待 picAnalyseRetNotify 回调超时({timeout_s:.0f}s)。")
            if outcome.get("error"):
                raise ValidationError("appendix_n_callback_failed", str(outcome["error"]))
            callback_payload = outcome.get("payload")
            detections = outcome.get("detections") or []
            latency_ms = (_time.perf_counter() - started) * 1000  # 端到端耗时:发起到回调
        else:
            detections = service_invoke.parse_detections(service.parse_config, response)
        annotations = list(session.scalars(select(TestAnnotation).where(TestAnnotation.test_image_id == image.id)))
        class_names = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == test_dataset.id))}
        from app.algorithm_test.metrics import build_label_groups

        label_groups = build_label_groups((service.parse_config or {}).get("type_class_map") or {}, class_names)
        if (test_dataset.task_type or "detect") == "classify":
            # classify 数据集:整图结论比对(无框,不做 IoU)
            comparison = service_invoke.compare_classify_with_expected(detections, annotations, class_names, label_groups=label_groups)
        else:
            comparison = service_invoke.compare_with_expected(detections, annotations, class_names, iou_threshold=payload.iou, label_groups=label_groups)
        return ServiceValidateResponse(
            request_url=url,
            request_body=body,
            http_status=http_status,
            latency_ms=round(latency_ms, 2),
            detections=[ParsedDetection(**item) for item in detections],
            skipped_placeholders=skipped,
            matched=comparison["matched"],
            missed=comparison["missed"],
            false_alarms=comparison["false_alarms"],
            image_accuracy=round(comparison["image_accuracy"], 4),
            callback_payload=callback_payload,
            raw_response=response,
        )
    finally:
        if waiting:
            callback_registry.discard_validate(str(context.get("request_id") or ""))
            service_invoke.delete_ftp_tmp_dir_delayed(settings, ftp_tmp_dir)
        else:
            service_invoke.delete_ftp_tmp_dir(settings, ftp_tmp_dir)


@router.get("/deploy/nodes")
def list_deploy_nodes(settings: Settings = Depends(get_settings)):
    """算法服务节点(独立配置列表):配置 + 在线状态 + services_supported。"""

    from app.settings.service import SettingsService

    nodes_out: list[dict] = []
    for node in SettingsService(settings).list_deploy_nodes():
        info: dict = {
            "id": node.get("id"),
            "name": node.get("name"),
            "url": node.get("url"),
            "token_configured": bool(str(node.get("token") or "").strip()),
            "enabled": bool(node.get("enabled", True)),
            "status": "offline",
            "services_supported": False,
        }
        if not node.get("enabled", True):
            info["error"] = "节点已停用。"
            nodes_out.append(info)
            continue
        try:
            deploy_service.check_node_services(node)
            info["services_supported"] = True
            info["status"] = "online"
        except Exception as exc:  # noqa: BLE001 - 单节点异常降级展示
            info["error"] = str(exc)
        nodes_out.append(info)
    return nodes_out


@router.get("/deploy/nodes/{node_id}/images")
def list_deploy_node_images(node_id: str, settings: Settings = Depends(get_settings)):
    """节点上已安装的 Docker 镜像(向导基础镜像下拉)。"""

    node = deploy_service.find_node(settings, node_id)
    try:
        return {"images": remote_client.list_images(node)}
    except (ValidationError, deploy_service.RemoteNodeUnavailable) as exc:
        raise ValidationError("deploy_node_images_failed", f"获取节点镜像列表失败:{exc}") from exc


@router.post("/deploy/nodes", status_code=201)
def add_deploy_node(payload: TrainingNodeCreate, settings: Settings = Depends(get_settings)):
    from app.settings.schemas import TrainingNodeOut
    from app.settings.service import SettingsService

    return TrainingNodeOut(**SettingsService(settings).add_deploy_node(payload))


@router.delete("/deploy/nodes/{node_id}", status_code=204, response_class=Response, response_model=None)
def delete_deploy_node(node_id: str, settings: Settings = Depends(get_settings)) -> None:
    from app.settings.service import SettingsService

    SettingsService(settings).delete_deploy_node(node_id)


@router.post("/deploy/nodes/test")
def test_deploy_node(payload: TrainingNodeTestRequest, settings: Settings = Depends(get_settings)):
    """连接测试:probe + /health 的 services_supported 检查(需 compute-agent v0.5.0+)。"""

    from app.settings.schemas import TrainingNodeTestResult

    if not payload.url.lower().startswith(("http://", "https://")):
        return TrainingNodeTestResult(ok=False, message="节点地址必须以 http:// 或 https:// 开头。")
    try:
        deploy_service.check_node_services({"url": payload.url, "token": payload.token})
        return TrainingNodeTestResult(ok=True, message="连接成功 · 支持算法服务部署(/services 可用)")
    except Exception as exc:  # noqa: BLE001
        return TrainingNodeTestResult(ok=False, message=str(exc))


# ---------------------------------------------------------------------------
# 测试任务与记录
# ---------------------------------------------------------------------------


@router.post("/tasks", status_code=201)
def post_task(payload: TestTaskCreate, session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestTaskResponse

    task = task_runner.create_task(
        session,
        name=payload.name,
        service_id=payload.service_id,
        test_dataset_id=payload.test_dataset_id,
        confidence=payload.confidence,
        iou=payload.iou,
        warmup_discard=payload.warmup_discard,
        tolerance=payload.tolerance,
    )
    return TestTaskResponse.model_validate(task)


@router.get("/tasks")
def get_tasks(status: str | None = Query(default=None), session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestTaskResponse

    query = select(AlgorithmTestTask).order_by(AlgorithmTestTask.created_at.desc())
    if status:
        query = query.where(AlgorithmTestTask.status == status)
    return [TestTaskResponse.model_validate(item) for item in session.scalars(query)]


@router.get("/tasks/{task_id}")
def get_task_detail(task_id: str, session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestTaskResponse

    return TestTaskResponse.model_validate(task_runner.get_task(session, task_id))


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: str, session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestTaskResponse

    return TestTaskResponse.model_validate(task_runner.cancel_task(session, task_id))


@router.delete("/tasks/{task_id}", status_code=204, response_class=Response, response_model=None)
def delete_task(task_id: str, session: Session = Depends(get_session)):
    """删除终态任务:测试记录/每图结果/复核标记随外键级联清理;执行中任务需先取消。"""
    task_runner.delete_task(session, task_id)


@router.post("/tasks/{task_id}/rerun", status_code=201)
def rerun_task(task_id: str, session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestTaskResponse

    return TestTaskResponse.model_validate(task_runner.rerun_task(session, task_id))


@router.get("/dashboard")
def get_metrics_dashboard(q: str = Query(default=""), task_type: str = Query(default=""), session: Session = Depends(get_session)):
    """算法指标看板:每个 算法服务 × 测试数据集 的最新一条记录指标汇总。

    q 按服务名/模型名/数据集名模糊匹配;task_type 按数据集任务类型过滤。
    runs 为该组的历史测试次数(最新记录的指标即"当前指标")。
    """

    from app.core.models import AlgorithmService, AlgorithmTestTask

    services = {item.id: item.name for item in session.scalars(select(AlgorithmService))}
    datasets = {item.id: item for item in session.scalars(select(TestDataset))}
    tasks = {item.id: item for item in session.scalars(select(AlgorithmTestTask))}
    keyword = (q or "").strip().lower()
    latest: dict[tuple[str, str], dict] = {}
    runs: dict[tuple[str, str], int] = {}
    for record in session.scalars(select(AlgorithmTestRecord).order_by(AlgorithmTestRecord.created_at.desc(), AlgorithmTestRecord.id)):
        key = (record.service_id, record.test_dataset_id)
        runs[key] = runs.get(key, 0) + 1
        if key in latest:
            continue
        task = tasks.get(record.task_id)
        dataset = datasets.get(record.test_dataset_id)
        metrics = record.metrics_auto or {}
        overall = metrics.get("overall") if isinstance(metrics.get("overall"), dict) else {}
        classify = metrics.get("classify") if isinstance(metrics.get("classify"), dict) else {}
        point = metrics.get("point") if isinstance(metrics.get("point"), dict) else {}
        latest[key] = {
            "service_id": record.service_id,
            "service_name": services.get(record.service_id, ""),
            "model_name": record.model_name or "",
            "model_version": record.model_version or "",
            "test_dataset_id": record.test_dataset_id,
            "test_dataset_name": record.test_dataset_name,
            "test_dataset_version": record.test_dataset_version,
            "task_type": dataset.task_type if dataset is not None else "",
            "task_status": task.status if task is not None else "",
            "record_id": record.id,
            "params": record.params or {},
            "map50": metrics.get("map50"),
            "map50_95": metrics.get("map50_95"),
            "precision": overall.get("precision") if overall else classify.get("macro_precision"),
            "recall": overall.get("recall") if overall else classify.get("macro_recall"),
            "f1": overall.get("f1") if overall else classify.get("macro_f1"),
            "accuracy": classify.get("top1_accuracy") or point.get("accuracy") or overall.get("image_accuracy"),
            "mae": point.get("mae"),
            "p95_latency_ms": (record.latency_stats or {}).get("p95"),
            "runs": 0,  # 计数在遍历结束后回填
            "created_at": record.created_at,
        }
    rows = []
    for key, row in latest.items():
        row["runs"] = runs[key]
        haystack = f"{row['service_name']}{row['model_name']}{row['model_version']}{row['test_dataset_name']}".lower()
        if keyword and keyword not in haystack:
            continue
        if task_type and row["task_type"] != task_type:
            continue
        rows.append(row)
    return rows


@router.get("/records")
def list_records(session: Session = Depends(get_session)):
    from app.algorithm_test.schemas import TestRecordSummaryResponse

    rows: list[TestRecordSummaryResponse] = []
    for item in session.scalars(select(AlgorithmTestRecord).order_by(AlgorithmTestRecord.created_at.desc())):
        metrics = item.metrics_auto or {}
        latency = item.latency_stats or {}
        rows.append(TestRecordSummaryResponse(
            id=item.id,
            task_id=item.task_id,
            service_id=item.service_id,
            model_id=item.model_id,
            model_name=item.model_name,
            model_version=item.model_version,
            test_dataset_id=item.test_dataset_id,
            test_dataset_name=item.test_dataset_name,
            test_dataset_version=item.test_dataset_version,
            params=item.params,
            map50=metrics.get("map50"),
            map50_95=metrics.get("map50_95"),
            top1_accuracy=(
                ((metrics.get("classify") or {}).get("top1_accuracy") if isinstance(metrics.get("classify"), dict) else None)
                or ((metrics.get("point") or {}).get("accuracy") if isinstance(metrics.get("point"), dict) else None)
            ),
            p95_latency_ms=latency.get("p95"),
            created_at=item.created_at,
        ))
    return rows


@router.get("/records/{record_id}")
def get_record(record_id: str, session: Session = Depends(get_session)):
    record = session.get(AlgorithmTestRecord, record_id)
    if record is None:
        raise NotFoundError("algorithm_test_record_not_found", "Test record was not found.")
    return {
        "id": record.id,
        "task_id": record.task_id,
        "service_id": record.service_id,
        "model_name": record.model_name,
        "model_version": record.model_version,
        "test_dataset_id": record.test_dataset_id,
        "test_dataset_name": record.test_dataset_name,
        "test_dataset_version": record.test_dataset_version,
        "params": record.params,
        "metrics_auto": record.metrics_auto,
        "metrics_reviewed": record.metrics_reviewed,
        "latency_stats": record.latency_stats,
        "error_message": record.error_message,
        "created_at": record.created_at,
    }


@router.get("/records/{record_id}/images-metrics.csv")
def export_record_image_metrics(record_id: str, request: Request):
    """逐图/逐点位指标明细 CSV(检测口径:每图 tp/fp/fn;点位口径:每点位期望/实际/判定)。"""

    import csv
    import io

    from app.algorithm_test import metrics as metrics_module
    from app.algorithm_test import task_runner

    session_factory = request.app.state.database.session_factory
    # 点位类(status/reading):逐点位一行,期望/实际/判定/误差
    dataset = task_runner._record_dataset(session_factory, record_id)
    if dataset is not None and dataset.task_type in METRIC_POINT_TASK_TYPES:
        points, params, point_labels, point_groups = task_runner._load_point_records(session_factory, record_id)
        tolerance = float(params.get("tolerance") or 0.0)
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["file_name", "image_id", "point_index", "point_class", "expected", "actual", "ok", "diff", "tolerance", "status"])
        for point in points:
            if dataset.task_type == "reading":
                try:
                    expected = float(point.expected)
                except ValueError:
                    expected = None
                try:
                    actual = float(str(point.actual)) if point.actual is not None else None
                except ValueError:
                    actual = None
                if expected is None or actual is None:
                    ok, diff = False, ""
                else:
                    diff = round(actual - expected, 4)
                    ok = abs(diff) <= (point.tolerance if point.tolerance is not None else tolerance)
                writer.writerow([point.file_name, point.image_id, point.point_index, point.point_class, point.expected, point.actual if point.actual is not None else "", "1" if ok else "0", diff, point.tolerance if point.tolerance is not None else tolerance, point.status])
            else:
                # 状态口径与指标一致:双侧 id→名称 + 等价组归一后比对
                from app.algorithm_test.metrics import canonical_label, resolve_prediction_label

                expected = canonical_label(resolve_prediction_label(point.expected, point_labels, point_groups), point_groups)
                actual = canonical_label(resolve_prediction_label(str(point.actual or ""), point_labels, point_groups), point_groups) if point.actual else ""
                ok = point.status == "ok" and point.actual is not None and actual == expected and actual != ""
                writer.writerow([point.file_name, point.image_id, point.point_index, point.point_class, expected, actual, "1" if ok else "0", "", "", point.status])
        content = "﻿" + buffer.getvalue()
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename=record-{record_id}-points.csv"},
        )

    metric_images, params = task_runner._load_metric_images(session_factory, record_id)
    conf = float(params.get("confidence", 0.25))
    iou = float(params.get("iou", 0.5))
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["file_name", "image_id", "gt_count", "pred_count", "tp", "fp", "fn", "image_accuracy", "image_precision", "image_recall"])
    # 与指标引擎同口径:conf 判定运行点切片后再匹配(低于 conf 的预测不计 TP)
    for image in metrics_module.slice_by_conf(metric_images, conf):
        pairs = metrics_module.match_image(image, iou)
        tp = len(pairs)
        matched_preds = {pair[0] for pair in pairs}
        matched_gts = {pair[1] for pair in pairs}
        pred_count = len(image.detections)
        fp = pred_count - tp
        fn = sum(1 for index, truth in enumerate(image.ground_truth) if not truth.difficult and index not in matched_gts)
        accuracy = 1 if fp == 0 and fn == 0 else 0
        precision = tp / (tp + fp) if tp + fp else ""
        recall = tp / (tp + fn) if tp + fn else ""
        writer.writerow([image.file_name or image.image_id, image.image_id, len(image.ground_truth), pred_count, tp, fp, fn, accuracy, precision, recall])
    content = "﻿" + buffer.getvalue()  # BOM:Excel 直接打开不乱码
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=record-{record_id}-images.csv"},
    )


@router.get("/records/{record_id}/images")
def get_record_images(record_id: str, offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200), session: Session = Depends(get_session)):
    from app.core.models import AlgorithmTestImageResult

    record = session.get(AlgorithmTestRecord, record_id)
    if record is None:
        raise NotFoundError("algorithm_test_record_not_found", "Test record was not found.")
    marks_by_result: dict[str, list[dict]] = {}
    for mark in test_review.list_review_marks(session, record_id):
        marks_by_result.setdefault(mark.image_result_id, []).append({
            "target": mark.target, "target_index": mark.target_index, "mark": mark.mark, "note": mark.note,
        })
    query = select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id).order_by(AlgorithmTestImageResult.created_at)
    items = list(session.scalars(query.offset(offset).limit(limit)))
    total = session.scalar(select(func.count()).select_from(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id)) or 0
    return {"items": [
        {
            "id": item.id,
            "test_image_id": item.test_image_id,
            "status": item.status,
            "http_status": item.http_status,
            "error": item.error,
            "latency_ms": item.latency_ms,
            "predictions": item.predictions,
            "reviewed": item.reviewed,
            "review_marks": marks_by_result.get(item.id, []),
        }
        for item in items
    ], "total": total, "offset": offset}


@router.get("/records/{record_id}/images/{image_result_id}/detail")
def get_record_image_detail(record_id: str, image_result_id: str, session: Session = Depends(get_session)):
    """复核模式数据源:每图结果 + 该图预期标注(按 sort_order,与 match 下标对齐)。"""

    from app.core.models import AlgorithmTestImageResult as ResultModel
    from app.core.models import TestAnnotation, TestClassLabel, TestImage as TestImageModel

    record = test_review.get_record(session, record_id)
    result = session.get(ResultModel, image_result_id)
    if result is None or result.record_id != record_id:
        raise NotFoundError("algorithm_test_record_image_not_found", "Image result was not found in this record.")
    task = session.get(AlgorithmTestTask, record.task_id)
    response_mode = str(((task.snapshot or {}).get("deploy_config") or {}).get("response_mode") or "sync") if task else "sync"
    image = session.get(TestImageModel, result.test_image_id)
    annotations = list(
        session.scalars(
            select(TestAnnotation)
            .where(TestAnnotation.test_image_id == result.test_image_id)
            .order_by(TestAnnotation.sort_order, TestAnnotation.created_at, TestAnnotation.id)
        )
    )
    dataset_id = image.test_dataset_id if image else (annotations[0].test_dataset_id if annotations else None)
    class_labels = {
        item.id: {"name": item.name, "color": item.color}
        for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == dataset_id))
    } if dataset_id else {}
    return {
        "id": result.id,
        "test_image_id": result.test_image_id,
        "image_url": api_image_url(image.id) if image else None,
        "width": image.width if image else None,
        "height": image.height if image else None,
        "status": result.status,
        "latency_ms": result.latency_ms,
        "predictions": result.predictions,
        "request_payload": result.request_payload,
        "response_payload": result.response_payload,
        "response_mode": response_mode,
        "reviewed": result.reviewed,
        "review_marks": [
            {"target": mark.target, "target_index": mark.target_index, "mark": mark.mark, "note": mark.note}
            for mark in test_review.list_review_marks(session, record_id)
            if mark.image_result_id == result.id
        ],
        "ground_truth": [
            {
                "index": index,
                "label": class_labels.get(annotation.test_class_id, {}).get("name", ""),
                "color": class_labels.get(annotation.test_class_id, {}).get("color", "#22c55e"),
                "type": annotation.type,
                "bbox": [annotation.x, annotation.y, annotation.width, annotation.height] if annotation.x is not None else None,
                "polygon": annotation.polygon,
                "difficult": annotation.difficult,
            }
            for index, annotation in enumerate(annotations)
        ],
    }


def api_image_url(image_id: str) -> str:
    return f"/api/algorithm-test/images/{image_id}/file"


@router.post("/records/{record_id}/reviews")
def submit_reviews(record_id: str, payload: dict, session: Session = Depends(get_session)):
    """批量提交复核标记;同目标重复提交以最后一次为准。"""

    marks = payload.get("marks") if isinstance(payload, dict) else None
    if not isinstance(marks, list):
        raise ValidationError("review_marks_invalid", "body.marks 必须是数组。")
    count = test_review.submit_review_marks(session, record_id, marks)
    return {"accepted": count}


@router.post("/records/{record_id}/finish-review")
def finish_review(record_id: str, session: Session = Depends(get_session)):
    record = test_review.finish_review(session, record_id)
    return {"id": record.id, "metrics_reviewed": record.metrics_reviewed}


@router.post("/records/compare")
def compare_records(payload: dict, session: Session = Depends(get_session)):
    record_a = str((payload or {}).get("record_a") or "")
    record_b = str((payload or {}).get("record_b") or "")
    if not record_a or not record_b:
        raise ValidationError("compare_records_required", "record_a 与 record_b 必填。")
    return test_review.compare_records(session, record_a, record_b)


# ---------------------------------------------------------------------------
# 附录N 回调接收(异步协议:分析主机主动回调平台)
# ---------------------------------------------------------------------------


@router.post("/callback/picAnalyseRetNotify")
def pic_analyse_ret_notify(payload: dict, session: Session = Depends(get_session)):
    """分析结果反馈(附录N 3.2):按 requestId 关联测试任务的每图结果。

    返回 {code:200/400/500} 与附录N 表N.8 对齐;业务级失败(结果 code 非 2000)
    已落到每图结果,回调本身仍回 200。
    """

    from app.algorithm_test import callback_registry
    from app.core.models import AlgorithmTestRecord

    request_id = str((payload or {}).get("requestId") or "")
    if not request_id:
        return {"code": 400}
    result = session.scalar(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.request_id == request_id))
    if result is None:
        # 试跑校验(无任务记录)的回调:由进程内等待者接管解析
        if callback_registry.handle_validate(request_id, payload, service_invoke.parse_appendix_n_callback):
            return {"code": 200}
        return {"code": 400}
    record = session.get(AlgorithmTestRecord, result.record_id)
    task = session.get(AlgorithmTestTask, record.task_id) if record else None
    parse_config = ((task.snapshot or {}).get("parse_config") if task else None) or {}
    # 点位类任务(status/reading):value 即结论,且预测需合并 pending 行里的点位占位
    dataset = session.get(TestDataset, task.test_dataset_id) if task else None
    point_mode = dataset.task_type if dataset is not None and dataset.task_type in METRIC_POINT_TASK_TYPES else ""
    if point_mode:
        parse_config = {**parse_config, "point_mode": point_mode}
    try:
        detections = service_invoke.parse_appendix_n_callback(payload, parse_config)
        if point_mode:
            # pending 行的 predictions[0] 带点位占位(annotation_id/bbox/point_index),
            # 与解析出的结论合并——比对与指标按 annotation_id 关联期望值
            placeholder = dict((result.predictions or [{}])[0])
            detection = detections[0] if detections else {}
            placeholder.update({
                "label": str(detection.get("label") or ""),
                "score": float(detection.get("score") or 0.0),
                "value": str(detection.get("value") or ""),
            })
            detections = [placeholder]
        result.predictions = detections
        result.status = "ok"
        result.error = None
        result.response_payload = payload if isinstance(payload, dict) else None
        session.commit()
        callback_registry.resolve(request_id)
        return {"code": 200}
    except ValidationError as exc:
        result.status = "call_failed"
        result.error = exc.message
        result.response_payload = payload if isinstance(payload, dict) else None
        session.commit()
        callback_registry.resolve(request_id)
        return {"code": 200}


@router.post("/callback/algorithmUpdateResult")
def algorithm_update_result(payload: dict):
    """算法更新结果反馈(附录N 3.4):{requestId, result: 0|1}。"""

    from app.algorithm_test import algorithm_update

    request_id = str((payload or {}).get("requestId") or "")
    result = str((payload or {}).get("result") or "")
    if not request_id or result not in ("0", "1", 0, 1):
        return {"code": 400}
    algorithm_update.receive_update_result(request_id, str(result))
    return {"code": 200}


@router.post("/appendix-n/algorithm-update")
def push_algorithm_update(payload: dict, session: Session = Depends(get_session), storage: Storage = Depends(get_storage), settings: Settings = Depends(get_settings)):
    """向外部附录N 分析主机推送算法更新(组包→FTP→algorithmUpdate→等回调)。"""

    from app.algorithm_test import algorithm_update

    model_id = str((payload or {}).get("model_id") or "")
    target_url = str((payload or {}).get("target_url") or "").strip()
    if not model_id or not target_url:
        raise ValidationError("algorithm_update_payload_invalid", "model_id 与 target_url 必填。")
    if not target_url.lower().startswith(("http://", "https://")):
        raise ValidationError("algorithm_update_payload_invalid", "target_url 必须以 http:// 或 https:// 开头。")
    return algorithm_update.push_update(
        session,
        storage,
        settings,
        model_id=model_id,
        target_url=target_url,
        ftp_dir=str((payload or {}).get("ftp_dir") or "/ywa-algo-update"),
        timeout_seconds=float((payload or {}).get("timeout_s") or 300),
    )


# ---------------------------------------------------------------------------
# 图片文件与缩略图(独立 file_router)
# ---------------------------------------------------------------------------


@file_router.get("/{image_id}/file", name="get_test_image_file")
def get_image_file(image_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> FileResponse:
    image = test_datasets.get_test_image(session, image_id)
    path = storage.test_image_path(image.test_dataset_id, image.storage_name)
    if not path.is_file():
        raise NotFoundError("test_image_file_not_found", "The managed test image file was not found.")
    return FileResponse(path, media_type=_media_type(path), filename=image.file_name)


@file_router.get("/{image_id}/thumbnail", name="get_test_image_thumbnail")
def get_image_thumbnail(image_id: str, session: Session = Depends(get_session), storage: Storage = Depends(get_storage)) -> FileResponse:
    image = test_datasets.get_test_image(session, image_id)
    try:
        thumbnail = storage.ensure_test_thumbnail(image.test_dataset_id, image.id, image.storage_name)
    except ValidationError:
        # 生成失败时退回原图,保证列表仍有图可显示。
        thumbnail = storage.test_image_path(image.test_dataset_id, image.storage_name)
    if not thumbnail.is_file():
        raise NotFoundError("test_image_file_not_found", "The managed test image file was not found.")
    return FileResponse(thumbnail, media_type="image/jpeg")
