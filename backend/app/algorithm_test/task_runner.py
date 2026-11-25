"""测试任务执行器:queued → preparing(FTP 分发) → running(逐张调用) → computing(指标) → 终态。

约束:同一服务同时只跑一个任务(延迟指标独占);取消协作式(每张图间隙检查);
重跑以原任务参数+服务配置快照新建任务;服务重启时非终态任务落 failed、
queued 任务由常驻调度线程重新拾起。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.algorithm_test import deploy_service, service_invoke
from app.algorithm_test.metrics import DetectionInput, GroundTruthInput, ImageInput, compute_metrics, latency_percentiles
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import (
    AlgorithmService,
    AlgorithmTestImageResult,
    AlgorithmTestRecord,
    AlgorithmTestTask,
    TestAnnotation,
    TestClassLabel,
    TestDataset,
    TestImage,
)
from app.core.storage import Storage
from app.core.time import utc_now

logger = logging.getLogger("ywa")

TERMINAL_STATUSES = ("completed", "failed", "canceled")

# task_id → 取消事件
_cancel_events: dict[str, threading.Event] = {}
# app 级依赖(main.py lifespan 注入;测试里可换 fake)
_dependencies: dict[str, Any] = {}
_scheduler_started = False
_scheduler_lock = threading.Lock()


class _Cancelled(Exception):
    pass


def configure(session_factory: sessionmaker[Session], storage: Storage, settings: Settings) -> None:
    _dependencies["session_factory"] = session_factory
    _dependencies["storage"] = storage
    _dependencies["settings"] = settings
    ensure_scheduler()


def ensure_scheduler() -> None:
    global _scheduler_started
    if "session_factory" not in _dependencies:
        return
    with _scheduler_lock:
        if _scheduler_started:
            return
        _scheduler_started = True

    def loop() -> None:
        while True:
            try:
                _schedule_once()
            except Exception as exc:  # noqa: BLE001 - 调度循环永不退出
                logger.warning("测试任务调度循环异常:%s", exc)
            time.sleep(1.5)

    threading.Thread(target=loop, daemon=True, name="algorithm-test-scheduler").start()


def _schedule_once() -> None:
    factory: sessionmaker[Session] = _dependencies["session_factory"]
    with factory() as session:
        queued = list(session.scalars(select(AlgorithmTestTask).where(AlgorithmTestTask.status == "queued").order_by(AlgorithmTestTask.created_at)))
        if not queued:
            return
        active_services = set(
            session.scalars(
                select(AlgorithmTestTask.service_id).where(AlgorithmTestTask.status.in_(("preparing", "running", "computing")))
            )
        )
        for task in queued:
            if task.service_id in active_services:
                continue
            task.status = "preparing"
            session.commit()
            active_services.add(task.service_id)
            threading.Thread(target=_run_task, args=(task.id,), daemon=True, name=f"algo-test-{task.id}").start()


def recover_orphaned() -> None:
    """服务重启:非终态任务落 failed(执行线程已丢失),queued 留给调度器。"""

    if "session_factory" not in _dependencies:
        return
    factory: sessionmaker[Session] = _dependencies["session_factory"]
    with factory() as session:
        tasks = list(session.scalars(select(AlgorithmTestTask).where(AlgorithmTestTask.status.in_(("preparing", "running", "computing")))))
        for task in tasks:
            task.status = "failed"
            task.error_message = "平台服务重启导致任务中断,可重跑。"
            task.finished_at = utc_now()
            _unlock_dataset(session, task.test_dataset_id)
        if tasks:
            session.commit()


# ---------------------------------------------------------------------------
# 任务生命周期 API
# ---------------------------------------------------------------------------


def get_task(session: Session, task_id: str) -> AlgorithmTestTask:
    task = session.get(AlgorithmTestTask, task_id)
    if task is None:
        raise NotFoundError("algorithm_test_task_not_found", "Test task was not found.")
    return task


def create_task(
    session: Session,
    *,
    name: str,
    service_id: str,
    test_dataset_id: str,
    confidence: float,
    iou: float,
    warmup_discard: int = 3,
) -> AlgorithmTestTask:
    service = deploy_service.get_service(session, service_id)
    if service.status != "running":
        raise ValidationError("algorithm_service_not_running", "算法服务不在运行状态,无法创建测试任务。")
    dataset = session.get(TestDataset, test_dataset_id)
    if dataset is None:
        raise NotFoundError("test_dataset_not_found", "Test dataset was not found.")
    if dataset.status == "locked":
        raise ConflictError("test_dataset_locked", "该测试数据集正被其他任务使用。")
    has_image = session.scalar(select(TestImage.id).where(TestImage.test_dataset_id == test_dataset_id).limit(1))
    if not has_image:
        raise ValidationError("test_dataset_empty", "该测试数据集没有图片。")
    model = service.model
    task = AlgorithmTestTask(
        id=new_id("att"),
        name=name,
        service_id=service.id,
        test_dataset_id=test_dataset_id,
        status="queued",
        params={"confidence": confidence, "iou": iou, "warmup_discard": warmup_discard},
        snapshot={
            "request_config": service.request_config,
            "parse_config": service.parse_config,
            "deploy_config": service.deploy_config,
            "host": service.host,
            "model_id": service.model_id,
            "model_name": model.name if model else "",
            "model_version": model.version if model else "",
        },
    )
    # 数据集锁在任务真正开始执行时加(_create_record):queued 排队期间允许同数据集继续排队
    session.add(task)
    session.commit()
    session.refresh(task)
    ensure_scheduler()
    return task


def cancel_task(session: Session, task_id: str) -> AlgorithmTestTask:
    task = get_task(session, task_id)
    if task.status in TERMINAL_STATUSES:
        return task
    event = _cancel_events.get(task_id)
    if event is not None:
        event.set()
    task.status = "canceled"
    task.error_message = "已取消。"
    task.finished_at = utc_now()
    _unlock_dataset(session, task.test_dataset_id)
    session.commit()
    session.refresh(task)
    return task


def rerun_task(session: Session, task_id: str) -> AlgorithmTestTask:
    source = get_task(session, task_id)
    params = source.params or {}
    return create_task(
        session,
        name=f"{source.name} (重跑)",
        service_id=source.service_id,
        test_dataset_id=source.test_dataset_id,
        confidence=float(params.get("confidence", 0.25)),
        iou=float(params.get("iou", 0.5)),
        warmup_discard=int(params.get("warmup_discard", 3)),
    )


def _unlock_dataset(session: Session, test_dataset_id: str) -> None:
    dataset = session.get(TestDataset, test_dataset_id)
    if dataset is not None and dataset.status == "locked":
        dataset.status = "ready"


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------


def _run_task(task_id: str) -> None:
    factory: sessionmaker[Session] = _dependencies["session_factory"]
    storage: Storage = _dependencies["storage"]
    settings: Settings = _dependencies["settings"]
    cancel_event = threading.Event()
    _cancel_events[task_id] = cancel_event

    def update(**fields: Any) -> None:
        with factory() as session:
            task = session.get(AlgorithmTestTask, task_id)
            if task is None:
                return
            for key, value in fields.items():
                setattr(task, key, value)
            session.commit()

    def finish_unlock() -> None:
        with factory() as session:
            task = session.get(AlgorithmTestTask, task_id)
            if task is not None:
                _unlock_dataset(session, task.test_dataset_id)
            session.commit()

    try:
        record_id = _create_record(factory, task_id)
        image_ids = _stage_images(factory, task_id)
        update(status="running", progress=0.0)
        latencies = _call_images(factory, storage, settings, task_id, record_id, image_ids, cancel_event)
        if cancel_event.is_set():
            raise _Cancelled()
        _compute_record_metrics(factory, record_id, latencies)
        update(status="completed", progress=100.0, finished_at=utc_now())
        finish_unlock()
    except _Cancelled:
        update(status="canceled", error_message="已取消,已跑部分保留在记录中。", finished_at=utc_now())
        finish_unlock()
    except Exception as exc:  # noqa: BLE001 - 失败必须落到状态
        logger.warning("测试任务 %s 失败:%s", task_id, exc)
        update(status="failed", error_message=str(exc)[:800], finished_at=utc_now())
        finish_unlock()
    finally:
        _cancel_events.pop(task_id, None)


def _create_record(factory: sessionmaker[Session], task_id: str) -> str:
    """任务开始即建记录:取消/失败也保留已跑的每图结果。"""

    with factory() as session:
        task = get_task(session, task_id)
        dataset = session.get(TestDataset, task.test_dataset_id)
        service = session.get(AlgorithmService, task.service_id)
        snapshot = task.snapshot or {}
        # 执行期锁定数据集(禁止改标注);终态统一解锁
        dataset.status = "locked"
        record = AlgorithmTestRecord(
            id=new_id("arec"),
            task_id=task.id,
            service_id=service.id,
            model_id=str(snapshot.get("model_id") or ""),
            model_name=str(snapshot.get("model_name") or ""),
            model_version=str(snapshot.get("model_version") or ""),
            test_dataset_id=dataset.id,
            test_dataset_name=dataset.name,
            test_dataset_version=dataset.version,
            params=task.params or {},
        )
        session.add(record)
        task.started_at = utc_now()
        session.commit()
        return record.id


def _stage_images(factory: sessionmaker[Session], task_id: str) -> list[str]:
    """preparing:按数据集顺序取全部图片 id。"""

    with factory() as session:
        task = get_task(session, task_id)
        return list(
            session.scalars(
                select(TestImage.id).where(TestImage.test_dataset_id == task.test_dataset_id).order_by(TestImage.created_at, TestImage.id)
            )
        )


def _call_images(factory: sessionmaker[Session], storage: Storage, settings: Settings, task_id: str, record_id: str, image_ids: list[str], cancel_event: threading.Event) -> list[float]:
    """running:逐张 FTP 分发(幂等) + 调用;返回成功调用的延迟列表。"""

    latencies: list[float] = []
    total = len(image_ids)
    for index, image_id in enumerate(image_ids):
        if cancel_event.is_set():
            raise _Cancelled()
        with factory() as session:
            task = get_task(session, task_id)
            dataset = session.get(TestDataset, task.test_dataset_id)
            image = session.get(TestImage, image_id)
            # 幂等分发:已有 ftp_path 直接跳过
            for attempt in range(3):
                try:
                    service_invoke.ensure_image_on_ftp(settings, storage, dataset, image)
                    session.commit()
                    break
                except Exception as exc:  # noqa: BLE001 - 单图失败不中断任务
                    if attempt == 2:
                        logger.warning("测试图片 %s FTP 分发失败:%s", image_id, exc)
                    session.rollback()
            if not image.ftp_path:
                session.add(AlgorithmTestImageResult(
                    id=new_id("air"), record_id=record_id, test_image_id=image_id, status="skipped", error="ftp_upload_failed",
                ))
                session.commit()
                continue
            context = service_invoke.build_call_context(
                host=str((task.snapshot or {}).get("host") or "127.0.0.1"),
                test_dataset=dataset,
                image=image,
                deploy_config=(task.snapshot or {}).get("deploy_config") or {},
            )
            try:
                http_status, latency_ms, response = service_invoke.call_service((task.snapshot or {}).get("request_config") or {}, context)
                if http_status >= 400:
                    detections, result_status, error_text = [], "call_failed", f"HTTP {http_status}"
                else:
                    detections = service_invoke.parse_detections((task.snapshot or {}).get("parse_config") or {}, response)
                    result_status, error_text = "ok", None
                    latencies.append(latency_ms)
            except ValidationError as exc:
                http_status, latency_ms = None, None
                detections, result_status, error_text = [], "call_failed", exc.message
            session.add(AlgorithmTestImageResult(
                id=new_id("air"),
                record_id=record_id,
                test_image_id=image_id,
                status=result_status,
                http_status=http_status,
                error=error_text,
                latency_ms=round(latency_ms, 2) if latency_ms is not None else None,
                predictions=detections,
            ))
            session.commit()
        with factory() as session:
            task = session.get(AlgorithmTestTask, task_id)
            task.progress = round((index + 1) * 100.0 / total, 1)
            session.commit()
    return latencies


def _compute_record_metrics(factory: sessionmaker[Session], record_id: str, latencies: list[float]) -> None:
    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        task = session.get(AlgorithmTestTask, record.task_id)
        dataset = session.get(TestDataset, record.test_dataset_id)
        class_labels = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == dataset.id))}
        annotations_by_image: dict[str, list[TestAnnotation]] = {}
        for annotation in session.scalars(select(TestAnnotation).where(TestAnnotation.test_dataset_id == dataset.id)):
            annotations_by_image.setdefault(annotation.test_image_id, []).append(annotation)
        metric_images: list[ImageInput] = []
        for result in session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id, AlgorithmTestImageResult.status == "ok")):
            image = session.get(TestImage, result.test_image_id)
            metric_images.append(_metric_image(image, result.predictions or [], annotations_by_image.get(result.test_image_id, []), class_labels))
        params = task.params or {}
        record.metrics_auto = compute_metrics(
            metric_images,
            task_type=dataset.task_type,
            conf=float(params.get("confidence", 0.25)),
            iou=float(params.get("iou", 0.5)),
        )
        record.latency_stats = latency_percentiles(latencies, warmup_discard=int(params.get("warmup_discard", 3)))
        session.commit()


def _metric_image(image: TestImage, predictions: list[dict], annotations: list[TestAnnotation], class_labels: dict[str, str]) -> ImageInput:
    detections = [
        DetectionInput(
            label=str(item.get("label") or ""),
            score=float(item.get("score") or 0.0),
            bbox=tuple(item["bbox"]) if item.get("bbox") else None,  # type: ignore[arg-type]
            polygon=tuple((point[0], point[1]) for point in item["polygon"]) if item.get("polygon") else None,  # type: ignore[arg-type]
        )
        for item in predictions
    ]
    ground_truth = [
        GroundTruthInput(
            label=class_labels.get(annotation.test_class_id, ""),
            bbox=(float(annotation.x), float(annotation.y), float(annotation.width or 0), float(annotation.height or 0)) if annotation.x is not None else None,
            polygon=tuple((point[0], point[1]) for point in annotation.polygon) if annotation.polygon else None,  # type: ignore[arg-type]
            difficult=bool(annotation.difficult),
        )
        for annotation in annotations
    ]
    return ImageInput(image_id=image.id, file_name=image.file_name, detections=detections, ground_truth=ground_truth)
