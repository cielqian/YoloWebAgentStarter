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

from app.core.errors import ConflictError, NotFoundError, ValidationError

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.algorithm_test import deploy_service, service_invoke
from app.algorithm_test.jsonpath import render_request
from app.algorithm_test.metrics import (
    DetectionInput,
    GroundTruthInput,
    ImageInput,
    POINT_TASK_TYPES,
    PointInput,
    build_label_groups,
    canonical_label,
    compute_metrics,
    compute_point_metrics,
    latency_percentiles,
    resolve_prediction_label,
)
from app.core.config import Settings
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
    # 附录N 回调等待中的每图结果(request_id 已落但无回调)标记超时失败
    with factory() as session:
        pending = list(
            session.scalars(
                select(AlgorithmTestImageResult).where(
                    AlgorithmTestImageResult.request_id.is_not(None),
                    AlgorithmTestImageResult.status == "ok",
                )
            )
        )
        for result in pending:
            if not (result.predictions or []):
                result.status = "call_failed"
                result.error = "平台重启导致回调等待中断(appendix_n_callback_lost)。"
        if pending:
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
    tolerance: float = 0.0,
) -> AlgorithmTestTask:
    service = deploy_service.get_service(session, service_id)
    if service.status != "running":
        raise ValidationError("algorithm_service_not_running", "算法服务不在运行状态,无法创建测试任务。")
    dataset = session.get(TestDataset, test_dataset_id)
    if dataset is None:
        raise NotFoundError("test_dataset_not_found", "Test dataset was not found.")
    if dataset.status == "locked":
        raise ConflictError("test_dataset_locked", "该测试数据集正被其他任务使用。")
    if dataset.task_type in POINT_TASK_TYPES:
        has_annotation = session.scalar(select(TestAnnotation.id).where(TestAnnotation.test_dataset_id == test_dataset_id).limit(1))
        if not has_annotation:
            raise ValidationError("test_dataset_no_points", "点位类数据集还没有点位标注(框),无法创建测试任务。")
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
        params={"confidence": confidence, "iou": iou, "warmup_discard": warmup_discard, "tolerance": tolerance},
        snapshot={
            "request_config": service.request_config,
            "parse_config": service.parse_config,
            "deploy_config": service.deploy_config,
            "host": service.host,
            "port": service.port,
            "model_id": service.model_id,
            "algo_name": service.algo_name,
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


def delete_task(session: Session, task_id: str) -> None:
    """删除终态任务及其全部记录:级联清理测试记录/每图结果/复核标记。

    排队/执行中的任务不允许删除(先取消),避免执行线程写已删除的行。
    """
    task = get_task(session, task_id)
    if task.status not in TERMINAL_STATUSES:
        raise ValidationError("algorithm_test_task_active", "任务还在排队或执行中,请先取消再删除。")
    session.delete(task)
    session.commit()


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

    ftp_tmp_dir = ""  # finally 里要用:建目录之前就抛异常时保持为空
    try:
        record_id = _create_record(factory, task_id)
        image_ids = _stage_images(factory, task_id)
        # 本次执行的临时分发目录:/AnalyseData/ywa_tmp_...,图片传完/任务结束后整目录删除
        ftp_tmp_dir = service_invoke.new_ftp_tmp_dir(f"task{task_id[-6:]}")
        try:
            service_invoke.ensure_ftp_tmp_dir(settings, ftp_tmp_dir)
        except Exception as exc:  # noqa: BLE001 - 建目录失败不阻塞启动,按图分发时报错并记 skipped
            logger.warning("测试任务 %s 创建临时 FTP 目录 %s 失败:%s", task_id, ftp_tmp_dir, exc)
        update(status="running", progress=0.0)
        latencies = _call_images(factory, storage, settings, task_id, record_id, image_ids, cancel_event, ftp_tmp_dir)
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
        # 临时分发目录无论成败都删掉(测试完成后不留垃圾)
        if ftp_tmp_dir:
            service_invoke.delete_ftp_tmp_dir(settings, ftp_tmp_dir)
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


def _render_request_payload(request_config: dict, context: dict[str, str]) -> dict[str, Any]:
    """渲染一次调用的请求快照(每图结果展示用):url/method/headers/body。

    渲染失败不影响执行——快照留空,真实调用照常报错并落到 error。
    """

    try:
        url, headers, body, _skipped = render_request(request_config, context)
        return {"url": url, "method": str(request_config.get("method") or "POST"), "headers": headers, "body": body}
    except Exception:  # noqa: BLE001 - 展示性字段,不因快照失败中断任务
        return {}


def _call_images(factory: sessionmaker[Session], storage: Storage, settings: Settings, task_id: str, record_id: str, image_ids: list[str], cancel_event: threading.Event, ftp_tmp_dir: str) -> list[float]:
    """running:逐张分发到本次执行的临时 FTP 目录 + 调用(同步解析或附录N 回调等待);返回成功调用的延迟列表。"""

    latencies: list[float] = []
    total = len(image_ids)
    for index, image_id in enumerate(image_ids):
        if cancel_event.is_set():
            raise _Cancelled()
        with factory() as session:
            task = get_task(session, task_id)
            dataset = session.get(TestDataset, task.test_dataset_id)
            image = session.get(TestImage, image_id)
            snapshot = task.snapshot or {}
            deploy_config = snapshot.get("deploy_config") or {}
            response_mode = str(deploy_config.get("response_mode") or "sync")
            if dataset.task_type in POINT_TASK_TYPES:
                # 点位类(状态/读数):按标注框裁剪点位图逐点调用,不整图上传
                latencies.extend(_run_point_image(factory, session, storage, settings, task, dataset, image, record_id, ftp_tmp_dir))
                task.progress = round((index + 1) * 100.0 / total, 1)
                session.commit()
                continue
            # 分发到本次执行的临时目录(每次执行都上传;任务结束整目录删除)
            for attempt in range(3):
                try:
                    service_invoke.ensure_image_on_ftp(settings, storage, image, ftp_dir=ftp_tmp_dir)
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
            # 判别基准图(附录N imageNormalUrlPath):引用同数据集图片,分发后取其 FTP 路径
            normal_url = ""
            if image.normal_image_id:
                normal = session.get(TestImage, image.normal_image_id)
                if normal is not None and normal.test_dataset_id == dataset.id:
                    try:
                        service_invoke.ensure_image_on_ftp(settings, storage, normal, ftp_dir=ftp_tmp_dir)
                        session.commit()
                        normal_url = normal.ftp_path or ""
                    except Exception as exc:  # noqa: BLE001 - 基准图失败不阻塞主图
                        logger.warning("基准图 %s 分发失败:%s", image.normal_image_id, exc)
            context = service_invoke.build_call_context(
                host=str(snapshot.get("host") or "127.0.0.1"),
                test_dataset=dataset,
                image=image,
                deploy_config=deploy_config,
                settings=settings,
                normal_url=normal_url,
                port=snapshot.get("port"),
            )
            callback_event = None
            request_id = context.get("request_id") or ""
            request_payload = _render_request_payload(snapshot.get("request_config") or {}, context)
            result_kwargs: dict = {}
            if response_mode == "callback":
                from app.algorithm_test import callback_registry

                callback_event = callback_registry.register(request_id)
                # 先落 pending 记录:回调路由按 request_id 找到并更新
                session.add(AlgorithmTestImageResult(
                    id=new_id("air"),
                    record_id=record_id,
                    test_image_id=image_id,
                    request_id=request_id,
                    status="ok",
                    predictions=[],
                    request_payload=request_payload,
                ))
                session.commit()
            try:
                started = time.perf_counter()
                http_status, latency_ms, _payload = service_invoke.call_service(snapshot.get("request_config") or {}, context)
                if response_mode == "callback":
                    # 附录N:picAnalyse 只回 ACK;等 picAnalyseRetNotify 回调
                    timeout_seconds = float(deploy_config.get("callback_timeout_s") or 120)
                    if not callback_event.wait(timeout=timeout_seconds):
                        raise ValidationError("appendix_n_callback_timeout", f"等待分析结果回调超时({timeout_seconds:.0f}s)。")
                    with factory() as check:
                        refreshed = check.scalar(
                            select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.request_id == request_id)
                        )
                        if refreshed is None or refreshed.status != "ok":
                            error_text = (refreshed.error if refreshed else None) or "回调已到但结果缺失。"
                            raise ValidationError("appendix_n_callback_failed", error_text)
                    latencies.append((time.perf_counter() - started) * 1000)
                else:
                    if http_status >= 400:
                        detections, result_status, error_text = [], "call_failed", f"HTTP {http_status}"
                    else:
                        detections = service_invoke.parse_detections(snapshot.get("parse_config") or {}, _payload)
                        result_status, error_text = "ok", None
                        latencies.append(latency_ms)
                    result_kwargs = {
                        "status": result_status,
                        "http_status": http_status,
                        "error": error_text,
                        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
                        "predictions": detections,
                        "request_payload": request_payload,
                        "response_payload": _payload if isinstance(_payload, (dict, list)) else None,
                    }
            except ValidationError as exc:
                result_kwargs = {"status": "call_failed", "error": exc.message, "request_payload": request_payload}
            finally:
                if callback_event is not None:
                    from app.algorithm_test import callback_registry

                    callback_registry.discard(request_id)
            if result_kwargs:
                if response_mode == "callback":
                    # pending 记录已在回调或超时中更新;仅失败路径补写
                    if result_kwargs.get("status") == "call_failed":
                        with factory() as fix:
                            pending_row = fix.scalar(
                                select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.request_id == request_id)
                            )
                            if pending_row is not None:
                                pending_row.status = "call_failed"
                                pending_row.error = str(result_kwargs.get("error") or "")
                                fix.commit()
                else:
                    session.add(AlgorithmTestImageResult(
                        id=new_id("air"),
                        record_id=record_id,
                        test_image_id=image_id,
                        **result_kwargs,
                    ))
                    session.commit()
        with factory() as session:
            task = session.get(AlgorithmTestTask, task_id)
            task.progress = round((index + 1) * 100.0 / total, 1)
            session.commit()
    return latencies


def _run_point_image(
    factory: sessionmaker[Session],
    session: Session,
    storage: Storage,
    settings: Settings,
    task: AlgorithmTestTask,
    dataset: TestDataset,
    image: TestImage,
    record_id: str,
    ftp_tmp_dir: str,
) -> list[float]:
    """点位类(status/reading)单图执行:按标注框裁剪点位图,逐点位调用算法。

    附录N 按点位调用(objectId=点位标识、typeList 单一状态类型);每点位一行
    结果,回调模式的 pending 行 predictions[0] 带点位占位(annotation_id/bbox/
    point_index),回调路由把解析出的结论合并进来。返回成功点位的延迟列表。
    """

    from app.algorithm_test import callback_registry

    snapshot = task.snapshot or {}
    deploy_config = snapshot.get("deploy_config") or {}
    response_mode = str(deploy_config.get("response_mode") or "sync")
    annotations = list(
        session.scalars(
            select(TestAnnotation).where(TestAnnotation.test_image_id == image.id).order_by(TestAnnotation.sort_order, TestAnnotation.id)
        )
    )
    if not annotations:
        session.add(AlgorithmTestImageResult(
            id=new_id("air"), record_id=record_id, test_image_id=image.id,
            status="skipped", error="no_point_annotations",
        ))
        session.commit()
        return []

    def point_row(**kwargs: Any) -> None:
        session.add(AlgorithmTestImageResult(id=new_id("air"), record_id=record_id, test_image_id=image.id, **kwargs))
        session.commit()

    latencies: list[float] = []
    for point_index, annotation in enumerate(annotations, start=1):
        placeholder: dict[str, Any] = {
            "annotation_id": annotation.id,
            "point_index": point_index,
            "bbox": [float(annotation.x or 0), float(annotation.y or 0), float(annotation.width or 0), float(annotation.height or 0)],
            "label": "",
            "score": 0.0,
        }
        if annotation.x is None or annotation.width is None:
            point_row(status="call_failed", error=f"point_{point_index}_no_bbox", predictions=[dict(placeholder)])
            continue
        try:
            crop = service_invoke.render_point_crop(
                storage, dataset.id, image.storage_name,
                (float(annotation.x), float(annotation.y), float(annotation.width or 0), float(annotation.height or 0)),
            )
        except Exception as exc:  # noqa: BLE001 - 单点位裁剪失败不中断整图
            logger.warning("点位 %s 裁剪失败:%s", annotation.id, exc)
            point_row(status="call_failed", error=f"point_{point_index}_crop_failed", predictions=[dict(placeholder)])
            continue
        uploaded = ""
        for attempt in range(3):
            try:
                uploaded = service_invoke.ensure_point_image_on_ftp(settings, ftp_tmp_dir, f"pt{point_index}_{annotation.id}.jpg", crop)
                break
            except Exception as exc:  # noqa: BLE001 - FTP 失败重试
                if attempt == 2:
                    logger.warning("点位 %s FTP 分发失败:%s", annotation.id, exc)
        if not uploaded:
            point_row(status="skipped", error="ftp_upload_failed", predictions=[dict(placeholder)])
            continue
        context = service_invoke.build_point_call_context(
            host=str(snapshot.get("host") or "127.0.0.1"),
            test_dataset=dataset,
            point_id=annotation.id,
            image_url=uploaded,
            deploy_config=deploy_config,
            settings=settings,
            port=snapshot.get("port"),
        )
        request_id = context.get("request_id") or ""
        request_payload = _render_request_payload(snapshot.get("request_config") or {}, context)
        callback_event = None
        result_kwargs: dict = {}
        if response_mode == "callback":
            callback_event = callback_registry.register(request_id)
            # 先落 pending 行(带点位占位):回调路由按 request_id 找到并合并结论
            session.add(AlgorithmTestImageResult(
                id=new_id("air"), record_id=record_id, test_image_id=image.id,
                request_id=request_id, status="ok", predictions=[dict(placeholder)],
                request_payload=request_payload,
            ))
            session.commit()
        try:
            started = time.perf_counter()
            http_status, latency_ms, _payload = service_invoke.call_service(snapshot.get("request_config") or {}, context)
            if response_mode == "callback":
                timeout_seconds = float(deploy_config.get("callback_timeout_s") or 120)
                if not callback_event.wait(timeout=timeout_seconds):
                    raise ValidationError("appendix_n_callback_timeout", f"等待分析结果回调超时({timeout_seconds:.0f}s)。")
                with factory() as check:
                    refreshed = check.scalar(
                        select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.request_id == request_id)
                    )
                    if refreshed is None or refreshed.status != "ok":
                        error_text = (refreshed.error if refreshed else None) or "回调已到但结果缺失。"
                        raise ValidationError("appendix_n_callback_failed", error_text)
                latencies.append((time.perf_counter() - started) * 1000)
            else:
                if http_status >= 400:
                    detections, result_status, error_text = [], "call_failed", f"HTTP {http_status}"
                else:
                    detections = service_invoke.parse_detections(snapshot.get("parse_config") or {}, _payload)
                    result_status, error_text = "ok", None
                    latencies.append(latency_ms)
                result_kwargs = {
                    "status": result_status,
                    "http_status": http_status,
                    "error": error_text,
                    "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
                    "predictions": detections,
                    "request_payload": request_payload,
                    "response_payload": _payload if isinstance(_payload, (dict, list)) else None,
                }
        except ValidationError as exc:
            result_kwargs = {"status": "call_failed", "error": exc.message, "request_payload": request_payload}
        finally:
            if callback_event is not None:
                callback_registry.discard(request_id)
        if result_kwargs:
            if response_mode == "callback":
                # pending 记录已在回调或超时中更新;仅失败路径补写(保留点位占位)
                if result_kwargs.get("status") == "call_failed":
                    with factory() as fix:
                        pending_row = fix.scalar(
                            select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.request_id == request_id)
                        )
                        if pending_row is not None:
                            pending_row.status = "call_failed"
                            pending_row.error = str(result_kwargs.get("error") or "")
                            fix.commit()
            else:
                # 同步:点位调用只有一条结论,解析结果合并点位占位
                merged = dict(placeholder)
                if result_kwargs.get("predictions"):
                    detection = result_kwargs["predictions"][0]
                    merged.update({"label": str(detection.get("label") or ""), "score": float(detection.get("score") or 0.0)})
                result_kwargs["predictions"] = [merged]
                point_row(**result_kwargs)
    return latencies


def _record_dataset(factory: sessionmaker[Session], record_id: str) -> TestDataset | None:
    """记录所属的测试数据集(记录不存在返回 None,由调用方决定 404 语义)。"""

    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        return session.get(TestDataset, record.test_dataset_id) if record else None


def _load_point_records(factory: sessionmaker[Session], record_id: str) -> tuple[list[PointInput], dict, dict[str, str], dict[str, str]]:
    """装载点位类记录的比对输入:每点位一行结果,期望值按 annotation_id 关联标注。

    返回 (points, 任务参数, class_labels, label_groups);指标计算与逐点明细
    导出共用。记录不存在时抛 NotFoundError。
    """

    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        if record is None:
            raise NotFoundError("algorithm_test_record_not_found", "Test record was not found.")
        task = session.get(AlgorithmTestTask, record.task_id)
        dataset = session.get(TestDataset, record.test_dataset_id)
        class_labels = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == dataset.id))}
        type_class_map = ((task.snapshot or {}).get("parse_config") or {}).get("type_class_map") or {} if task else {}
        label_groups = build_label_groups(type_class_map, class_labels)
        annotations = {item.id: item for item in session.scalars(select(TestAnnotation).where(TestAnnotation.test_dataset_id == dataset.id))}
        points: list[PointInput] = []
        for result in session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id)):
            predictions = result.predictions or []
            if not predictions:
                continue  # 整图 skipped(无点位标注)不产生点位
            image = session.get(TestImage, result.test_image_id)
            file_name = image.file_name if image else (result.test_image_id or "")
            prediction = predictions[0]
            annotation = annotations.get(str(prediction.get("annotation_id") or ""))
            if annotation is None:
                continue  # 关联不上期望值(旧数据/异常),跳过
            if dataset.task_type == "reading":
                expected = "" if annotation.expected_value is None else str(annotation.expected_value)
            else:
                expected = class_labels.get(annotation.test_class_id, "")
            bbox = prediction.get("bbox")
            points.append(PointInput(
                image_id=result.test_image_id,
                file_name=file_name,
                point_index=int(prediction.get("point_index") or 0),
                bbox=tuple(bbox) if bbox else None,
                expected=expected,
                actual=str(prediction.get("label")) if result.status == "ok" and prediction.get("label") != "" else None,
                status="ok" if result.status == "ok" else "call_failed",
                point_class=class_labels.get(annotation.test_class_id, ""),
                tolerance=annotation.point_tolerance,
            ))
        params = (task.params or {}) if task else {}
        return points, params, class_labels, label_groups


def _load_metric_images(factory: sessionmaker[Session], record_id: str) -> tuple[list[ImageInput], dict]:
    """装载一次记录的比对输入(预测 vs 标注 → 纯数据 ImageInput)与任务参数。

    指标计算与逐图明细导出共用;记录不存在时抛 NotFoundError。
    """

    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        if record is None:
            raise NotFoundError("algorithm_test_record_not_found", "Test record was not found.")
        task = session.get(AlgorithmTestTask, record.task_id)
        dataset = session.get(TestDataset, record.test_dataset_id)
        class_labels = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == dataset.id))}
        # 类别映射的多值右值(1=class_0,class_1)→ 等价组:预测与标注双侧归一后再比对
        type_class_map = ((task.snapshot or {}).get("parse_config") or {}).get("type_class_map") or {} if task else {}
        label_groups = build_label_groups(type_class_map, class_labels)
        annotations_by_image: dict[str, list[TestAnnotation]] = {}
        for annotation in session.scalars(select(TestAnnotation).where(TestAnnotation.test_dataset_id == dataset.id)):
            annotations_by_image.setdefault(annotation.test_image_id, []).append(annotation)
        metric_images: list[ImageInput] = []
        for result in session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id, AlgorithmTestImageResult.status == "ok")):
            image = session.get(TestImage, result.test_image_id)
            metric_images.append(_metric_image(image, result.predictions or [], annotations_by_image.get(result.test_image_id, []), class_labels, label_groups))
        params = (task.params or {}) if task else {}
        return metric_images, params


def _compute_record_metrics(factory: sessionmaker[Session], record_id: str, latencies: list[float]) -> None:
    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        if record is None:
            return
        dataset = session.get(TestDataset, record.test_dataset_id)
    if dataset is not None and dataset.task_type in POINT_TASK_TYPES:
        # 点位类:状态/读数口径(无 IoU 匹配,value 直接比对)
        points, params, class_labels, label_groups = _load_point_records(factory, record_id)
        with factory() as session:
            record = session.get(AlgorithmTestRecord, record_id)
            if record is None:
                return
            record.metrics_auto = compute_point_metrics(
                points,
                task_type=dataset.task_type,
                tolerance=float(params.get("tolerance") or 0.0),
                class_labels=class_labels,
                label_groups=label_groups,
            )
            record.latency_stats = latency_percentiles(latencies, warmup_discard=int(params.get("warmup_discard", 3)))
            session.commit()
        return
    metric_images, params = _load_metric_images(factory, record_id)
    with factory() as session:
        record = session.get(AlgorithmTestRecord, record_id)
        if record is None:
            return
        dataset = session.get(TestDataset, record.test_dataset_id)
        record.metrics_auto = compute_metrics(
            metric_images,
            task_type=dataset.task_type,
            conf=float(params.get("confidence", 0.25)),
            iou=float(params.get("iou", 0.5)),
        )
        record.latency_stats = latency_percentiles(latencies, warmup_discard=int(params.get("warmup_discard", 3)))
        session.commit()


def _metric_image(image: TestImage, predictions: list[dict], annotations: list[TestAnnotation], class_labels: dict[str, str], label_groups: dict[str, str] | None = None) -> ImageInput:
    detections = [
        DetectionInput(
            label=resolve_prediction_label(str(item.get("label") or ""), class_labels, label_groups),
            score=float(item.get("score") or 0.0),
            bbox=tuple(item["bbox"]) if item.get("bbox") else None,  # type: ignore[arg-type]
            polygon=tuple((point[0], point[1]) for point in item["polygon"]) if item.get("polygon") else None,  # type: ignore[arg-type]
        )
        for item in predictions
    ]
    ground_truth = [
        GroundTruthInput(
            label=canonical_label(class_labels.get(annotation.test_class_id, ""), label_groups),
            bbox=(float(annotation.x), float(annotation.y), float(annotation.width or 0), float(annotation.height or 0)) if annotation.x is not None else None,
            polygon=tuple((point[0], point[1]) for point in annotation.polygon) if annotation.polygon else None,  # type: ignore[arg-type]
            difficult=bool(annotation.difficult),
        )
        for annotation in annotations
    ]
    return ImageInput(image_id=image.id, file_name=image.file_name, detections=detections, ground_truth=ground_truth)
