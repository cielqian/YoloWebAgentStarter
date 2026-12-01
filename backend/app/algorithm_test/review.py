"""TP/FP 人工复核:对预测/漏检逐个确认,完成后按复核口径重算 metrics_reviewed。

复核标记语义(与设计 §6.4 一致):
- confirm_tp:  确认该预测是正确检出(默认口径无操作;对低于任务 conf 的预测
              豁免运行点切片——人工确认优先于运行阈值,低分命中按确认计 TP)
- confirm_fp:  确认该预测是误检 → 重算时从预测中剔除(其匹配的 GT 自然回落为漏检)
- ignore:      该预测/GT 画错或无关 → 重算时双侧剔除(不计预测也不计 GT)
- missed_confirm: 确认该 GT 为漏检(显式确认,无操作)

标记定位:target=prediction 用每图结果 predictions 数组下标;target=match 用该图
test_annotations(按 sort_order)的下标。
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.algorithm_test.metrics import (
    DetectionInput,
    GroundTruthInput,
    ImageInput,
    POINT_TASK_TYPES,
    build_label_groups,
    canonical_label,
    compute_metrics,
    latency_percentiles,
    resolve_prediction_label,
)
from app.core.errors import NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import (
    AlgorithmTestImageResult,
    AlgorithmTestRecord,
    AlgorithmTestReviewMark,
    AlgorithmTestTask,
    TestAnnotation,
    TestClassLabel,
    TestDataset,
    TestImage,
)

MARK_VALUES = ("confirm_tp", "confirm_fp", "ignore", "missed_confirm")
TARGET_VALUES = ("prediction", "match")


def get_record(session: Session, record_id: str) -> AlgorithmTestRecord:
    record = session.get(AlgorithmTestRecord, record_id)
    if record is None:
        raise NotFoundError("algorithm_test_record_not_found", "Test record was not found.")
    return record


def list_review_marks(session: Session, record_id: str) -> list[AlgorithmTestReviewMark]:
    get_record(session, record_id)
    return list(
        session.scalars(
            select(AlgorithmTestReviewMark)
            .where(AlgorithmTestReviewMark.record_id == record_id)
            .order_by(AlgorithmTestReviewMark.image_result_id, AlgorithmTestReviewMark.target, AlgorithmTestReviewMark.target_index)
        )
    )


def submit_review_marks(
    session: Session,
    record_id: str,
    marks: list[dict],
) -> int:
    """批量提交复核标记(同图同目标重复提交以最后一次为准:先删旧再插)。"""

    record = get_record(session, record_id)
    task = session.get(AlgorithmTestTask, record.task_id)
    if task is not None and task.status not in ("completed", "canceled", "failed"):
        raise ValidationError("review_task_not_finished", "任务未到终态,暂不能复核。")
    results = {item.id: item for item in session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id))}
    # 每图的 GT 数(校验 match 目标下标)
    gt_counts: dict[str, int] = {
        image_id: count
        for image_id, count in session.execute(
            select(TestAnnotation.test_image_id, func.count())
            .where(TestAnnotation.test_dataset_id == record.test_dataset_id)
            .group_by(TestAnnotation.test_image_id)
        )
    }
    normalized: list[AlgorithmTestReviewMark] = []
    for item in marks:
        result = results.get(str(item.get("image_result_id") or ""))
        if result is None:
            raise ValidationError("review_image_result_not_found", "复核目标图片结果不存在。")
        target = str(item.get("target") or "")
        if target not in TARGET_VALUES:
            raise ValidationError("review_target_invalid", "target 必须是 prediction 或 match。")
        mark = str(item.get("mark") or "")
        if mark not in MARK_VALUES:
            raise ValidationError("review_mark_invalid", f"mark 必须是 {'/'.join(MARK_VALUES)}。")
        target_index = int(item.get("target_index"))
        if target == "prediction" and not 0 <= target_index < len(result.predictions or []):
            raise ValidationError("review_index_out_of_range", "prediction 下标越界。")
        if target == "match" and not 0 <= target_index < gt_counts.get(result.test_image_id, 0):
            raise ValidationError("review_index_out_of_range", "match(GT) 下标越界。")
        normalized.append(
            AlgorithmTestReviewMark(
                id=new_id("arvm"),
                record_id=record_id,
                image_result_id=result.id,
                target=target,
                target_index=target_index,
                mark=mark,
                note=(str(item.get("note")) if item.get("note") else None),
            )
        )
    if normalized:
        # 幂等:同 (image_result_id, target, target_index) 覆盖
        keys = {(item.image_result_id, item.target, item.target_index) for item in normalized}
        for existing in session.scalars(select(AlgorithmTestReviewMark).where(AlgorithmTestReviewMark.record_id == record_id)):
            if (existing.image_result_id, existing.target, existing.target_index) in keys:
                session.delete(existing)
        session.add_all(normalized)
    session.commit()
    return len(normalized)


def finish_review(session: Session, record_id: str) -> AlgorithmTestRecord:
    """完成复核:按复核标记过滤输入后重算指标,回填 metrics_reviewed。"""

    record = get_record(session, record_id)
    dataset = session.get(TestDataset, record.test_dataset_id)
    if dataset is None:
        raise NotFoundError("test_dataset_not_found", "Test dataset was not found.")
    if dataset.task_type in POINT_TASK_TYPES:
        raise ValidationError("point_task_review_unsupported", "点位类任务按点位结论直接比对,不支持 TP/FP 复核。")
    marks = list_review_marks(session, record_id)
    marks_by_result: dict[str, list[AlgorithmTestReviewMark]] = {}
    for mark in marks:
        marks_by_result.setdefault(mark.image_result_id, []).append(mark)

    class_labels = {item.id: item.name for item in session.scalars(select(TestClassLabel).where(TestClassLabel.test_dataset_id == dataset.id))}
    # 与任务口径一致:类别映射多值右值(1=class_0,class_1)→ 等价组,双侧归一后重算
    task = session.get(AlgorithmTestTask, record.task_id)
    type_class_map = ((task.snapshot or {}).get("parse_config") or {}).get("type_class_map") or {} if task else {}
    label_groups = build_label_groups(type_class_map, class_labels)
    annotations_by_image: dict[str, list[TestAnnotation]] = {}
    for annotation in session.scalars(
        select(TestAnnotation).where(TestAnnotation.test_dataset_id == dataset.id).order_by(TestAnnotation.test_image_id, TestAnnotation.sort_order, TestAnnotation.created_at)
    ):
        annotations_by_image.setdefault(annotation.test_image_id, []).append(annotation)

    metric_images: list[ImageInput] = []
    latencies: list[float] = []
    for result in session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id, AlgorithmTestImageResult.status == "ok")):
        image = session.get(TestImage, result.test_image_id)
        if image is None:
            continue
        if result.latency_ms is not None:
            latencies.append(result.latency_ms)
        result_marks = marks_by_result.get(result.id, [])
        ignored_predictions = {mark.target_index for mark in result_marks if mark.target == "prediction" and mark.mark in ("ignore", "confirm_fp")}
        confirmed_predictions = {mark.target_index for mark in result_marks if mark.target == "prediction" and mark.mark == "confirm_tp"}
        ignored_gts = {mark.target_index for mark in result_marks if mark.target == "match" and mark.mark == "ignore"}
        kept_predictions = [(index, item) for index, item in enumerate(result.predictions or []) if index not in ignored_predictions]
        truths = [item for index, item in enumerate(annotations_by_image.get(result.test_image_id, [])) if index not in ignored_gts]
        metric_images.append(
            ImageInput(
                image_id=image.id,
                file_name=image.file_name,
                detections=[
                    DetectionInput(
                        label=resolve_prediction_label(str(item.get("label") or ""), class_labels, label_groups),
                        score=float(item.get("score") or 0.0),
                        bbox=tuple(item["bbox"]) if item.get("bbox") else None,  # type: ignore[arg-type]
                        polygon=tuple((point[0], point[1]) for point in item["polygon"]) if item.get("polygon") else None,  # type: ignore[arg-type]
                        # 人工确认的 TP 豁免 conf 切片:低于运行阈值的命中按确认意见计
                        confirmed=index in confirmed_predictions,
                    )
                    for index, item in kept_predictions
                ],
                ground_truth=[
                    GroundTruthInput(
                        label=canonical_label(class_labels.get(annotation.test_class_id, ""), label_groups),
                        bbox=(float(annotation.x), float(annotation.y), float(annotation.width or 0), float(annotation.height or 0)) if annotation.x is not None else None,
                        polygon=tuple((point[0], point[1]) for point in annotation.polygon) if annotation.polygon else None,  # type: ignore[arg-type]
                        difficult=bool(annotation.difficult),
                    )
                    for annotation in truths
                ],
            )
        )

    params = record.params or {}
    record.metrics_reviewed = compute_metrics(
        metric_images,
        task_type=dataset.task_type,
        conf=float(params.get("confidence", 0.25)),
        iou=float(params.get("iou", 0.5)),
    )
    # 复核口径下每图 reviewed 置位
    reviewed_results = list(session.scalars(select(AlgorithmTestImageResult).where(AlgorithmTestImageResult.record_id == record_id)))
    marked_results = set(marks_by_result)
    for result in reviewed_results:
        result.reviewed = result.id in marked_results
    session.commit()
    session.refresh(record)
    return record


def compare_records(session: Session, record_a_id: str, record_b_id: str) -> dict:
    """回归对比:指标 delta + 错误样本交差集(新增错误/已修复/仍然错误)。"""

    record_a = get_record(session, record_a_id)
    record_b = get_record(session, record_b_id)
    dataset = session.get(TestDataset, record_a.test_dataset_id)
    task_type = dataset.task_type if dataset is not None else "detect"
    dataset_b = session.get(TestDataset, record_b.test_dataset_id)
    if dataset_b is not None and dataset_b.task_type != task_type:
        raise ValidationError("compare_task_type_mismatch", "两条记录的任务类型不一致,无法对比。")

    def pick(record: AlgorithmTestRecord) -> dict:
        metrics = record.metrics_reviewed or record.metrics_auto or {}
        images: dict[str, set[str]] = {}
        for kind in ("missed", "false_positive", "wrong_class"):
            images[kind] = {str(item.get("image")) for item in (metrics.get("error_samples") or {}).get(kind, [])}
        return {
            "map50": metrics.get("map50"),
            "map50_95": metrics.get("map50_95"),
            "precision": (metrics.get("overall") or {}).get("precision"),
            "recall": (metrics.get("overall") or {}).get("recall"),
            "f1": (metrics.get("overall") or {}).get("f1"),
            "top1_accuracy": (metrics.get("classify") or {}).get("top1_accuracy"),
            "p95_latency_ms": (record.latency_stats or {}).get("p95"),
            "error_images": images,
        }

    left = pick(record_a)
    right = pick(record_b)

    def delta(key: str) -> float | None:
        if left[key] is None or right[key] is None:
            return None
        return round(float(right[key]) - float(left[key]), 4)

    left_error = left["error_images"]["missed"] | left["error_images"]["false_positive"] | left["error_images"]["wrong_class"]
    right_error = right["error_images"]["missed"] | right["error_images"]["false_positive"] | right["error_images"]["wrong_class"]

    file_names = _image_file_names(session, [record_a.test_dataset_id, record_b.test_dataset_id])
    return {
        "record_a": {"id": record_a.id, "model_name": record_a.model_name, "model_version": record_a.model_version, "test_dataset_name": record_a.test_dataset_name, **{k: left[k] for k in ("map50", "map50_95", "precision", "recall", "f1", "top1_accuracy", "p95_latency_ms")}},
        "record_b": {"id": record_b.id, "model_name": record_b.model_name, "model_version": record_b.model_version, "test_dataset_name": record_b.test_dataset_name, **{k: right[k] for k in ("map50", "map50_95", "precision", "recall", "f1", "top1_accuracy", "p95_latency_ms")}},
        "deltas": {key: delta(key) for key in ("map50", "map50_95", "precision", "recall", "f1", "p95_latency_ms")},
        "error_diff": {
            "regressed": sorted(file_names.get(name, name) for name in (right_error - left_error)),
            "fixed": sorted(file_names.get(name, name) for name in (left_error - right_error)),
            "persistent": sorted(file_names.get(name, name) for name in (left_error & right_error)),
        },
        "metrics_source": "reviewed" if record_a.metrics_reviewed or record_b.metrics_reviewed else "auto",
    }


def _image_file_names(session: Session, dataset_ids: list[str]) -> dict[str, str]:
    """错误样本按 file_name 记录;同数据集内 image_id → file_name 用于展示。"""
    from app.core.models import TestImage as TestImageModel

    return {
        image_id: file_name
        for image_id, file_name in session.execute(
            select(TestImageModel.id, TestImageModel.file_name).where(TestImageModel.test_dataset_id.in_(dataset_ids))
        )
    }
