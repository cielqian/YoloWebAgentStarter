"""端到端算法测试的指标引擎:从 HTTP 服务的解析结果与预期标注计算检测/分类指标。

口径对齐 Ultralytics/COCO:
- 匹配:每图预测按分数降序,与同类未匹配 GT 做贪心最大 IoU 匹配;
- AP:PR 曲线 all-point 插值(precision envelope 的阶梯积分,与 Ultralytics compute_ap 一致);
- mAP50-95:IoU 0.5:0.05:0.95 十档各自匹配求 AP 后平均;
- point 指标(P/R/F1):任务 conf 运行点切片(低于 conf 的预测视为未检出,不算 TP)
  + 任务 IoU 阈值下的 TP/FP/FN 计数;AP/P-R 曲线用全量预测(阈值扫描)。

输入是纯数据(不依赖 ORM),便于单测与 P4 复核口径重算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

IOU_STEPS = [round(0.5 + 0.05 * index, 2) for index in range(10)]


def _split_label_value(value: str) -> list[str]:
    """多值类别(逗号分隔,兼容中文逗号)→ 去空白后的非空段列表。"""

    return [part.strip() for part in str(value).replace("，", ",").split(",") if part.strip()]


def build_label_groups(type_class_map: dict[str, str], class_labels: dict[str, str]) -> dict[str, str]:
    """type_class_map 的多值右值 → 类别等价组(成员名 → 组代表名)。

    右值可逗号分隔多个类别名(如 1=class_0,class_1):算法的一个 type 覆盖数据集的
    多个类别时,这些类别在比对中视为一组(预测与标注都归一到组代表名再匹配,组是
    可评估的最小单位——算法区分不了的类别无法单独评估);条目间有交集时取传递
    闭包(1=a,b + 2=b,c → {a,b,c})。右值里的类别 id 先按 class_labels 归一成名称。
    单值条目不构成组;返回空映射时不影响任何比对。
    """

    parent: dict[str, str] = {}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for raw_value in (type_class_map or {}).values():
        names = [part if part in set(class_labels.values()) else class_labels.get(part, part) for part in _split_label_value(str(raw_value))]
        for name in names:
            parent.setdefault(name, name)
        for other in names[1:]:
            parent[find(names[0])] = find(other)

    groups: dict[str, str] = {}
    roots_seen: set[str] = set()
    for member in parent:
        root = find(member)
        if root in roots_seen:
            continue
        roots_seen.add(root)
        members = sorted(name for name in parent if find(name) == root)
        if len(members) < 2:
            continue  # 单值条目(或闭环后仍单成员)不构成组
        representative = ",".join(members)
        for name in members:
            groups[name] = representative
    return groups


def canonical_label(name: str, label_groups: dict[str, str] | None) -> str:
    """标注类别名 → 等价组代表名(不在任何组则原样);GT 侧与预测侧归一到同一口径。"""

    return (label_groups or {}).get(name, name)


def resolve_prediction_label(label: str, class_labels: dict[str, str], label_groups: dict[str, str] | None = None) -> str:
    """预测 label 兼容类别 id 与名称:与某类别名称一致则原样,命中类别 id 翻译成名称,其余原样。

    比对以类别【名称】为纽带;算法侧(或 type_class_map 右值)输出 id 也能正确匹配。
    label 可以是逗号分隔的多值(type_class_map 右值 1=class_0,class_1):逐段做 id→名称
    归一后映射到等价组代表名,去重后按原顺序拼回。
    """

    resolved_names: list[str] = []
    for part in _split_label_value(label):
        resolved = part if part in set(class_labels.values()) else class_labels.get(part, part)
        resolved = canonical_label(resolved, label_groups)
        if resolved not in resolved_names:
            resolved_names.append(resolved)
    return ",".join(resolved_names)


@dataclass(frozen=True)
class DetectionInput:
    label: str
    score: float
    bbox: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    # 人工复核确认的 TP:豁免 conf 运行点切片(确认优先于运行阈值)
    confirmed: bool = False


@dataclass(frozen=True)
class GroundTruthInput:
    label: str
    bbox: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    difficult: bool = False


@dataclass
class ImageInput:
    detections: list[DetectionInput] = field(default_factory=list)
    ground_truth: list[GroundTruthInput] = field(default_factory=list)
    image_id: str = ""
    file_name: str = ""


def bbox_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[0] + left[2], right[0] + right[2]), min(left[1] + left[3], right[1] + right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left[2] * left[3] + right[2] * right[3] - intersection
    return intersection / union if union > 0 else 0.0


def polygon_iou(left: tuple[tuple[float, float], ...], right: tuple[tuple[float, float], ...]) -> float:
    """多边形 IoU:网格光栅化(512²),与 error_samples 的口径一致。"""
    import numpy as np
    import cv2

    size = 512

    def raster(polygon: tuple[tuple[float, float], ...]):
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        span_x = (x_max - x_min) or 1.0
        span_y = (y_max - y_min) or 1.0
        mask = np.zeros((size, size), dtype=np.uint8)
        points = np.array(
            [
                [min(max(round((point[0] - x_min) / span_x * (size - 1)), 0), size - 1),
                 min(max(round((point[1] - y_min) / span_y * (size - 1)), 0), size - 1)]
                for point in polygon
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [points], 1)
        return mask

    masks = [raster(polygon) for polygon in (left, right)]
    intersection = int(np.logical_and(*masks).sum())
    union = int(np.logical_or(*masks).sum())
    return intersection / union if union else 0.0


def _shape_iou(left: DetectionInput | GroundTruthInput, right: DetectionInput | GroundTruthInput) -> float:
    if left.polygon and right.polygon:
        return polygon_iou(left.polygon, right.polygon)
    if left.bbox and right.bbox:
        return bbox_iou(left.bbox, right.bbox)
    return 0.0


def match_image(image: ImageInput, iou_threshold: float) -> list[tuple[int, int, float]]:
    """单图贪心匹配:预测按分数降序,与同类未匹配 GT 取最大 IoU。

    返回 [(pred_index, gt_index, iou)],未匹配的预测不在列表里;匹配与类别绑定
    (IoU 达标但类别不同会在错误样本里记为 wrong_class,不占用 GT)。
    """

    order = sorted(range(len(image.detections)), key=lambda index: -image.detections[index].score)
    available = set(range(len(image.ground_truth)))
    pairs: list[tuple[int, int, float]] = []
    for pred_index in order:
        detection = image.detections[pred_index]
        best_index, best_iou = None, 0.0
        for gt_index in available:
            truth = image.ground_truth[gt_index]
            if truth.label != detection.label:
                continue
            iou = _shape_iou(detection, truth)
            if iou > best_iou:
                best_index, best_iou = gt_index, iou
        if best_index is not None and best_iou >= iou_threshold:
            available.discard(best_index)
            pairs.append((pred_index, best_index, best_iou))
    return pairs


def slice_by_conf(images: list[ImageInput], conf: float) -> list[ImageInput]:
    """任务 conf 运行点切片:低于 conf 的预测不参与判定型指标(视为未检出)。

    判定型指标(TP/FP/FN、top-1、逐图明细)在切片上匹配——conf 是部署时的
    运行阈值,低分命中在现场同样不会告警,不应计为 TP;AP/P-R 曲线仍用全部
    预测(阈值扫描要扫完整分数段)。被低分预测覆盖的 GT 由错误样本记
    low_confidence,与漏检区分。
    """

    return [
        ImageInput(
            image_id=image.image_id,
            file_name=image.file_name,
            detections=[item for item in image.detections if item.score >= conf or item.confirmed],
            ground_truth=image.ground_truth,
        )
        for image in images
    ]


def average_precision(flags: list[tuple[float, bool]], n_gt: int) -> float:
    """All-point 插值 AP。flags: (score, is_tp) 任意顺序;与 Ultralytics compute_ap 同口径。"""

    if n_gt <= 0:
        return float("nan")
    ordered = sorted(flags, key=lambda item: -item[0])
    tp_cum = 0
    fp_cum = 0
    points: list[tuple[float, float]] = []  # (recall, precision)
    for _score, is_tp in ordered:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        points.append((tp_cum / n_gt, tp_cum / (tp_cum + fp_cum)))
    # precision envelope: 从后向前取运行最大,使 P(r) 单调不增
    for index in range(len(points) - 2, -1, -1):
        points[index] = (points[index][0], max(points[index][1], points[index + 1][1]))
    ap = 0.0
    previous_recall = 0.0
    for recall, precision in points:
        ap += (recall - previous_recall) * precision
        previous_recall = recall
    return ap


def pr_points(flags: list[tuple[float, bool]], n_gt: int) -> list[dict[str, Any]]:
    """P-R 曲线数据点(任务 IoU 阈值):按分数降序累积 (conf, precision, recall, tp, fp)。"""

    ordered = sorted(flags, key=lambda item: -item[0])
    tp = 0
    fp = 0
    points: list[dict[str, Any]] = []
    for score, is_tp in ordered:
        if is_tp:
            tp += 1
        else:
            fp += 1
        points.append({
            "conf": round(score, 4),
            "precision": round(tp / (tp + fp), 4),
            "recall": round(tp / n_gt, 4) if n_gt else 0.0,
            "tp": tp,
            "fp": fp,
        })
    return points


def _classes_of(images: list[ImageInput]) -> list[str]:
    seen: dict[str, int] = {}
    for image in images:
        for truth in image.ground_truth:
            if not truth.difficult:
                seen[truth.label] = seen.get(truth.label, 0) + 1
    return sorted(seen)


def _error_samples(images: list[ImageInput], sliced: list[ImageInput], matched: dict[str, set[tuple[int, int]]], conf: float, iou_threshold: float) -> dict[str, list[dict]]:
    """错误样本四分类:漏检/误检/错类/低置信度。按图片汇总,数量截断 200。

    images=全部预测(低置信度归因:GT 被同类低分预测覆盖),sliced=conf 切片后的
    预测(误检判定);matched 的 pred 下标对齐 sliced。
    """

    missed: list[dict] = []
    false_positives: list[dict] = []
    wrong_class: list[dict] = []
    low_confidence: list[dict] = []
    for image_index, image in enumerate(images):
        kept = sliced[image_index]
        matched_pairs = matched.get(image.image_id or str(image_index), set())
        matched_preds = {pair[0] for pair in matched_pairs}
        matched_gts = {pair[1] for pair in matched_pairs}
        file_name = image.file_name or image.image_id or str(image_index)
        for gt_index, truth in enumerate(image.ground_truth):
            if truth.difficult:
                continue
            if gt_index in matched_gts:
                continue
            # 是否被同类低置信度预测命中(低于 conf 切片)
            shadowed = any(
                detection.label == truth.label and detection.score < conf and _shape_iou(detection, truth) >= iou_threshold
                for detection in image.detections
            )
            if shadowed:
                low_confidence.append({"image": file_name, "gt_class": truth.label})
            else:
                # 是否被异类预测框住(错类)
                cross = any(
                    detection.label != truth.label and detection.score >= conf and _shape_iou(detection, truth) >= iou_threshold
                    for detection in image.detections
                )
                if cross:
                    wrong_class.append({"image": file_name, "gt_class": truth.label})
                else:
                    missed.append({"image": file_name, "gt_class": truth.label})
        for pred_index, detection in enumerate(kept.detections):
            if pred_index in matched_preds:
                continue
            false_positives.append({"image": file_name, "pred_class": detection.label, "score": round(detection.score, 4)})
    return {
        "missed": missed[:200],
        "false_positive": false_positives[:200],
        "wrong_class": wrong_class[:200],
        "low_confidence": low_confidence[:200],
    }


def _match_class_agnostic(image: ImageInput, iou_threshold: float) -> list[tuple[int, int, float]]:
    """类别无关的贪心匹配(混淆矩阵用):预测按分数降序,与任意类别未匹配 GT 取最大 IoU。

    与 match_image 的区别:类别不同但位置命中(IoU 达标)也配对——混淆矩阵要
    把这类错配放进 [真实类别 × 预测类别] 的非对角格子。
    """

    order = sorted(range(len(image.detections)), key=lambda index: -image.detections[index].score)
    available = set(range(len(image.ground_truth)))
    pairs: list[tuple[int, int, float]] = []
    for pred_index in order:
        best_index, best_iou = None, 0.0
        for gt_index in available:
            iou = _shape_iou(image.detections[pred_index], image.ground_truth[gt_index])
            if iou > best_iou:
                best_index, best_iou = gt_index, iou
        if best_index is not None and best_iou >= iou_threshold:
            available.discard(best_index)
            pairs.append((pred_index, best_index, best_iou))
    return pairs


BACKGROUND = "(背景)"  # 混淆矩阵的背景类:行 = 误检,列 = 漏检


def _confusion_matrix(images: list[ImageInput], *, conf: float, iou: float) -> dict[str, Any]:
    """检测混淆矩阵(类别无关 IoU 匹配):对角 = 正确,非对角 = 错类,背景列 = 漏检,背景行 = 误检。

    行 = 真实类别(+背景),列 = 预测类别(+背景);difficult 未配对不计数。
    """

    classes = sorted({truth.label for image in images for truth in image.ground_truth if not truth.difficult} | {detection.label for image in images for detection in image.detections})
    size = len(classes)
    index_of = {name: idx for idx, name in enumerate(classes)}
    matrix = [[0] * (size + 1) for _ in range(size + 1)]
    for image in images:
        pairs = _match_class_agnostic(image, iou)
        matched_preds = {pair[0] for pair in pairs}
        matched_gts = {pair[1] for pair in pairs}
        for pred_index, gt_index, _ in pairs:
            truth_label = image.ground_truth[gt_index].label
            pred_label = image.detections[pred_index].label
            if truth_label in index_of and pred_label in index_of:
                matrix[index_of[truth_label]][index_of[pred_label]] += 1
        for gt_index, truth in enumerate(image.ground_truth):
            if truth.difficult or gt_index in matched_gts:
                continue
            if truth.label in index_of:
                matrix[index_of[truth.label]][size] += 1  # 漏检 → 背景列
        for pred_index, detection in enumerate(image.detections):
            if detection.score < conf or pred_index in matched_preds:
                continue
            if detection.label in index_of:
                matrix[size][index_of[detection.label]] += 1  # 误检 → 背景行
    return {"classes": [*classes, BACKGROUND], "matrix": matrix}


def _gt_area(truth: GroundTruthInput) -> float:
    """标注面积:多边形用鞋带公式,bbox 用宽高乘积;无形状记 0。"""

    if truth.polygon:
        points = truth.polygon
        return abs(sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points)))) / 2.0
    if truth.bbox:
        return max(0.0, truth.bbox[2]) * max(0.0, truth.bbox[3])
    return 0.0


# 面积分段(COCO 口径):按 GT 面积分小/中/大目标,阈值 32² 与 96² 像素
AREA_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 1024.0),
    ("medium", 1024.0, 9216.0),
    ("large", 9216.0, float("inf")),
)


def _by_area(images: list[ImageInput], *, conf: float, iou: float) -> list[dict[str, Any]]:
    """按 GT 面积分段的 point 指标:每档只保留该档 GT 重新匹配(COCO 面积分段口径)。

    注意:同一预测在多档里都可能未配对,各档 FP 独立统计,各档相加不等于整体。
    """

    rows: list[dict[str, Any]] = []
    for bucket, low, high in AREA_BUCKETS:
        tp = fp = fn = support = 0
        for image in images:
            bucket_gt_indices = [index for index, truth in enumerate(image.ground_truth) if not truth.difficult and low <= _gt_area(truth) < high]
            support += len(bucket_gt_indices)
            sub = ImageInput(
                image_id=image.image_id,
                detections=image.detections,
                ground_truth=[image.ground_truth[index] for index in bucket_gt_indices],
            )
            pairs = match_image(sub, iou)
            matched_preds = {pair[0] for pair in pairs}
            tp += len(pairs)
            fp += sum(1 for index, detection in enumerate(image.detections) if detection.score >= conf and index not in matched_preds)
            fn += len(bucket_gt_indices) - len(pairs)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append({
            "bucket": bucket,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        })
    return rows


def compute_detection_metrics(images: list[ImageInput], *, conf: float, iou: float, iou_basis: str = "bbox") -> dict[str, Any]:
    """检测/分割/OBB 主入口:point 指标 + mAP50/50-95 + 分类别 + 错误样本。"""

    classes = _classes_of(images)
    per_class_ap: dict[str, dict[float, float]] = {name: {} for name in classes}

    def class_flags(cls: str, threshold: float) -> tuple[list[tuple[float, bool]], int]:
        flags: list[tuple[float, bool]] = []
        n_gt = 0
        for image in images:
            truth_indices = [index for index, truth in enumerate(image.ground_truth) if truth.label == cls and not truth.difficult]
            n_gt += len(truth_indices)
            sub = ImageInput(
                image_id=image.image_id,
                file_name=image.file_name,
                detections=[item for item in image.detections if item.label == cls],
                ground_truth=[image.ground_truth[index] for index in truth_indices],
            )
            matched_preds = {pair[0] for pair in match_image(sub, threshold)}
            for pred_index, detection in enumerate(sub.detections):
                flags.append((detection.score, pred_index in matched_preds))
        return flags, n_gt

    for cls in classes:
        for threshold in IOU_STEPS:
            flags, n_gt = class_flags(cls, threshold)
            per_class_ap[cls][threshold] = average_precision(flags, n_gt)

    # 任务 conf 判定运行点:低于 conf 的预测切片掉,匹配与错误样本都在切片上进行
    # (低分命中在现场不会告警,不算 TP;AP/P-R 曲线仍用上面的全量预测)
    sliced = slice_by_conf(images, conf)

    # 任务 IoU 阈值下的逐图匹配(point 指标与错误样本共用)
    matched_by_image: dict[str, set[tuple[int, int]]] = {}
    total_tp = total_fp = total_fn = 0
    difficult_tp = difficult_fn = 0
    clean_images = 0
    for image_index, image in enumerate(sliced):
        key = image.image_id or str(image_index)
        pairs = match_image(image, iou)
        matched_preds = {pair[0] for pair in pairs}
        matched_gts = {pair[1] for pair in pairs}
        matched_by_image[key] = {(pair[0], pair[1]) for pair in pairs}
        total_tp += len(matched_preds)
        total_fp += sum(1 for index, detection in enumerate(image.detections) if index not in matched_preds)
        for gt_index, truth in enumerate(image.ground_truth):
            if truth.difficult:
                if gt_index in matched_gts:
                    difficult_tp += 1
                else:
                    difficult_fn += 1
            elif gt_index not in matched_gts:
                total_fn += 1
        has_fp = any(index not in matched_preds for index, detection in enumerate(image.detections))
        has_miss = any(gt_index not in matched_gts and not truth.difficult for gt_index, truth in enumerate(image.ground_truth))
        if not has_fp and not has_miss:
            clean_images += 1

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    per_class_rows: list[dict] = []
    for cls in classes:
        row_tp = row_fp = row_fn = 0
        for image in sliced:
            truths = [truth for truth in image.ground_truth if truth.label == cls and not truth.difficult]
            detections = [item for item in image.detections if item.label == cls]
            sub = ImageInput(image_id=image.image_id, detections=detections, ground_truth=truths)
            pairs = {pair[0] for pair in match_image(sub, iou)}
            row_tp += len(pairs)
            row_fp += sum(1 for index in range(len(detections)) if index not in pairs)
            row_fn += len(truths) - len(pairs)
        row_precision = row_tp / (row_tp + row_fp) if row_tp + row_fp else 0.0
        row_recall = row_tp / (row_tp + row_fn) if row_tp + row_fn else 0.0
        ap_values = [per_class_ap[cls][threshold] for threshold in IOU_STEPS]
        per_class_rows.append({
            "class": cls,
            "support": sum(1 for image in sliced for truth in image.ground_truth if truth.label == cls and not truth.difficult),
            "map50": None if math.isnan(per_class_ap[cls][0.5]) else round(per_class_ap[cls][0.5], 4),
            "map50_95": None if any(math.isnan(value) for value in ap_values) else round(sum(ap_values) / len(ap_values), 4),
            "precision": round(row_precision, 4),
            "recall": round(row_recall, 4),
            "f1": round(2 * row_precision * row_recall / (row_precision + row_recall), 4) if row_precision + row_recall else 0.0,
        })

    def mean_ap(threshold: float) -> float | None:
        values = [per_class_ap[cls][threshold] for cls in classes]
        valid = [value for value in values if not math.isnan(value)]
        return round(sum(valid) / len(valid), 4) if valid else None

    all_ap5095 = [per_class_ap[cls][threshold] for cls in classes for threshold in IOU_STEPS]
    valid_5095 = [value for value in all_ap5095 if not math.isnan(value)]

    return {
        "iou_basis": iou_basis,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "image_accuracy": round(clean_images / len(images), 4) if images else 0.0,
            "difficult": {"tp": difficult_tp, "fn": difficult_fn},
        },
        "map50": mean_ap(0.5),
        "map50_95": round(sum(valid_5095) / len(valid_5095), 4) if valid_5095 else None,
        "per_class": per_class_rows,
        "confusion": _confusion_matrix(sliced, conf=conf, iou=iou),
        "by_area": _by_area(sliced, conf=conf, iou=iou),
        "pr_curve": {
            cls: {"n_gt": flags_n_gt, "points": pr_points(flags, flags_n_gt)}
            for cls, (flags, flags_n_gt) in ((cls, class_flags(cls, iou)) for cls in classes)
        },
        "error_samples": _error_samples(images, sliced, matched_by_image, conf, iou),
    }


def compute_classify_metrics(images: list[ImageInput], *, conf: float) -> dict[str, Any]:
    """分类指标:top-1 准确率、macro P/R/F1、混淆矩阵。

    预测取每图 conf 切片后最高分的一条;全部低于 conf 视为未识别(判错)。
    """

    def top1(image: ImageInput) -> str:
        kept = [item for item in image.detections if item.score >= conf]
        return max(kept, key=lambda item: item.score).label if kept else ""

    classes = _classes_of(images)
    confusion: dict[tuple[str, str], int] = {}
    correct = 0
    total = 0
    for image in images:
        truths = [truth for truth in image.ground_truth if not truth.difficult]
        if not truths:
            continue
        truth = truths[0].label
        prediction = top1(image)
        if not prediction:
            prediction = "(未识别)"
            if prediction not in classes:
                classes = [*classes, prediction]
        total += 1
        confusion[(truth, prediction)] = confusion.get((truth, prediction), 0) + 1
        if prediction == truth:
            correct += 1
    per_class_rows = []
    precisions: list[float] = []
    recalls: list[float] = []
    for cls in classes:
        tp = confusion.get((cls, cls), 0)
        predicted = sum(count for (truth, _pred), count in confusion.items() if truth == cls)
        actual = sum(count for (_truth, pred), count in confusion.items() if pred == cls)
        precision = tp / actual if actual else 0.0
        recall = tp / predicted if predicted else 0.0
        precisions.append(precision)
        recalls.append(recall)
        per_class_rows.append({
            "class": cls,
            "support": predicted,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        })
    macro_p = sum(precisions) / len(precisions) if precisions else 0.0
    macro_r = sum(recalls) / len(recalls) if recalls else 0.0
    misclassified: list[dict] = []
    for image in images:
        truths = [truth for truth in image.ground_truth if not truth.difficult]
        if not truths:
            continue
        prediction = top1(image)
        if prediction != truths[0].label:
            misclassified.append({"image": image.file_name or image.image_id, "gt_class": truths[0].label, "pred_class": prediction})
    return {
        "classify": {
            "top1_accuracy": round(correct / total, 4) if total else 0.0,
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(2 * macro_p * macro_r / (macro_p + macro_r), 4) if macro_p + macro_r else 0.0,
            "confusion": [[classes.index(truth), classes.index(pred), count] for (truth, pred), count in sorted(confusion.items())],
            "classes": classes,
        },
        "per_class": per_class_rows,
        "error_samples": {
            "missed": [],
            "false_positive": misclassified[:200],
            "wrong_class": [],
            "low_confidence": [],
        },
        "iou_basis": None,
    }


def compute_metrics(images: list[ImageInput], *, task_type: str, conf: float, iou: float, iou_basis: str = "bbox") -> dict[str, Any]:
    if task_type == "classify":
        return compute_classify_metrics(images, conf=conf)
    return compute_detection_metrics(images, conf=conf, iou=iou, iou_basis=iou_basis)


# 点位类任务类型(附录N 4.1 设备状态识别):status=状态识别(指示灯/压板/刀闸),
# reading=读数识别(表计/红外温度);按标注框裁剪点位图逐点调用,value 直接比对
POINT_TASK_TYPES = ("status", "reading")


def _parse_reading(text: str | None) -> float | None:
    """读数解析:取逗号分隔的第一个数值段(附录N meter 多值以逗号分隔),失败返回 None。"""

    if text is None:
        return None
    for part in str(text).replace("，", ",").split(","):
        try:
            return float(part.strip())
        except ValueError:
            continue
    return None


@dataclass(frozen=True)
class PointInput:
    """一个点位的比对输入(状态或读数);调用失败的点位 actual=None 计为不正确。"""

    image_id: str
    file_name: str
    point_index: int
    bbox: tuple[float, float, float, float] | None = None
    expected: str = ""          # 状态:期望状态名;读数:期望读数字符串
    actual: str | None = None   # 算法返回(经映射的状态名或读数原文);None=调用失败
    status: str = "ok"          # ok / call_failed / skipped
    point_class: str = ""       # reading:表计/点位名(分组统计用)
    tolerance: float | None = None  # 点位级容差(覆盖任务级)


def compute_point_metrics(
    points: list[PointInput],
    *,
    task_type: str,
    tolerance: float = 0.0,
    class_labels: dict[str, str] | None = None,
    label_groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """点位类指标入口。

    - status:点位准确率 + 分状态统计 + 期望×实际混淆矩阵 + 错点明细;
      期望与实际双侧经 resolve_prediction_label 归一(与检测口径同一套映射)。
    - reading:容差内率(|实际-期望| ≤ 容差,点位级覆盖任务级)+ MAE + 最大误差 +
      超差明细;容差按点位取 point_tolerance ?? tolerance。
    """

    valid = [point for point in points if point.status != "skipped"]
    if task_type == "reading":
        total = correct = parsed = 0
        abs_errors: list[float] = []
        over_limit: list[dict] = []
        wrong_value: list[dict] = []
        per_meter: dict[str, dict[str, float]] = {}
        for point in valid:
            expected = _parse_reading(point.expected)
            actual = _parse_reading(point.actual)
            total += 1
            meter = point.point_class or "(未分类)"
            row = per_meter.setdefault(meter, {"total": 0, "correct": 0})
            row["total"] += 1
            if expected is None:
                wrong_value.append({"image": point.file_name, "point": point.point_index, "expected": point.expected, "reason": "期望读数不是数值"})
                continue
            if actual is None:
                over_limit.append({
                    "image": point.file_name, "point": point.point_index, "bbox": list(point.bbox) if point.bbox else None,
                    "expected": expected, "actual": point.actual, "diff": None,
                    "tolerance": point.tolerance if point.tolerance is not None else tolerance, "reason": "未返回数值",
                })
                continue
            parsed += 1
            diff = actual - expected
            point_tolerance = point.tolerance if point.tolerance is not None else tolerance
            ok = abs(diff) <= point_tolerance
            abs_errors.append(abs(diff))
            if ok:
                correct += 1
                row["correct"] += 1
            else:
                over_limit.append({
                    "image": point.file_name, "point": point.point_index, "bbox": list(point.bbox) if point.bbox else None,
                    "expected": expected, "actual": actual, "diff": round(diff, 4),
                    "tolerance": point_tolerance, "reason": "超差",
                })
        return {
            "point": {
                "kind": "reading",
                "total": total,
                "parsed": parsed,
                "correct": correct,
                "accuracy": round(correct / total, 4) if total else 0.0,
                "tolerance": tolerance,
                "mae": round(sum(abs_errors) / len(abs_errors), 4) if abs_errors else None,
                "max_abs_error": round(max(abs_errors), 4) if abs_errors else None,
            },
            "per_class": [
                {"class": name, "total": int(row["total"]), "correct": int(row["correct"]), "accuracy": round(row["correct"] / row["total"], 4) if row["total"] else 0.0}
                for name, row in sorted(per_meter.items())
            ],
            "error_samples": {"over_limit": over_limit[:200], "invalid": wrong_value[:200]},
            "iou_basis": None,
        }

    # status:状态名比对(与检测同一套 id→名称 + 等价组归一)
    labels = class_labels or {}
    groups = label_groups or {}
    confusion: dict[tuple[str, str], int] = {}
    total = correct = 0
    wrong: list[dict] = []
    per_state: dict[str, dict[str, float]] = {}
    for point in valid:
        total += 1
        expected = canonical_label(resolve_prediction_label(point.expected, labels, groups), groups)
        actual_raw = "(未识别)" if point.actual is None or str(point.actual) == "" else str(point.actual)
        actual = canonical_label(resolve_prediction_label(actual_raw, labels, groups), groups)
        row = per_state.setdefault(expected, {"total": 0, "correct": 0})
        row["total"] += 1
        confusion[(expected, actual)] = confusion.get((expected, actual), 0) + 1
        if point.actual is None or str(point.actual) == "":
            wrong.append({"image": point.file_name, "point": point.point_index, "bbox": list(point.bbox) if point.bbox else None, "expected": expected, "actual": actual, "reason": "调用失败"})
            continue
        if expected == actual:
            correct += 1
            row["correct"] += 1
        else:
            wrong.append({"image": point.file_name, "point": point.point_index, "bbox": list(point.bbox) if point.bbox else None, "expected": expected, "actual": actual, "reason": "状态不符"})
    classes = sorted({key for pair in confusion for key in pair})
    return {
        "point": {
            "kind": "status",
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
        },
        "per_class": [
            {"class": name, "total": int(row["total"]), "correct": int(row["correct"]), "accuracy": round(row["correct"] / row["total"], 4) if row["total"] else 0.0}
            for name, row in sorted(per_state.items())
        ],
        "confusion": {"classes": classes, "matrix": [[classes.index(truth), classes.index(actual), count] for (truth, actual), count in sorted(confusion.items())]},
        "error_samples": {"wrong": wrong[:200]},
        "iou_basis": None,
    }


def latency_percentiles(latencies: list[float], warmup_discard: int = 3) -> dict[str, float | None]:
    """延迟分位:剔除前 N 张预热后给 mean/p50/p95/max。"""

    samples = sorted(latencies[warmup_discard:]) if len(latencies) > warmup_discard else sorted(latencies)
    if not samples:
        return {"mean": None, "p50": None, "p95": None, "max": None, "warmup_discarded": min(warmup_discard, len(latencies)), "samples": 0}

    def percentile(values: list[float], fraction: float) -> float:
        index = min(int(round(fraction * (len(values) - 1))), len(values) - 1)
        return values[index]

    return {
        "mean": round(sum(samples) / len(samples), 2),
        "p50": round(percentile(samples, 0.50), 2),
        "p95": round(percentile(samples, 0.95), 2),
        "max": round(samples[-1], 2),
        "warmup_discarded": min(warmup_discard, len(latencies)),
        "samples": len(samples),
    }
