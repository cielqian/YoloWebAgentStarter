"""算法服务的单次调用:FTP 分发占位上下文 → HTTP 调用 → JSONPath 解析 → 与预期比对。

试跑校验(向导 Step1)与 P3 测试任务执行共用这一层;P3 的指标引擎在此之上
做全量聚合。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.algorithm_test.jsonpath import jsonpath_query, render_request
from app.core.config import Settings
from app.core.errors import ConflictError, ValidationError
from app.core.models import TestAnnotation, TestDataset, TestImage
from app.core.storage import Storage
from app.core.time import utc_now
from app.ftp.service import FtpService, join_ftp_path

logger = logging.getLogger("ywa")

# 测试图片 FTP 分发根目录:每次执行(试跑校验/测试任务)在其下建临时目录,
# 图片传给算法容器下载,执行结束整目录删除——避免长期占用 FTP 与目录权限问题
FTP_TEST_ROOT = "/AnalyseData"


def new_ftp_tmp_dir(prefix: str = "tmp") -> str:
    """按次生成临时分发目录:/AnalyseData/ywa_tmp_<prefix>_<8位hex>,天然隔离并发执行。"""

    return f"{FTP_TEST_ROOT}/ywa_tmp_{prefix}_{uuid.uuid4().hex[:8]}"


def ensure_ftp_tmp_dir(settings: Settings, ftp_dir: str) -> None:
    """创建本次执行的临时分发目录;已存在视为成功(uuid 撞名几乎不可能,容忍重试)。"""

    try:
        FtpService(settings).mkdir(ftp_dir)
    except ConflictError:
        pass


def ensure_image_on_ftp(settings: Settings, storage: Storage, image: TestImage, *, ftp_dir: str) -> str:
    """上传测试图片到本次执行的临时分发目录(每次执行都上传,不跨次缓存),返回相对路径。

    目录由调用方按次创建(ensure_ftp_tmp_dir);路径回填 image.ftp_path 仅供展示排查。
    """

    FtpService(settings).upload(ftp_dir, image.storage_name, storage.test_image_path(image.test_dataset_id, image.storage_name).read_bytes())
    path = join_ftp_path(ftp_dir, image.storage_name)
    image.ftp_path = path
    image.ftp_uploaded_at = utc_now()
    return path


def delete_ftp_tmp_dir(settings: Settings, ftp_dir: str) -> None:
    """删除本次执行的临时分发目录(整目录递归);失败只记日志,不影响执行结果。"""

    try:
        FtpService(settings).delete(ftp_dir)
    except Exception as exc:  # noqa: BLE001 - 清理失败不回溯执行结果
        logger.warning("临时 FTP 分发目录 %s 删除失败(留待人工清理):%s", ftp_dir, exc)


def delete_ftp_tmp_dir_delayed(settings: Settings, ftp_dir: str, delay_seconds: float = 120.0) -> None:
    """延迟删除临时目录:附录N 异步服务在应答后才下载图片,立即删除会抢在容器取图之前。"""

    timer = threading.Timer(delay_seconds, delete_ftp_tmp_dir, args=(settings, ftp_dir))
    timer.daemon = True
    timer.start()


def _apply_protocol_placeholders(context: dict[str, str], *, settings: Settings | None, test_dataset: TestDataset, deploy_config: dict) -> None:
    """公共占位符:附录N 回调地址 + 任务类型映射({{type}} → 附录N type 编码)。"""

    # 附录N requestHostIp/requestHostPort:结果回调到平台的地址
    if settings is not None:
        base = str(settings.backend_base_url or "").strip()
        if base:
            from urllib.parse import urlparse

            parsed = urlparse(base if "://" in base else f"http://{base}")
            if parsed.hostname:
                context["callback_host"] = parsed.hostname
            if parsed.port:
                context["callback_port"] = str(parsed.port)
            context["callback_url"] = f"{base.rstrip('/')}/api/algorithm-test/callback/picAnalyseRetNotify"
    task_type_map = (deploy_config or {}).get("task_type_map") or {}
    if test_dataset.task_type in task_type_map:
        context["type"] = str(task_type_map[test_dataset.task_type])


def build_call_context(
    *,
    host: str,
    test_dataset: TestDataset,
    image: TestImage,
    deploy_config: dict,
    settings: Settings | None = None,
    normal_url: str = "",
    port: int | None = None,
) -> dict[str, str]:
    """组装一次调用的占位符上下文(含服务端口、附录N 回调地址与判别基准图)。"""

    context = {
        "host": host,
        "request_id": uuid.uuid4().hex,
        "image_url": image.ftp_path or "",
    }
    if port:
        context["port"] = str(port)
    if normal_url:
        context["image_normal_url"] = normal_url
    if image.point_id:
        context["object_id"] = image.point_id
    _apply_protocol_placeholders(context, settings=settings, test_dataset=test_dataset, deploy_config=deploy_config)
    return context


def build_point_call_context(
    *,
    host: str,
    test_dataset: TestDataset,
    point_id: str,
    image_url: str,
    deploy_config: dict,
    settings: Settings | None = None,
    port: int | None = None,
) -> dict[str, str]:
    """点位类调用的占位符上下文:objectId=点位标识,imageUrl=裁剪后的点位图。

    附录N 按点位调用(objectList 每项一个点位、typeList 单一状态类型);
    点位图由平台按标注框裁剪上传,协议本身不带坐标。
    """

    context = {
        "host": host,
        "request_id": uuid.uuid4().hex,
        "image_url": image_url,
        "object_id": point_id,
    }
    if port:
        context["port"] = str(port)
    _apply_protocol_placeholders(context, settings=settings, test_dataset=test_dataset, deploy_config=deploy_config)
    return context


def render_point_crop(storage: Storage, dataset_id: str, storage_name: str, bbox: tuple[float, float, float, float]) -> bytes:
    """按标注框裁剪点位图(JPEG);框超界按图像边缘收敛。"""

    import io

    from PIL import Image as PilImage

    source = storage.test_image_path(dataset_id, storage_name)
    with PilImage.open(source) as original:
        image = original.convert("RGB")
        width, height = image.size
        left = max(0, min(int(bbox[0]), width - 1))
        top = max(0, min(int(bbox[1]), height - 1))
        right = max(left + 1, min(int(bbox[0] + bbox[2]), width))
        bottom = max(top + 1, min(int(bbox[1] + bbox[3]), height))
        buffer = io.BytesIO()
        image.crop((left, top, right, bottom)).save(buffer, format="JPEG", quality=92)
        return buffer.getvalue()


def ensure_point_image_on_ftp(settings: Settings, ftp_dir: str, name: str, content: bytes) -> str:
    """上传点位裁剪图到本次执行的临时分发目录,返回 FTP 相对路径。"""

    FtpService(settings).upload(ftp_dir, name, content)
    return join_ftp_path(ftp_dir, name)


def check_ack_code(payload: Any) -> int | None:
    """附录N 应答码校验:body 含 code 字段时返回其值(200 为成功),否则 None。

    同步返回结果的服务(body 无 code 字段)不受影响。
    """

    if isinstance(payload, dict) and isinstance(payload.get("code"), (int, str)):
        try:
            return int(payload["code"])
        except (TypeError, ValueError):
            return None
    return None


def call_service(request_config: dict, context: dict[str, str], *, timeout: float = 30.0) -> tuple[int, float, Any]:
    """渲染并发起一次同步调用,返回 (http_status, latency_ms, response_json)。"""

    url, headers, body, _skipped = render_request(request_config, context)
    method = str(request_config.get("method") or "POST").upper()
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            if method == "PUT":
                response = client.put(url, json=body, headers=headers)
            else:
                response = client.post(url, json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise ValidationError("algorithm_service_call_failed", f"调用算法服务失败: {exc.__class__.__name__}") from exc
    latency_ms = (time.perf_counter() - started) * 1000
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValidationError("algorithm_service_bad_response", f"服务返回的不是 JSON(HTTP {response.status_code})。") from exc
    # 附录N:HTTP 200 但 body code 非 200 属于被拒绝的请求
    if response.status_code == 200:
        ack = check_ack_code(payload)
        if ack is not None and ack != 200:
            raise ValidationError("algorithm_service_ack_rejected", f"服务应答 code={ack}(非 200),请求被拒绝。")
    return response.status_code, latency_ms, payload


def _normalize_bbox(values: list[float], bbox_format: str, width: int | None = None, height: int | None = None) -> list[float] | None:
    """把服务返回的 bbox 归一为 [x, y, w, h](绝对像素,左上角原点)。"""

    if len(values) < 4:
        return None
    x, y, b, d = float(values[0]), float(values[1]), float(values[2]), float(values[3])
    if bbox_format == "xyxy":
        return [min(x, b), min(y, d), abs(b - x), abs(d - y)]
    if bbox_format == "xywh_center":
        return [x - b / 2, y - d / 2, b, d]
    return [x, y, b, d]  # xywh_topleft


def parse_detections(parse_config: dict, response: Any) -> list[dict[str, Any]]:
    """按 JSONPath 绑定从响应提取预测列表,归一为 {label, score, bbox, polygon?}。"""

    root_path = str(parse_config.get("root_path") or "$")
    rows = jsonpath_query(response, root_path)
    detections: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        labels = jsonpath_query(row, str(parse_config.get("label_path") or "label"))
        scores = jsonpath_query(row, str(parse_config.get("score_path") or "score"))
        bboxes = jsonpath_query(row, str(parse_config.get("bbox_path") or "bbox"))
        label = str(labels[0]) if labels else ""
        score = float(scores[0]) if scores and isinstance(scores[0], (int, float)) else 0.0
        bbox = None
        if bboxes and isinstance(bboxes[0], list):
            bbox = _normalize_bbox([float(item) for item in bboxes[0][:4]], str(parse_config.get("bbox_format") or "xyxy"))
        polygon = None
        polygon_path = parse_config.get("polygon_path")
        if polygon_path:
            polygons = jsonpath_query(row, str(polygon_path))
            if polygons and isinstance(polygons[0], list):
                polygon = [[float(point[0]), float(point[1])] for point in polygons[0] if len(point) >= 2]
        detections.append({"label": label, "score": score, "bbox": bbox, "polygon": polygon})
    return detections


def _bbox_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[0] + left[2], right[0] + right[2]), min(left[1] + left[3], right[1] + right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left, area_right = left[2] * left[3], right[2] * right[3]
    union = area_left + area_right - intersection
    return intersection / union if union > 0 else 0.0


def _annotation_bbox(annotation: TestAnnotation) -> list[float] | None:
    if annotation.x is None or annotation.y is None:
        return None
    return [float(annotation.x), float(annotation.y), float(annotation.width or 0), float(annotation.height or 0)]


def compare_with_expected(
    detections: list[dict[str, Any]],
    annotations: list[TestAnnotation],
    class_names: dict[str, str],
    *,
    iou_threshold: float = 0.5,
    label_groups: dict[str, str] | None = None,
) -> dict[str, int]:
    """单图比对:预测按分数降序与同类预期做贪心 IoU 匹配。class_names: class_id → name。

    预测 label 兼容类别 id 与名称(命中 id 先归一成名称再比对);label_groups 为
    类别映射多值右值(1=class_0,class_1)构建的等价组,预测与标注双侧归一后比对。
    """

    from app.algorithm_test.metrics import canonical_label, resolve_prediction_label

    detections = [{**item, "label": resolve_prediction_label(str(item.get("label") or ""), class_names, label_groups)} for item in detections]
    ordered = sorted(detections, key=lambda item: item.get("score") or 0.0, reverse=True)
    unmatched_gt = {index for index, _ in enumerate(annotations)}
    matched = 0
    false_alarms = 0
    for detection in ordered:
        bbox = detection.get("bbox")
        if not bbox:
            false_alarms += 1
            continue
        best_index, best_iou = None, 0.0
        for index in unmatched_gt:
            annotation = annotations[index]
            if canonical_label(class_names.get(annotation.test_class_id, ""), label_groups) != detection.get("label"):
                continue
            gt_bbox = _annotation_bbox(annotation)
            if not gt_bbox:
                continue
            iou = _bbox_iou(bbox, gt_bbox)
            if iou > best_iou:
                best_index, best_iou = index, iou
        if best_index is not None and best_iou >= iou_threshold:
            matched += 1
            unmatched_gt.discard(best_index)
        else:
            false_alarms += 1
    missed = len(unmatched_gt)
    total = matched + missed + false_alarms
    return {"matched": matched, "missed": missed, "false_alarms": false_alarms, "image_accuracy": (matched / total) if total else 1.0}


def compare_classify_with_expected(
    detections: list[dict[str, Any]],
    annotations: list[TestAnnotation],
    class_names: dict[str, str],
    *,
    label_groups: dict[str, str] | None = None,
) -> dict[str, int]:
    """分类口径单图比对:最高分预测的类别 vs 标注类别(整图结论,无 IoU)。

    classify 数据集的标注无框,检测口径的 IoU 比对对它没有意义;
    判别类算法(value=0/1 整图结论)经类别映射翻译后在此直接对类别。
    """

    from app.algorithm_test.metrics import canonical_label, resolve_prediction_label

    truths = [item for item in annotations if not getattr(item, "difficult", False)]
    truth = canonical_label(class_names.get(truths[0].test_class_id, ""), label_groups) if truths else ""
    prediction = max(detections, key=lambda item: item.get("score") or 0.0) if detections else None
    pred_label = resolve_prediction_label(str(prediction.get("label") or ""), class_names, label_groups) if prediction else ""
    matched = 1 if truth and pred_label == truth else 0
    missed = 1 if truth and not matched else 0
    false_alarms = 1 if not truth and pred_label else 0
    total = matched + missed + false_alarms
    return {"matched": matched, "missed": missed, "false_alarms": false_alarms, "image_accuracy": (matched / total) if total else 1.0}


# ---------------------------------------------------------------------------
# 附录N 异步回调(picAnalyseRetNotify)解析
# ---------------------------------------------------------------------------

RESULT_CODE_MESSAGES = {2000: None, 2001: "图像数据错误(未能获取图像)", 2002: "算法分析失败"}


def _pos_to_shapes(pos: Any) -> tuple[list[float] | None, list[list[float]] | None]:
    """附录N pos → (bbox, polygon)。矩形框=两 点(左上+右下);多边形=顺时针点列。

    pos 形如 [{"areas":[{"x":10,"y":15},...]}, ...];只取第一个区域作为该条
    结果的定位(附录N 一条 result 的多区域一般是同一目标的多框表示)。
    """

    if not isinstance(pos, list) or not pos:
        return None, None
    first = pos[0]
    areas = first.get("areas") if isinstance(first, dict) else None
    if not isinstance(areas, list) or not areas:
        return None, None
    points: list[list[float]] = []
    for area in areas:
        if not isinstance(area, dict) or "x" not in area or "y" not in area:
            continue
        try:
            points.append([float(area["x"]), float(area["y"])])
        except (TypeError, ValueError):
            continue
    if not points:
        return None, None
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        left, top = min(x1, x2), min(y1, y2)
        return [left, top, abs(x2 - x1), abs(y2 - y1)], None
    return None, points


# 结果行才有的字段:用于判断列表根选中的是不是结果数组(整个回调体不算)
_RESULT_ROW_KEYS = {"type", "value", "conf", "pos", "code", "label", "score", "bbox", "polygon"}


def _callback_rows(body: dict, config: dict) -> list[tuple[dict, str]]:
    """定位回调体的结果行,返回 (result, objectId) 对。

    JSONPath 列表根优先——回调模式下返回的才是真正要解析的数据,用户配置的
    列表根(如 $.resultList[0].results[*])直接作用于回调体;要求选中结果数组
    且行里有结果字段(列表根 "$" 指向整个回调体时不算,走协议兜底)。
    兜底按附录N 协议遍历 resultList|resultsList → results。自定义列表根取不到
    父级 objectId,记空串(仅信息展示用)。
    """

    root_path = str(config.get("root_path") or "").strip()
    if root_path:
        matched = jsonpath_query(body, root_path)
        if isinstance(matched, list) and matched and any(
            isinstance(row, dict) and not row.keys().isdisjoint(_RESULT_ROW_KEYS) for row in matched
        ):
            return [(row, "") for row in matched if isinstance(row, dict)]
    raw_rows = body.get("resultList")
    if not isinstance(raw_rows, list):
        raw_rows = body.get("resultsList")
    if isinstance(raw_rows, list):
        return [
            (result, str(row.get("objectId") or ""))
            for row in raw_rows if isinstance(row, dict)
            for result in row.get("results") or [] if isinstance(result, dict)
        ]
    raise ValidationError("appendix_n_callback_shape", "回调缺少 resultList/resultsList 数组,且列表根 JSONPath 未选中结果数组。")


def _callback_label(result: dict, config: dict, type_class_map: dict) -> tuple[str, bool]:
    """类别:label_path 在回调体结果行上命中优先,经 type_class_map 翻译成类别名。

    返回 (label, mapped):mapped = 标签来自显式映射命中——命中的编码是用户
    声明的有效结论(整图判别),无定位也保留供 classify 口径评估。
    label_path 未配置或未命中时按协议链兜底:type → value → type 原文
    (判别类算法 type 固定、判别编码常在 value,两种配法都支持)。
    """

    label_path = str(config.get("label_path") or "").strip()
    extracted = ""
    if label_path:
        values = jsonpath_query(result, label_path)
        if values and values[0] not in (None, ""):
            extracted = str(values[0])
    if not extracted:
        raw_type = str(result.get("type") or "")
        raw_value = str(result.get("value") or "")
        for key in (raw_type, raw_value):
            if type_class_map.get(key):
                return str(type_class_map[key]), True
        return raw_type, False
    if type_class_map.get(extracted):
        return str(type_class_map[extracted]), True
    return extracted, False


def _callback_score(result: dict, config: dict) -> float:
    """分数:score_path 命中优先(须是数值),未命中兜底取附录N conf。"""

    raw = None
    score_path = str(config.get("score_path") or "").strip()
    if score_path:
        values = jsonpath_query(result, score_path)
        if values and isinstance(values[0], (int, float)):
            raw = values[0]
    if raw is None:
        raw = result.get("conf")
    try:
        return round(float(raw or 0.0), 4)
    except (TypeError, ValueError):
        return 0.0


def _callback_shapes(result: dict, config: dict) -> tuple[list[float] | None, list[list[float]] | None]:
    """定位:bbox_path/polygon_path 命中优先(按 bbox_format 归一),未命中兜底附录N pos。"""

    bbox_path = str(config.get("bbox_path") or "").strip()
    if bbox_path:
        values = jsonpath_query(result, bbox_path)
        if values and isinstance(values[0], list):
            try:
                bbox = _normalize_bbox([float(item) for item in values[0][:4]], str(config.get("bbox_format") or "xyxy"))
            except (TypeError, ValueError):
                bbox = None
            if bbox:
                return bbox, None
    polygon_path = str(config.get("polygon_path") or "").strip()
    if polygon_path:
        values = jsonpath_query(result, polygon_path)
        if values and isinstance(values[0], list):
            polygon = [
                [float(point[0]), float(point[1])]
                for point in values[0]
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if polygon:
                return None, polygon
    return _pos_to_shapes(result.get("pos"))


def parse_appendix_n_callback(payload: Any, parse_config: dict | None = None) -> list[dict[str, Any]]:
    """解析 picAnalyseRetNotify 回调体,产出与同步解析同构的 detections 列表。

    回调模式下 picAnalyse 的直接应答只是接收确认,真正要解析的是回调体:
    JSONPath 绑定(列表根/类别/分数/框)优先作用于回调体,未配置或未命中的
    字段按附录N 协议解析(resultList|resultsList → results → type/value/conf/pos,
    类别经 type_class_map 翻译)。code 非 2000 的条目抛出携带码的
    ValidationError(由回调路由落 call_failed);未映射且无定位无置信度的结果行
    (判别类算法的「无目标」回执)不产出预测,映射命中的整图结论保留。
    parse_config 里注入 point_mode=status|reading 时为点位口径:value 即结论,
    不跳过、不取算法侧定位(位置来自平台标注)。
    """

    config = parse_config or {}
    type_class_map = config.get("type_class_map") or {}
    # 点位类任务注入的模式(status/reading):value 即结论,不跳过、不取算法侧定位
    point_mode = str(config.get("point_mode") or "")
    body = payload if isinstance(payload, dict) else {}
    detections: list[dict[str, Any]] = []
    for result, object_id in _callback_rows(body, config):
        try:
            code = int(result.get("code") or 2000)
        except (TypeError, ValueError):
            code = 2000
        if code != 2000:
            raise ValidationError(
                "appendix_n_result_error",
                f"分析结果 code={code}:{RESULT_CODE_MESSAGES.get(code, '未知结果码')}。",
            )
        if point_mode:
            # 点位调用:平台按标注框裁剪点位图,value 直接就是结论——
            # reading 取原始读数(不做映射),status 经类别映射翻译状态码
            label = _callback_label(result, config, type_class_map)[0] if point_mode == "status" else str(result.get("value") or "")
            detections.append({
                "label": label,
                "score": _callback_score(result, config),
                "bbox": None,
                "polygon": None,
                "value": str(result.get("value") or ""),
                "desc": str(result.get("desc") or ""),
                "object_id": object_id,
                "res_image_url": str(result.get("resImageUrl") or ""),
            })
            continue
        label, mapped = _callback_label(result, config, type_class_map)
        score = _callback_score(result, config)
        bbox, polygon = _callback_shapes(result, config)
        if not mapped and bbox is None and polygon is None and score <= 0.0:
            # 未映射 + 无定位 + 无置信度:判别类算法的「无目标」回执(value=0)不是
            # 一条预测,保留会以 score=0 的 FP 身份压垮 P-R 曲线/mAP 分母。
            # 映射命中的整图结论保留(无定位也算数,配 classify 数据集评估)
            continue
        detections.append({
            "label": label,
            "score": score,
            "bbox": bbox,
            "polygon": polygon,
            "value": str(result.get("value") or ""),
            "desc": str(result.get("desc") or ""),
            "object_id": object_id,
            "res_image_url": str(result.get("resImageUrl") or ""),
        })
    return detections
