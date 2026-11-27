"""算法服务调用层:JSONPath 子集、请求渲染、响应解析与预期比对。"""

from __future__ import annotations

import pytest

from app.algorithm_test.jsonpath import jsonpath_query, render_request
from app.algorithm_test.service_invoke import _normalize_bbox, compare_with_expected, parse_detections


class _Annotation:
    """比对函数只读 test_class_id/x/y/width/height,用轻量替身避免 ORM 开销。"""

    def __init__(self, class_id: str, x: float, y: float, width: float, height: float) -> None:
        self.test_class_id = class_id
        self.x, self.y, self.width, self.height = x, y, width, height


def test_jsonpath_query_shapes() -> None:
    data = {"detections": [{"label": "crack", "score": 0.9, "bbox": [1, 2, 3, 4]}, {"label": "rust", "score": 0.7, "bbox": [5, 6, 7, 8]}]}
    assert jsonpath_query(data, "$.detections[*].label") == ["crack", "rust"]
    assert jsonpath_query(data, "$.detections[0].score") == [0.9]
    assert jsonpath_query(data, "$.detections[1].bbox") == [[5, 6, 7, 8]]
    assert jsonpath_query(data, "detections[*].score") == [0.9, 0.7]
    assert jsonpath_query(data, "$") == [data]
    assert jsonpath_query(data, "$.missing") == []


def test_jsonpath_query_rejects_garbage() -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        jsonpath_query({}, "$.a[..]b")
    assert excinfo.value.error_code == "jsonpath_invalid"


def test_render_request_replaces_and_drops_missing() -> None:
    config = {
        "method": "POST",
        "url_template": "http://{{host}}:20011/picAnalyse",
        "headers": {"Content-Type": "application/json"},
        "body_template": {
            "requestId": "{{request_id}}",
            "objectList": [{"objectId": "{{object_id}}", "imageUrlList": ["{{image_url}}"]}],
            "extra": "{{nope}}",
        },
    }
    url, headers, body, skipped = render_request(config, {"host": "10.20.1.15", "request_id": "r1", "image_url": "/ywa/a.jpg"})
    assert url == "http://10.20.1.15:20011/picAnalyse"
    assert body["requestId"] == "r1"
    # object_id 未提供:含未解析占位符的 objectId 字段被剔除
    assert "objectId" not in body["objectList"][0]
    assert body["objectList"][0]["imageUrlList"] == ["/ywa/a.jpg"]
    assert "extra" not in body
    assert set(skipped) == {"nope", "object_id"}

    from app.core.errors import ValidationError

    with pytest.raises(ValidationError):
        render_request(config, {"host": "x"}, strict=True)


def test_normalize_bbox_formats() -> None:
    assert _normalize_bbox([10, 20, 60, 50], "xyxy") == [10, 20, 50, 30]
    assert _normalize_bbox([35, 35, 50, 30], "xywh_center") == [10, 20, 50, 30]
    assert _normalize_bbox([10, 20, 50, 30], "xywh_topleft") == [10, 20, 50, 30]
    assert _normalize_bbox([1, 2], "xyxy") is None


def test_parse_detections() -> None:
    response = {"detections": [
        {"label": "crack", "score": 0.92, "bbox": [96, 110, 220, 150]},
        {"label": "rust", "score": 0.71, "bbox": [10, 20, 40, 30]},
    ]}
    parse_config = {"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"}
    detections = parse_detections(parse_config, response)
    assert detections[0]["label"] == "crack"
    assert detections[0]["bbox"] == [96, 110, 124, 40]
    assert detections[1]["bbox"] == [10, 20, 30, 10]


def test_compare_with_expected_full_matrix() -> None:
    annotations = [
        _Annotation("c1", 10, 10, 50, 50),   # 命中
        _Annotation("c2", 200, 200, 50, 50),  # 漏检
        _Annotation("c1", 400, 400, 50, 50),  # 被错类预测占用 → 漏检
    ]
    detections = [
        {"label": "c1", "score": 0.9, "bbox": [12, 12, 48, 48]},   # TP: IoU≈0.85 与第一条
        {"label": "other", "score": 0.8, "bbox": [402, 402, 46, 46]},  # 类别不符 → FP(第三条 GT 类别是 c1)
        {"label": "c1", "score": 0.7, "bbox": [600, 600, 30, 30]},  # 无 GT → FP
    ]
    result = compare_with_expected(detections, annotations, {"c1": "c1", "c2": "c2"})
    assert result["matched"] == 1
    assert result["missed"] == 2
    assert result["false_alarms"] == 2
    assert result["image_accuracy"] == pytest.approx(1 / 5)


def test_compare_with_expected_empty() -> None:
    result = compare_with_expected([], [], {})
    assert result == {"matched": 0, "missed": 0, "false_alarms": 0, "image_accuracy": 1.0}


def test_compare_with_expected_accepts_class_id_label() -> None:
    """预测 label 是类别 id:比对前归一成名称,与标注正确匹配(兼容 id 与名称两种口径)。"""

    from types import SimpleNamespace

    from app.algorithm_test.metrics import resolve_prediction_label

    annotations = [_Annotation("tcls-1", 10, 10, 50, 50)]
    detections = [
        {"label": "tcls-1", "score": 0.9, "bbox": [12, 12, 48, 48]},   # id 命中 → 归一成「裂缝」→ TP
        {"label": "裂缝", "score": 0.8, "bbox": [600, 600, 30, 30]},   # 名称原样保留 → 无 GT → FP
    ]
    class_names = {"tcls-1": "裂缝"}
    result = compare_with_expected(detections, annotations, class_names)
    assert result["matched"] == 1
    assert result["false_alarms"] == 1

    # 归一函数本身:名称原样 / id 翻译 / 未知原样
    assert resolve_prediction_label("裂缝", class_names) == "裂缝"
    assert resolve_prediction_label("tcls-1", class_names) == "裂缝"
    assert resolve_prediction_label("other", class_names) == "other"


def test_metric_image_resolves_class_id_label() -> None:
    """批量口径同样兼容:predictions 里 label=id → 按类别名进指标引擎。"""

    from types import SimpleNamespace

    from app.algorithm_test.task_runner import _metric_image

    image = SimpleNamespace(id="timg-1", file_name="a.jpg")
    annotation = SimpleNamespace(test_class_id="tcls-1", x=10, y=10, width=40, height=40, polygon=None, difficult=False)
    result = _metric_image(
        image,
        [{"label": "tcls-1", "score": 0.9, "bbox": [10, 10, 40, 40]}, {"label": "裂缝", "score": 0.5, "bbox": [0, 0, 5, 5]}],
        [annotation],
        {"tcls-1": "裂缝"},
    )
    assert [d.label for d in result.detections] == ["裂缝", "裂缝"]
    assert [g.label for g in result.ground_truth] == ["裂缝"]
