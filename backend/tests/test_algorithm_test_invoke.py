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


def test_resolve_prediction_label_multi_value_and_groups() -> None:
    """类别映射多值右值:逐段 id→名称归一后映射到等价组代表名;条目间取传递闭包。"""

    from app.algorithm_test.metrics import build_label_groups, resolve_prediction_label

    class_names = {"1": "class_0", "2": "class_1", "3": "other"}
    groups = build_label_groups({"tx": "class_0,class_1"}, class_names)

    # 多值 label 逐段归一(id→名称)再映射到组代表名
    assert resolve_prediction_label("1,2", class_names, groups) == "class_0,class_1"
    # 单值命中组 → 组代表名;组外原样
    assert resolve_prediction_label("class_0", class_names, groups) == "class_0,class_1"
    assert resolve_prediction_label("other", class_names, groups) == "other"
    # 右值里的 id 也先归一成名称再分组
    assert build_label_groups({"tx": "1,2"}, class_names) == {"class_0": "class_0,class_1", "class_1": "class_0,class_1"}
    # 传递闭包:1=a,b + 2=b,c → {a,b,c};单值条目不构成组
    assert build_label_groups({"x": "a,b", "y": "b,c"}, {}) == {"a": "a,b,c", "b": "a,b,c", "c": "a,b,c"}
    assert build_label_groups({"x": "a"}, {}) == {}


def test_compare_with_expected_multi_class_mapping() -> None:
    """试跑比对:1=class_0,class_1 等价组内,预测与任意成员 GT 都算命中。"""

    from app.algorithm_test.metrics import build_label_groups

    annotations = [
        _Annotation("tcls-a", 10, 10, 50, 50),
        _Annotation("tcls-b", 200, 200, 50, 50),
        _Annotation("tcls-c", 400, 400, 50, 50),
    ]
    detections = [
        {"label": "class_0,class_1", "score": 0.9, "bbox": [12, 12, 48, 48]},   # 组内 → 命中 tcls-a
        {"label": "class_0,class_1", "score": 0.8, "bbox": [202, 202, 48, 48]},  # 组内 → 命中 tcls-b
    ]
    class_names = {"tcls-a": "class_0", "tcls-b": "class_1", "tcls-c": "other"}
    groups = build_label_groups({"tx": "class_0,class_1"}, class_names)
    result = compare_with_expected(detections, annotations, class_names, label_groups=groups)
    assert result["matched"] == 2
    assert result["missed"] == 1
    assert result["false_alarms"] == 0


def test_compare_classify_with_expected_verdict() -> None:
    """分类口径试跑比对:整图结论(编码→类别映射)与标注类别直接比对,无框也命中。"""

    from app.algorithm_test.service_invoke import compare_classify_with_expected

    class_names = {"tcls-0": "class_0", "tcls-1": "class_1"}
    # 未倒地图:标注 class_0,算法 value=0 → 映射 class_0(无框无分) → 对
    result = compare_classify_with_expected(
        [{"label": "class_0", "score": 0.0, "bbox": None}],
        [_Annotation("tcls-0", None, None, None, None)],
        class_names,
    )
    assert result == {"matched": 1, "missed": 0, "false_alarms": 0, "image_accuracy": 1.0}

    # 倒地图:标注 class_1,算法回 value=0 → class_0 → 错(漏)
    result = compare_classify_with_expected(
        [{"label": "class_0", "score": 0.0, "bbox": None}],
        [_Annotation("tcls-1", None, None, None, None)],
        class_names,
    )
    assert result["matched"] == 0 and result["missed"] == 1 and result["image_accuracy"] == 0.0

    # 无标注 + 有预测 → 误检
    result = compare_classify_with_expected([{"label": "class_1", "score": 0.9, "bbox": [1, 2, 3, 4]}], [], class_names)
    assert result["false_alarms"] == 1


def test_metric_image_applies_label_groups() -> None:
    """批量口径:预测多值 label 与 GT 标注双侧归一到组代表名。"""

    from types import SimpleNamespace

    from app.algorithm_test.metrics import build_label_groups
    from app.algorithm_test.task_runner import _metric_image

    image = SimpleNamespace(id="timg-1", file_name="a.jpg")
    annotations = [
        SimpleNamespace(test_class_id="tcls-a", x=10, y=10, width=40, height=40, polygon=None, difficult=False),
        SimpleNamespace(test_class_id="tcls-c", x=100, y=100, width=40, height=40, polygon=None, difficult=False),
    ]
    class_labels = {"tcls-a": "class_0", "tcls-b": "class_1", "tcls-c": "other"}
    groups = build_label_groups({"tx": "class_0,class_1"}, class_labels)
    result = _metric_image(
        image,
        [{"label": "class_0,class_1", "score": 0.9, "bbox": [10, 10, 40, 40]}],
        annotations,
        class_labels,
        groups,
    )
    assert [d.label for d in result.detections] == ["class_0,class_1"]
    assert [g.label for g in result.ground_truth] == ["class_0,class_1", "other"]


def test_build_point_call_context() -> None:
    """点位调用上下文:objectId=点位标识、{{type}} 按任务类型映射、回调占位符齐全。"""

    from types import SimpleNamespace

    from app.algorithm_test.service_invoke import build_point_call_context

    dataset = SimpleNamespace(task_type="status")
    deploy = {"task_type_map": {"status": "light"}}
    context = build_point_call_context(
        host="10.20.1.15", test_dataset=dataset, point_id="tann-1",
        image_url="/AnalyseData/ywa_tmp_x/pt1_tann-1.jpg",
        deploy_config=deploy, settings=None, port=20011,
    )
    assert context["object_id"] == "tann-1"
    assert context["image_url"] == "/AnalyseData/ywa_tmp_x/pt1_tann-1.jpg"
    assert context["type"] == "light"
    assert context["host"] == "10.20.1.15" and context["port"] == "20011"
    assert len(context["request_id"]) == 32


def test_render_point_crop(tmp_path) -> None:
    """点位裁剪:按框裁出区域;框超界按图像边缘收敛。"""

    import io

    from PIL import Image as PilImage

    from app.algorithm_test.service_invoke import render_point_crop
    from app.core.storage import Storage

    storage = Storage(tmp_path, tmp_path)
    target = storage.test_image_path("tds1", "a.jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    PilImage.new("RGB", (100, 60), (200, 30, 30)).save(target, format="JPEG")

    with PilImage.open(io.BytesIO(render_point_crop(storage, "tds1", "a.jpg", (10, 10, 20, 30)))) as region:
        assert region.size == (20, 30)
    with PilImage.open(io.BytesIO(render_point_crop(storage, "tds1", "a.jpg", (90, 50, 50, 50)))) as region:
        assert region.size == (10, 10)
