"""指标引擎单元测试:AP 数值锚点、多 IoU 档、分类别、classify、延迟分位。"""

from __future__ import annotations

import pytest

from app.algorithm_test.metrics import (
    BACKGROUND,
    DetectionInput,
    GroundTruthInput,
    ImageInput,
    PointInput,
    average_precision,
    bbox_iou,
    compute_classify_metrics,
    compute_detection_metrics,
    compute_point_metrics,
    latency_percentiles,
    match_image,
)


def det(label: str, score: float, bbox: tuple[float, float, float, float] = (0, 0, 1, 1)) -> DetectionInput:
    return DetectionInput(label=label, score=score, bbox=bbox)


def gt(label: str, bbox: tuple[float, float, float, float] | None = None, difficult: bool = False) -> GroundTruthInput:
    return GroundTruthInput(label=label, bbox=bbox, difficult=difficult)


class TestAveragePrecision:
    def test_perfect(self) -> None:
        # 3 个 TP 按 score 排序,recall 到 1,precision 恒 1 → AP=1
        assert average_precision([(0.9, True), (0.8, True), (0.7, True)], 3) == pytest.approx(1.0)

    def test_all_missed(self) -> None:
        # 只有 FP,recall 恒 0 → AP=0
        assert average_precision([(0.9, False), (0.8, False)], 3) == pytest.approx(0.0)

    def test_no_gt_returns_nan(self) -> None:
        assert average_precision([(0.9, True)], 0) != average_precision([(0.9, True)], 0)  # nan != nan

    def test_half_area(self) -> None:
        # 1 TP(score 0.9) + 1 FP(score 0.8) vs 2 GT:
        # r=0.5, p=1 → r=0.5, p=0.5 → AP = 0.5*1 = 0.5
        assert average_precision([(0.9, True), (0.8, False)], 2) == pytest.approx(0.5)

    def test_score_order_matters(self) -> None:
        # FP 分数高于 TP:r=0.5 p=0.5 → r=0.5 p=1(envelope) → AP = 0.5*0.5 = 0.25
        assert average_precision([(0.9, False), (0.8, True)], 2) == pytest.approx(0.25)

    def test_order_independent_input(self) -> None:
        assert average_precision([(0.7, True), (0.9, True), (0.8, False)], 2) == pytest.approx(average_precision([(0.9, True), (0.8, False), (0.7, True)], 2))


class TestBBoxIou:
    def test_identical(self) -> None:
        assert bbox_iou((10, 10, 40, 40), (10, 10, 40, 40)) == pytest.approx(1.0)

    def test_disjoint(self) -> None:
        assert bbox_iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0

    def test_half_overlap(self) -> None:
        # 交集 200,并集 400+400-200=600 → 1/3
        assert bbox_iou((0, 0, 20, 20), (10, 0, 20, 20)) == pytest.approx(200 / 600)


class TestMatchImage:
    def test_greedy_takes_best_iou(self) -> None:
        image = ImageInput(
            detections=[det("a", 0.9, (0, 0, 10, 10)), det("a", 0.8, (8, 0, 10, 10))],
            ground_truth=[gt("a", (0, 0, 10, 10)), gt("a", (80, 80, 10, 10))],
        )
        pairs = match_image(image, 0.5)
        matched = {pair[0] for pair in pairs}
        # 高分的与第一个 GT 完全重合;低分的与第二个 GT 无交集 → 只有一个 TP
        assert matched == {0}

    def test_class_binding(self) -> None:
        image = ImageInput(
            detections=[det("a", 0.9, (0, 0, 10, 10))],
            ground_truth=[gt("b", (0, 0, 10, 10))],
        )
        assert match_image(image, 0.5) == []


class TestDetectionMetrics:
    def test_perfect_detection(self) -> None:
        images = [
            ImageInput(
                image_id=f"i{index}",
                detections=[det("crack", 0.9, (10, 10, 40, 40)), det("rust", 0.7, (60, 60, 30, 30))],
                ground_truth=[gt("crack", (10, 10, 40, 40)), gt("rust", (60, 60, 30, 30))],
            )
            for index in range(3)
        ]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["map50"] == pytest.approx(1.0)
        assert metrics["map50_95"] == pytest.approx(1.0)
        assert metrics["overall"]["precision"] == 1.0
        assert metrics["overall"]["recall"] == 1.0
        assert metrics["overall"]["image_accuracy"] == 1.0

    def test_all_missed(self) -> None:
        images = [ImageInput(image_id="i0", detections=[], ground_truth=[gt("crack", (0, 0, 10, 10))])]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["map50"] == 0.0
        assert metrics["overall"]["recall"] == 0.0
        assert metrics["error_samples"]["missed"][0]["gt_class"] == "crack"

    def test_conf_slice_fp(self) -> None:
        # 一个低于 conf 的 FP 不计入 point 指标
        images = [ImageInput(
            image_id="i0",
            detections=[det("crack", 0.9, (0, 0, 10, 10)), det("crack", 0.1, (50, 50, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10))],
        )]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["overall"]["fp"] == 0
        assert metrics["overall"]["precision"] == 1.0

    def test_conf_slice_tp_below_threshold_judged_wrong(self) -> None:
        # 低于 conf 的命中不算 TP:conf=0.99、预测 0.93 → 判定不准确(FN),
        # 错误样本归因为 low_confidence(模型看到了但置信度不够),不是漏检
        images = [ImageInput(
            image_id="i0",
            detections=[det("crack", 0.93, (0, 0, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10))],
        )]
        metrics = compute_detection_metrics(images, conf=0.99, iou=0.5)
        assert metrics["overall"]["tp"] == 0
        assert metrics["overall"]["fn"] == 1
        assert metrics["overall"]["recall"] == 0.0
        assert metrics["overall"]["image_accuracy"] == 0.0
        assert metrics["error_samples"]["low_confidence"][0]["gt_class"] == "crack"
        assert metrics["error_samples"]["missed"] == []
        # AP/P-R 仍用全量预测(阈值扫描):低分命中在曲线上是 TP
        assert metrics["map50"] == pytest.approx(1.0)

    def test_conf_slice_confirmed_tp_exempts_threshold(self) -> None:
        # 人工复核确认的 TP 豁免 conf 切片:0.93 < 0.99 但确认过 → 计 TP
        images = [ImageInput(
            image_id="i0",
            detections=[DetectionInput(label="crack", score=0.93, bbox=(0, 0, 10, 10), confirmed=True)],
            ground_truth=[gt("crack", (0, 0, 10, 10))],
        )]
        metrics = compute_detection_metrics(images, conf=0.99, iou=0.5)
        assert metrics["overall"]["tp"] == 1
        assert metrics["overall"]["recall"] == 1.0

    def test_wrong_class_sample(self) -> None:
        images = [ImageInput(
            image_id="i0",
            detections=[det("rust", 0.9, (0, 0, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10))],
        )]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["error_samples"]["wrong_class"][0]["gt_class"] == "crack"
        assert metrics["error_samples"]["false_positive"][0]["pred_class"] == "rust"

    def test_difficult_excluded(self) -> None:
        images = [ImageInput(
            image_id="i0",
            detections=[det("crack", 0.9, (0, 0, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10)), gt("crack", (50, 50, 10, 10), difficult=True)],
        )]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["overall"]["recall"] == 1.0
        assert metrics["overall"]["difficult"] == {"tp": 0, "fn": 1}

    def test_iou_tight_prediction_lowers_map5095(self) -> None:
        # 预测与 GT 有 0.6 IoU:mAP50 高,mAP50-95(高 IoU 档不匹配)低
        images = [ImageInput(
            image_id="i0",
            detections=[det("crack", 0.9, (0, 0, 20, 20))],
            ground_truth=[gt("crack", (0, 0, 20, 12.5))],  # 交 20*12.5=250 并 20*20 → 0.625
        )]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["map50"] == pytest.approx(1.0)
        assert metrics["map50_95"] < 0.6  # 只有 ≤0.6 档位是 TP

    def test_per_class_rows(self) -> None:
        images = [
            ImageInput(image_id="i0", detections=[det("a", 0.9, (0, 0, 10, 10))], ground_truth=[gt("a", (0, 0, 10, 10))]),
            ImageInput(image_id="i1", detections=[], ground_truth=[gt("b", (0, 0, 10, 10))]),
        ]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        by_name = {row["class"]: row for row in metrics["per_class"]}
        assert by_name["a"]["map50"] == pytest.approx(1.0)
        assert by_name["b"]["map50"] == 0.0
        assert by_name["b"]["support"] == 1

    def test_group_representative_label(self) -> None:
        """类别等价组:归一后的组代表名(逗号串)按一个类别出数——组是可评估的最小单位。

        上游 _metric_image/compare_with_expected 已把预测与标注双侧归一到代表名
        (见 test_algorithm_test_invoke 的多值映射用例),引擎按普通不透明字符串匹配。
        """

        images = [ImageInput(
            image_id="i0",
            detections=[det("class_0,class_1", 0.9, (0, 0, 10, 10)), det("class_0,class_1", 0.8, (50, 50, 10, 10))],
            ground_truth=[gt("class_0,class_1", (0, 0, 10, 10)), gt("class_0,class_1", (50, 50, 10, 10))],
        )]
        metrics = compute_detection_metrics(images, conf=0.25, iou=0.5)
        assert metrics["overall"]["precision"] == 1.0
        assert metrics["overall"]["recall"] == 1.0
        # 分类别/混淆矩阵按合并后的组出一行(不再拆 class_0、class_1)
        assert [row["class"] for row in metrics["per_class"]] == ["class_0,class_1"]
        assert metrics["per_class"][0]["support"] == 2
        assert metrics["confusion"]["classes"] == ["class_0,class_1", BACKGROUND]
        assert metrics["confusion"]["matrix"][0][0] == 2


class TestClassifyMetrics:
    def test_confusion_and_accuracy(self) -> None:
        images = [
            ImageInput(image_id="i0", detections=[det("正常", 0.9)], ground_truth=[gt("正常")]),
            ImageInput(image_id="i1", detections=[det("锈蚀", 0.8)], ground_truth=[gt("正常")]),
            ImageInput(image_id="i2", detections=[det("锈蚀", 0.7)], ground_truth=[gt("锈蚀")]),
            ImageInput(image_id="i3", detections=[], ground_truth=[gt("锈蚀")]),
        ]
        metrics = compute_classify_metrics(images, conf=0.25)
        assert metrics["classify"]["top1_accuracy"] == pytest.approx(0.5)
        # 错误样本: i1(正常→锈蚀) + i3(无预测)
        misclassified = metrics["error_samples"]["false_positive"]
        assert len(misclassified) == 2

    def test_conf_slice_below_threshold_judged_wrong(self) -> None:
        # 低于 conf 的整图结论不采纳:0.93 < 0.99 → 未识别,判错
        images = [ImageInput(image_id="i0", detections=[det("正常", 0.93)], ground_truth=[gt("正常")])]
        metrics = compute_classify_metrics(images, conf=0.99)
        assert metrics["classify"]["top1_accuracy"] == 0.0
        assert metrics["classify"]["confusion"] == [[0, 1, 1]]  # 正常 → (未识别)
        assert metrics["error_samples"]["false_positive"][0]["pred_class"] == ""

    def test_macro(self) -> None:
        images = [
            ImageInput(image_id="i0", detections=[det("a", 0.9)], ground_truth=[gt("a")]),
            ImageInput(image_id="i1", detections=[det("a", 0.8)], ground_truth=[gt("b")]),
        ]
        metrics = compute_classify_metrics(images, conf=0.25)
        # a: P=0.5 R=1; b: P=0 R=0 → macro P=0.25, R=0.5
        assert metrics["classify"]["macro_precision"] == pytest.approx(0.25)
        assert metrics["classify"]["macro_recall"] == pytest.approx(0.5)


class TestLatency:
    def test_percentiles_with_warmup(self) -> None:
        latencies = [500.0, 400.0, 300.0, 20.0, 22.0, 24.0, 30.0]
        stats = latency_percentiles(latencies, warmup_discard=3)
        assert stats["warmup_discarded"] == 3
        assert stats["samples"] == 4
        assert stats["mean"] == pytest.approx(24.0)
        assert stats["max"] == 30.0

    def test_empty(self) -> None:
        stats = latency_percentiles([], warmup_discard=3)
        assert stats["mean"] is None


class TestDetectionConfusion:
    def test_counts_diagonal_wrong_class_and_background(self) -> None:
        # 1 正确 + 1 错类(位置盖住 GT2 但类别不同) + 1 纯误检;无漏检
        images = [ImageInput(
            detections=[det("crack", 0.9, (0, 0, 10, 10)), det("rust", 0.8, (50, 50, 10, 10)), det("rust", 0.7, (100, 100, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10)), gt("crack", (50, 50, 10, 10))],
        )]
        result = compute_detection_metrics(images, conf=0.5, iou=0.5)
        matrix = result["confusion"]["matrix"]
        # 行=crack(真实): 正确 1;rust 盖住 GT2 位置 → 错类非对角 1;无漏检 → 背景列 0
        assert matrix[0] == [1, 1, 0]
        assert matrix[1] == [0, 0, 0]
        # 背景行: 纯误检 rust 1
        assert matrix[2] == [0, 1, 0]

    def test_missed_gt_goes_to_background_column(self) -> None:
        images = [ImageInput(
            detections=[det("crack", 0.9, (0, 0, 10, 10))],
            ground_truth=[gt("crack", (0, 0, 10, 10)), gt("crack", (50, 50, 10, 10))],
        )]
        result = compute_detection_metrics(images, conf=0.5, iou=0.5)
        # 没有其它预测类别 → 矩阵只有 crack + 背景
        assert result["confusion"]["classes"] == ["crack", "(背景)"]
        assert result["confusion"]["matrix"] == [[1, 1], [0, 0]]  # 对角 1 + 漏检进背景列


class TestDetectionByArea:
    def test_buckets(self) -> None:
        # small(100px²) 命中;medium(2500px²) 漏检;另一预测落在 large 区域 → 每档独立计 FP
        images = [ImageInput(
            detections=[det("crack", 0.9, (0, 0, 10, 10)), det("crack", 0.8, (100, 100, 100, 100))],
            ground_truth=[gt("crack", (0, 0, 10, 10)), gt("crack", (10, 10, 50, 50))],
        )]
        result = compute_detection_metrics(images, conf=0.5, iou=0.5)
        rows = {row["bucket"]: row for row in result["by_area"]}
        assert rows["small"]["support"] == 1 and rows["small"]["tp"] == 1 and rows["small"]["fn"] == 0
        assert rows["medium"]["support"] == 1 and rows["medium"]["tp"] == 0 and rows["medium"]["fn"] == 1
        assert rows["large"]["support"] == 0 and rows["large"]["fp"] == 2 and rows["large"]["fn"] == 0


class TestPrCurve:
    def test_points_sorted_by_conf(self) -> None:
        images = [ImageInput(
            detections=[det("a", 0.9, (0, 0, 10, 10)), det("a", 0.6, (200, 200, 10, 10)), det("a", 0.8, (0, 0, 10, 10))],
            ground_truth=[gt("a", (0, 0, 10, 10))],
        )]
        result = compute_detection_metrics(images, conf=0.25, iou=0.5)
        curve = result["pr_curve"]["a"]
        assert curve["n_gt"] == 1
        points = curve["points"]
        assert [point["conf"] for point in points] == [0.9, 0.8, 0.6]
        assert points[0]["tp"] == 1 and points[0]["precision"] == pytest.approx(1.0)
        assert points[1]["fp"] == 1 and points[1]["precision"] == pytest.approx(0.5)
        assert points[2]["precision"] == pytest.approx(0.3333, abs=1e-4)


class TestPointMetrics:
    def test_status_accuracy_and_confusion(self) -> None:
        points = [
            PointInput("i1", "a.jpg", 1, (0, 0, 10, 10), expected="亮", actual="亮"),
            PointInput("i1", "a.jpg", 2, (20, 20, 10, 10), expected="灭", actual="亮"),
            PointInput("i2", "b.jpg", 1, (0, 0, 10, 10), expected="亮", actual=None, status="call_failed"),
        ]
        metrics = compute_point_metrics(points, task_type="status")
        assert metrics["point"] == {"kind": "status", "total": 3, "correct": 1, "accuracy": round(1 / 3, 4)}
        per = {row["class"]: row for row in metrics["per_class"]}
        assert per["亮"]["total"] == 2 and per["亮"]["correct"] == 1
        assert per["灭"]["total"] == 1 and per["灭"]["correct"] == 0
        # 调用失败计 (未识别) 列:混淆矩阵可见失败分布(类别按字典序)
        assert metrics["confusion"]["classes"] == ["(未识别)", "亮", "灭"]
        triples = {(row[0], row[1]): row[2] for row in metrics["confusion"]["matrix"]}
        assert triples[(1, 1)] == 1 and triples[(2, 1)] == 1 and triples[(1, 0)] == 1
        wrong = metrics["error_samples"]["wrong"]
        assert len(wrong) == 2 and wrong[0]["reason"] == "状态不符" and wrong[1]["reason"] == "调用失败"

    def test_status_label_normalization(self) -> None:
        # 实际返回编码(2),经 class_labels 翻译成状态名;期望是状态名 → 命中
        points = [PointInput("i1", "a.jpg", 1, expected="亮", actual="2")]
        metrics = compute_point_metrics(points, task_type="status", class_labels={"tcls-1": "亮", "2": "亮"})
        assert metrics["point"]["correct"] == 1

    def test_reading_tolerance_and_stats(self) -> None:
        points = [
            PointInput("i1", "a.jpg", 1, (0, 0, 5, 5), expected="10.0", actual="10.3"),
            PointInput("i1", "a.jpg", 2, (10, 10, 5, 5), expected="5.0", actual="6.5", point_class="电压表", tolerance=2.0),
            PointInput("i2", "b.jpg", 1, (0, 0, 5, 5), expected="7.0", actual="9.0"),
            PointInput("i2", "b.jpg", 2, (10, 10, 5, 5), expected="3.0", actual="abc"),
        ]
        metrics = compute_point_metrics(points, task_type="reading", tolerance=0.5)
        point = metrics["point"]
        assert point["total"] == 4 and point["parsed"] == 3 and point["correct"] == 2
        assert point["accuracy"] == 0.5 and point["mae"] == round((0.3 + 1.5 + 2.0) / 3, 4) and point["max_abs_error"] == 2.0
        over = metrics["error_samples"]["over_limit"]
        assert over[0]["diff"] == 2.0 and over[0]["reason"] == "超差"
        assert over[1]["reason"] == "未返回数值" and over[1]["diff"] is None
        per = {row["class"]: row for row in metrics["per_class"]}
        assert per["电压表"]["total"] == 1 and per["电压表"]["correct"] == 1

    def test_reading_multi_value_takes_first(self) -> None:
        # 附录N meter 多值逗号分隔:取第一段数值
        points = [PointInput("i1", "a.jpg", 1, expected="12.0", actual="12.4, 30.1")]
        metrics = compute_point_metrics(points, task_type="reading", tolerance=0.5)
        assert metrics["point"]["correct"] == 1
