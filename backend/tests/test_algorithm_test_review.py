"""人工复核与回归对比:标记提交、复核口径重算、错误样本交差集。"""

from __future__ import annotations

import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.algorithm_test import service_invoke, task_runner
from app.core.models import AlgorithmService, ModelVersion, TestAnnotation, TestClassLabel, TestDataset, TestImage
from app.ftp import service as ftp_service_module


def png_bytes(color: str = "#4477aa", size: tuple[int, int] = (100, 100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _seed(client: TestClient) -> None:
    session_factory = client.app.state.database.session_factory
    storage = client.app.state.storage
    task_runner.configure(session_factory, storage, client.app.state.settings)
    with session_factory() as session:
        model_file = storage.data_dir / "model.onnx"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_bytes(b"onnx")
        session.add(ModelVersion(
            id="mdl1", name="crack-model", version="v3", source="exported", artifact_type="onnx",
            format="onnx", task_type="detect", engine_type="onnxruntime", model_path=str(model_file),
            status="active", metrics_json={}, notes="",
        ))
        session.add(TestDataset(id="tds1", name="塔筒裂缝-测试集", task_type="detect"))
        session.flush()
        session.add(TestClassLabel(id="tcls-crack", test_dataset_id="tds1", class_index=0, name="crack", color="#22c55e"))
        session.add(TestClassLabel(id="tcls-rust", test_dataset_id="tds1", class_index=1, name="rust", color="#f97316"))
        # 两张图:timg0 两个 GT;timg1 一个 GT
        for index in range(2):
            storage_name, width, height = storage.write_test_image("tds1", f"timg{index}", f"IMG_{index}.png", png_bytes(), max_bytes=10 * 1024 * 1024)
            session.add(TestImage(id=f"timg{index}", test_dataset_id="tds1", file_name=f"IMG_{index}.png", storage_name=storage_name, width=width, height=height, status="marked"))
        session.add(TestAnnotation(id="ta0", test_image_id="timg0", test_dataset_id="tds1", test_class_id="tcls-crack", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.add(TestAnnotation(id="ta1", test_image_id="timg0", test_dataset_id="tds1", test_class_id="tcls-rust", type="bbox", x=60, y=60, width=20, height=20, source="manual", sort_order=1))
        session.add(TestAnnotation(id="ta2", test_image_id="timg1", test_dataset_id="tds1", test_class_id="tcls-crack", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.add(AlgorithmService(
            id="asvc1", name="crack-detect-v3", model_id="mdl1", node_id="node-1", host="127.0.0.1", port=20011, status="running",
            request_config={"method": "POST", "url_template": "http://127.0.0.1:1/x", "headers": {}, "body_template": None},
            parse_config={"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"},
            deploy_config={"base_image": "i", "start_cmd": "x", "container_name": "c", "container_port": 8000, "host_port": 20011, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "sync", "task_type_map": {}},
        ))
        session.commit()


def _patch_invocation(monkeypatch, variant: int) -> None:
    """variant 0:每图返回 2 预测(crack 命中 + rust 偏移低分);variant 1:crack 偏移(回归)。"""

    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)

    def fake_ensure(settings, storage, image, *, ftp_dir):
        image.ftp_path = f"{ftp_dir}/{image.storage_name}"
        return image.ftp_path

    monkeypatch.setattr(service_invoke, "ensure_image_on_ftp", fake_ensure)
    state = {"count": 0}

    def fake_call(request_config, context, *, timeout=30.0):
        state["count"] += 1
        crack_box = [10, 10, 50, 50] if variant == 0 else [20, 20, 60, 60]  # 变体1 IoU≈0.39 < 0.5 → 漏检
        return 200, 18.0, {"detections": [
            {"label": "crack", "score": 0.92, "bbox": crack_box},
            {"label": "rust", "score": 0.30, "bbox": [62, 62, 80, 80]},  # timg0 命中 rust GT;timg1 是 FP
        ]}

    monkeypatch.setattr(service_invoke, "call_service", fake_call)


def _run_task(client: TestClient, name: str) -> dict:
    response = client.post("/api/algorithm-test/tasks", json={"name": name, "service_id": "asvc1", "test_dataset_id": "tds1"})
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        payload = client.get(f"/api/algorithm-test/tasks/{task_id}").json()
        if payload["status"] in ("completed", "failed"):
            assert payload["status"] == "completed", payload.get("error_message")
            break
        time.sleep(0.3)
    records = client.get("/api/algorithm-test/records").json()
    # 列表按 created_at 倒序,新任务的记录在最前
    return records[0]


def test_review_flow_recomputes_reviewed_metrics(client: TestClient, monkeypatch) -> None:
    _seed(client)
    _patch_invocation(monkeypatch, variant=0)
    summary = _run_task(client, "复核基线")
    record_id = summary["id"]

    images = client.get(f"/api/algorithm-test/records/{record_id}/images").json()
    ok_images = [item for item in images["items"] if item["status"] == "ok"]
    assert len(ok_images) == 2
    first = ok_images[0]
    assert first["test_image_id"] == "timg0"

    # 单图复核详情:预期标注 2 条,预测 2 条
    detail = client.get(f"/api/algorithm-test/records/{record_id}/images/{first['id']}/detail").json()
    assert len(detail["ground_truth"]) == 2
    assert detail["ground_truth"][0]["label"] == "crack"
    assert len(detail["predictions"]) == 2

    # 提交复核:timg1 的 rust FP 确认为误检(confirm_fp) → 剔除后 FP 减少
    timg1 = ok_images[1]
    submit = client.post(f"/api/algorithm-test/records/{record_id}/reviews", json={"marks": [
        {"image_result_id": timg1["id"], "target": "prediction", "target_index": 1, "mark": "confirm_fp"},
    ]})
    assert submit.status_code == 200 and submit.json()["accepted"] == 1

    before = client.get(f"/api/algorithm-test/records/{record_id}").json()
    assert before["metrics_reviewed"] is None
    finish = client.post(f"/api/algorithm-test/records/{record_id}/finish-review")
    assert finish.status_code == 200
    after = client.get(f"/api/algorithm-test/records/{record_id}").json()
    reviewed = after["metrics_reviewed"]
    auto = after["metrics_auto"]
    # confirm_fp 剔除了 timg1 的 rust 误检 → 复核口径 FP 少 1,精确率提升
    assert reviewed["overall"]["fp"] == auto["overall"]["fp"] - 1
    assert reviewed["overall"]["precision"] > auto["overall"]["precision"]

    # 标记幂等:重复提交同目标覆盖
    submit_again = client.post(f"/api/algorithm-test/records/{record_id}/reviews", json={"marks": [
        {"image_result_id": timg1["id"], "target": "prediction", "target_index": 1, "mark": "ignore"},
    ]})
    assert submit_again.json()["accepted"] == 1
    marks = client.get(f"/api/algorithm-test/records/{record_id}/images").json()
    timg1_marks = next(item for item in marks["items"] if item["test_image_id"] == "timg1")["review_marks"]
    assert len(timg1_marks) == 1 and timg1_marks[0]["mark"] == "ignore"


def test_review_confirm_tp_below_conf_counts(client: TestClient, monkeypatch) -> None:
    """低于任务 conf 的命中:自动口径判错(FN + low_confidence),人工确认 TP 后复核口径计 TP。"""

    _seed(client)
    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)

    def fake_ensure(settings, storage, image, *, ftp_dir):
        image.ftp_path = f"{ftp_dir}/{image.storage_name}"
        return image.ftp_path

    monkeypatch.setattr(service_invoke, "ensure_image_on_ftp", fake_ensure)

    def fake_call(request_config, context, *, timeout=30.0):
        return 200, 18.0, {"detections": [{"label": "crack", "score": 0.93, "bbox": [10, 10, 50, 50]}]}

    monkeypatch.setattr(service_invoke, "call_service", fake_call)

    summary = _run_task_conf(client, "低分命中复核", confidence=0.99)
    record_id = summary["id"]
    record = client.get(f"/api/algorithm-test/records/{record_id}").json()
    # 自动口径:0.93 < 0.99 → 不算 TP;两个 crack GT 归因 low_confidence,
    # timg0 的 rust GT 无任何预测覆盖 → 漏检,共 FN 3
    assert record["metrics_auto"]["overall"]["tp"] == 0
    assert record["metrics_auto"]["overall"]["fn"] == 3
    assert len(record["metrics_auto"]["error_samples"]["low_confidence"]) == 2

    images = client.get(f"/api/algorithm-test/records/{record_id}/images").json()
    timg0 = next(item for item in images["items"] if item["test_image_id"] == "timg0")
    submit = client.post(f"/api/algorithm-test/records/{record_id}/reviews", json={"marks": [
        {"image_result_id": timg0["id"], "target": "prediction", "target_index": 0, "mark": "confirm_tp"},
    ]})
    assert submit.status_code == 200
    finish = client.post(f"/api/algorithm-test/records/{record_id}/finish-review")
    assert finish.status_code == 200
    reviewed = client.get(f"/api/algorithm-test/records/{record_id}").json()["metrics_reviewed"]
    # 确认的 timg0 crack 计 TP;未确认的 timg1 crack 仍低于 conf → 连同 rust 漏检共 FN 2
    assert reviewed["overall"]["tp"] == 1
    assert reviewed["overall"]["fn"] == 2
    assert reviewed["overall"]["recall"] == pytest.approx(1 / 3, abs=1e-4)


def _run_task_conf(client: TestClient, name: str, *, confidence: float) -> dict:
    response = client.post("/api/algorithm-test/tasks", json={
        "name": name, "service_id": "asvc1", "test_dataset_id": "tds1", "confidence": confidence, "iou": 0.5,
    })
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        payload = client.get(f"/api/algorithm-test/tasks/{task_id}").json()
        if payload["status"] in ("completed", "failed"):
            assert payload["status"] == "completed", payload.get("error_message")
            break
        time.sleep(0.3)
    records = client.get("/api/algorithm-test/records").json()
    return records[0]


def test_compare_records_error_diff(client: TestClient, monkeypatch) -> None:
    _seed(client)
    _patch_invocation(monkeypatch, variant=0)  # 基线:crack 命中
    baseline = _run_task(client, "基线")
    # 换 variant 1:crack 偏移 → 两图的 crack GT 都漏检(新增错误)
    _patch_invocation(monkeypatch, variant=1)
    candidate = _run_task(client, "候选")

    response = client.post("/api/algorithm-test/records/compare", json={"record_a": baseline["id"], "record_b": candidate["id"]})
    assert response.status_code == 200, response.text
    body = response.json()
    # 候选 mAP 更低(crack 类从 AP=1 掉到 0)
    assert body["deltas"]["map50"] is not None and body["deltas"]["map50"] < 0
    # IMG_0 基线全对、候选 crack 漏检 → 回归;IMG_1 两版都有 rust FP → 一直错
    assert body["error_diff"]["regressed"] == ["IMG_0.png"]
    assert body["error_diff"]["persistent"] == ["IMG_1.png"]
    assert body["error_diff"]["fixed"] == []


def test_review_validations(client: TestClient, monkeypatch) -> None:
    _seed(client)
    _patch_invocation(monkeypatch, variant=0)
    summary = _run_task(client, "校验")
    record_id = summary["id"]
    images = client.get(f"/api/algorithm-test/records/{record_id}/images").json()
    first = images["items"][0]

    # 非法 mark
    response = client.post(f"/api/algorithm-test/records/{record_id}/reviews", json={"marks": [
        {"image_result_id": first["id"], "target": "prediction", "target_index": 0, "mark": "nope"},
    ]})
    assert response.status_code == 422
    # 越界下标
    response = client.post(f"/api/algorithm-test/records/{record_id}/reviews", json={"marks": [
        {"image_result_id": first["id"], "target": "prediction", "target_index": 99, "mark": "confirm_fp"},
    ]})
    assert response.status_code == 422
    # 对比缺参
    assert client.post("/api/algorithm-test/records/compare", json={"record_a": "x"}).status_code == 422
