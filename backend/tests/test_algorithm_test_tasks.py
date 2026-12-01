"""测试任务执行器:创建 → 调度 → 逐张调用 → 指标聚合 → 记录,含取消与每服务串行。"""

from __future__ import annotations

import io
import time

from fastapi.testclient import TestClient
from PIL import Image

from app.algorithm_test import service_invoke, task_runner
from app.core.models import AlgorithmService, TestAnnotation, TestClassLabel, TestDataset, TestImage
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
        from app.core.models import ModelVersion

        model_file = client.app.state.storage.data_dir / "model.onnx"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_bytes(b"onnx")
        session.add(ModelVersion(
            id="mdl-none", name="crack-model", version="v3", source="exported", artifact_type="onnx",
            format="onnx", task_type="detect", engine_type="onnxruntime", model_path=str(model_file),
            status="active", metrics_json={}, notes="",
        ))
        test_dataset = TestDataset(id="tds1", name="塔筒裂缝-测试集", task_type="detect")
        session.add(test_dataset)
        session.flush()
        session.add_all([
            TestClassLabel(id="tcls-crack", test_dataset_id="tds1", class_index=0, name="crack", color="#22c55e"),
            TestClassLabel(id="tcls-rust", test_dataset_id="tds1", class_index=1, name="rust", color="#f97316"),
        ])
        for index in range(4):
            storage_name, width, height = storage.write_test_image("tds1", f"timg{index}", f"IMG_{index}.png", png_bytes(size=(100, 100)), max_bytes=10 * 1024 * 1024)
            session.add(TestImage(id=f"timg{index}", test_dataset_id="tds1", file_name=f"IMG_{index}.png", storage_name=storage_name, width=width, height=height, status="marked"))
        session.add(TestAnnotation(id="tann0", test_image_id="timg0", test_dataset_id="tds1", test_class_id="tcls-crack", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.add(TestAnnotation(id="tann1", test_image_id="timg1", test_dataset_id="tds1", test_class_id="tcls-rust", type="bbox", x=50, y=50, width=30, height=30, source="manual", sort_order=0))
        service = AlgorithmService(
            id="asvc1", name="crack-detect-v3", model_id="mdl-none", node_id="node-1", host="127.0.0.1", port=20011, status="running",
            request_config={"method": "POST", "url_template": "http://127.0.0.1:1/picAnalyse", "headers": {}, "body_template": {"requestId": "{{request_id}}"}},
            parse_config={"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"},
            deploy_config={"base_image": "img", "start_cmd": "x", "container_name": "c1", "container_port": 8000, "host_port": 20011, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "sync", "task_type_map": {}},
        )
        session.add(service)
        session.commit()


def _patch_invocation(monkeypatch, calls: list[float], *, latency: float = 18.5, fail_first: int = 0) -> None:
    """打桩:FTP 分发直接回填路径;HTTP 调用返回 命中 GT 的预测 + 低分误检。"""

    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)

    def fake_ensure(settings, storage, image, *, ftp_dir):
        image.ftp_path = f"{ftp_dir}/{image.storage_name}"
        return image.ftp_path

    monkeypatch.setattr(service_invoke, "ensure_image_on_ftp", fake_ensure)

    state = {"count": 0}

    def fake_call(request_config, context, *, timeout=30.0):
        state["count"] += 1
        calls.append(state["count"])
        if state["count"] <= fail_first:
            from app.core.errors import ValidationError

            raise ValidationError("algorithm_service_call_failed", f"boom {state['count']}")
        return 200, latency, {
            "detections": [
                {"label": "crack", "score": 0.92, "bbox": [10, 10, 50, 50]},   # 命中 timg0 的 GT(10,10,40,40)
                {"label": "noise", "score": 0.05, "bbox": [80, 80, 10, 10]},   # 低分误检,低于 conf 切片
            ]
        }

    monkeypatch.setattr(service_invoke, "call_service", fake_call)


def _wait_status(client: TestClient, task_id: str, expected: set[str], timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    payload = {}
    while time.monotonic() < deadline:
        payload = client.get(f"/api/algorithm-test/tasks/{task_id}").json()
        if payload.get("status") in expected:
            return payload
        time.sleep(0.3)
    return payload


def test_task_full_flow_produces_record_with_metrics(client: TestClient, monkeypatch) -> None:
    _seed(client)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls)

    response = client.post("/api/algorithm-test/tasks", json={
        "name": "裂缝回归验证",
        "service_id": "asvc1",
        "test_dataset_id": "tds1",
        "confidence": 0.25,
        "iou": 0.5,
        "warmup_discard": 1,
    })
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]

    payload = _wait_status(client, task_id, {"completed", "failed"})
    assert payload["status"] == "completed", payload.get("error_message")
    assert payload["progress"] == 100.0
    assert len(calls) == 4  # 4 张图全部调用

    records = client.get("/api/algorithm-test/records").json()
    assert len(records) == 1
    summary = records[0]
    assert summary["map50"] is not None
    record = client.get(f"/api/algorithm-test/records/{summary['id']}").json()
    metrics = record["metrics_auto"]
    # 4 张图都返回同一组预测:timg0 的 crack 命中 GT(TP);
    # timg1-3 的 crack 预测无对应 GT → FP;noise(0.05) 低于 conf 切片不计入
    assert metrics["overall"]["tp"] == 1
    assert metrics["overall"]["fp"] == 3
    assert metrics["overall"]["recall"] == 0.5
    # crack 类 AP=1(TP 分数最高),rust 类 AP=0(零预测) → mAP50=0.5
    assert summary["map50"] == 0.5
    assert record["latency_stats"]["p95"] == 18.5
    assert record["latency_stats"]["warmup_discarded"] == 1

    # 每图结果分页
    images = client.get(f"/api/algorithm-test/records/{summary['id']}/images").json()
    assert images["total"] == 4
    assert all(item["status"] == "ok" for item in images["items"])

    # 每图详情:请求参数(渲染后的真实调用)与同步响应留存
    detail = client.get(f"/api/algorithm-test/records/{summary['id']}/images/{images['items'][0]['id']}/detail").json()
    assert detail["response_mode"] == "sync"
    assert detail["request_payload"]["method"] == "POST"
    assert detail["request_payload"]["url"] == "http://127.0.0.1:1/picAnalyse"
    assert detail["request_payload"]["body"]["requestId"]
    assert detail["response_payload"]["detections"][0]["label"] == "crack"

    # 数据集解锁
    dataset = client.get("/api/algorithm-test/datasets/tds1").json()
    assert dataset["status"] == "ready"


def test_metrics_dashboard_latest_per_service_dataset(client: TestClient, monkeypatch) -> None:
    """算法指标看板:服务×数据集 分组取最新记录;支持名称与任务类型查询。"""

    _seed(client)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls)

    # 跑两次:第二次(fail_first=0 需重打桩,这里直接再建一个任务)产生新记录
    first = client.post("/api/algorithm-test/tasks", json={"name": "看板第一轮", "service_id": "asvc1", "test_dataset_id": "tds1", "confidence": 0.25, "iou": 0.5})
    _wait_status(client, first.json()["id"], {"completed", "failed"})
    second = client.post("/api/algorithm-test/tasks", json={"name": "看板第二轮", "service_id": "asvc1", "test_dataset_id": "tds1", "confidence": 0.25, "iou": 0.5})
    _wait_status(client, second.json()["id"], {"completed", "failed"})

    rows = client.get("/api/algorithm-test/dashboard").json()
    assert len(rows) == 1  # 同 服务×数据集 一行
    row = rows[0]
    assert row["service_id"] == "asvc1"
    assert row["service_name"] == "crack-detect-v3"
    assert row["test_dataset_id"] == "tds1"
    assert row["test_dataset_name"] == "塔筒裂缝-测试集"
    assert row["task_type"] == "detect"
    assert row["task_status"] == "completed"
    assert row["runs"] == 2
    assert row["map50"] == 0.5
    assert row["precision"] is not None and row["p95_latency_ms"] == 18.5
    assert row["record_id"]

    # 最新一条记录:第二轮的 record_id 应与 records 列表第一条(倒序)一致
    records = client.get("/api/algorithm-test/records").json()
    assert row["record_id"] == records[0]["id"]

    # 名称查询:命中/未命中
    assert len(client.get("/api/algorithm-test/dashboard", params={"q": "crack"}).json()) == 1
    assert len(client.get("/api/algorithm-test/dashboard", params={"q": "塔筒"}).json()) == 1
    assert client.get("/api/algorithm-test/dashboard", params={"q": "不存在的名字"}).json() == []
    # 任务类型过滤
    assert len(client.get("/api/algorithm-test/dashboard", params={"task_type": "detect"}).json()) == 1
    assert client.get("/api/algorithm-test/dashboard", params={"task_type": "classify"}).json() == []


def test_task_with_call_failures_records_and_completes(client: TestClient, monkeypatch) -> None:
    _seed(client)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls, fail_first=2)

    response = client.post("/api/algorithm-test/tasks", json={
        "name": "带失败续跑", "service_id": "asvc1", "test_dataset_id": "tds1", "confidence": 0.25, "iou": 0.5,
    })
    payload = _wait_status(client, response.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed"
    records = client.get("/api/algorithm-test/records").json()
    images = client.get(f"/api/algorithm-test/records/{records[0]['id']}/images").json()
    statuses = sorted(item["status"] for item in images["items"])
    assert statuses == ["call_failed", "call_failed", "ok", "ok"]
    record = client.get(f"/api/algorithm-test/records/{records[0]['id']}").json()
    assert record["latency_stats"]["samples"] == 2

    # 调用失败的行也留存请求参数(排查请求是否组装正确),响应为空
    failed = next(item for item in images["items"] if item["status"] == "call_failed")
    detail = client.get(f"/api/algorithm-test/records/{records[0]['id']}/images/{failed['id']}/detail").json()
    assert detail["request_payload"]["url"] == "http://127.0.0.1:1/picAnalyse"
    assert detail["request_payload"]["body"]["requestId"]
    assert detail["response_payload"] is None


def test_delete_task_removes_records_and_refuses_active(client: TestClient, monkeypatch) -> None:
    """删除终态任务:记录/每图结果级联清理;排队中的任务拒绝删除。"""
    _seed(client)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls)

    task_id = client.post("/api/algorithm-test/tasks", json={
        "name": "待删除", "service_id": "asvc1", "test_dataset_id": "tds1",
    }).json()["id"]
    _wait_status(client, task_id, {"completed", "failed"})
    record_id = client.get("/api/algorithm-test/records").json()[0]["id"]

    deleted = client.delete(f"/api/algorithm-test/tasks/{task_id}")
    assert deleted.status_code == 204, deleted.text
    assert client.get(f"/api/algorithm-test/tasks/{task_id}").status_code == 404
    # 记录与每图结果随之清理
    assert all(item["task_id"] != task_id for item in client.get("/api/algorithm-test/records").json())
    assert client.get(f"/api/algorithm-test/records/{record_id}").status_code == 404
    # 重复删除 → 404
    assert client.delete(f"/api/algorithm-test/tasks/{task_id}").status_code == 404

    # 排队中的任务不允许直接删除
    monkeypatch.setattr("app.algorithm_test.task_runner.ensure_scheduler", lambda: None)
    queued_id = client.post("/api/algorithm-test/tasks", json={
        "name": "排队中", "service_id": "asvc1", "test_dataset_id": "tds1",
    }).json()["id"]
    refused = client.delete(f"/api/algorithm-test/tasks/{queued_id}")
    assert refused.status_code == 422
    assert "先取消" in refused.json()["error"]["message"]
    assert client.get(f"/api/algorithm-test/tasks/{queued_id}").status_code == 200


def test_cancel_queued_task(client: TestClient, monkeypatch) -> None:
    _seed(client)
    # 占住服务:先建一个慢任务(每次调用 sleep 由 fail 不引起,直接靠调度间隙)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls)

    first = client.post("/api/algorithm-test/tasks", json={"name": "任务A", "service_id": "asvc1", "test_dataset_id": "tds1"})
    second = client.post("/api/algorithm-test/tasks", json={"name": "任务B", "service_id": "asvc1", "test_dataset_id": "tds1"})
    assert first.status_code == 201 and second.status_code == 201

    # B 应排队(同服务串行),取消 B 后 A 照常完成
    _wait_status(client, first.json()["id"], {"completed", "failed", "running"})
    canceled = client.post(f"/api/algorithm-test/tasks/{second.json()['id']}/cancel").json()
    assert canceled["status"] == "canceled"
    payload = _wait_status(client, first.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed"


def test_create_task_validations(client: TestClient, monkeypatch) -> None:
    _seed(client)
    calls: list[float] = []
    _patch_invocation(monkeypatch, calls)
    # 数据集不存在
    response = client.post("/api/algorithm-test/tasks", json={"name": "x", "service_id": "asvc1", "test_dataset_id": "missing"})
    assert response.status_code == 404
    # 服务不存在
    response = client.post("/api/algorithm-test/tasks", json={"name": "x", "service_id": "missing", "test_dataset_id": "tds1"})
    assert response.status_code == 404
    # 服务停止 → 拒绝
    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        service = session.get(AlgorithmService, "asvc1")
        service.status = "stopped"
        session.commit()
    response = client.post("/api/algorithm-test/tasks", json={"name": "x", "service_id": "asvc1", "test_dataset_id": "tds1"})
    assert response.status_code == 422
