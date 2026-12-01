"""附录N 异步协议:回调模式任务、ACK 校验、回调路由、算法更新通道。"""

from __future__ import annotations

import io
import threading
import time

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app.algorithm_test import callback_registry, service_invoke, task_runner
from app.core.models import AlgorithmService, ModelVersion, TestAnnotation, TestClassLabel, TestDataset, TestImage
from app.ftp import service as ftp_service_module


def png_bytes(color: str = "#4477aa", size: tuple[int, int] = (100, 100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


CALLBACK_BODY = {
    "requestId": "",  # 测试时填入真实值
    "resultList": [
        {
            "objectId": "p1",
            "results": [
                {
                    "type": "tx_pb",
                    "value": "1",
                    "code": "2000",
                    "resImageUrl": "",
                    "pos": [{"areas": [{"x": 10, "y": 10}, {"x": 50, "y": 50}]}],
                    "conf": 0.9123,
                    "desc": "缺陷",
                }
            ],
        }
    ],
}


def _seed(client: TestClient) -> None:
    session_factory = client.app.state.database.session_factory
    storage = client.app.state.storage
    task_runner.configure(session_factory, storage, client.app.state.settings)
    with session_factory() as session:
        from app.core.models import ClassLabel, Dataset

        model_file = storage.data_dir / "model.onnx"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_bytes(b"onnx")
        train_dataset = Dataset(id="ds1", name="训练集", task_type="detect")
        session.add(train_dataset)
        session.flush()
        session.add(ClassLabel(id="cls-crack", dataset_id="ds1", class_index=0, name="判别-破损", color="#22c55e"))
        session.add(ModelVersion(
            id="mdl1", name="crack-model", version="v3", source="exported", artifact_type="onnx",
            format="onnx", task_type="detect", engine_type="onnxruntime", model_path=str(model_file),
            status="active", metrics_json={}, notes="", dataset_id="ds1",
        ))
        session.add(TestDataset(id="tds1", name="判别测试集", task_type="detect"))
        session.flush()
        session.add(TestClassLabel(id="tcls-crack", test_dataset_id="tds1", class_index=0, name="判别-破损", color="#22c55e"))
        for index in range(2):
            storage_name, width, height = storage.write_test_image("tds1", f"timg{index}", f"IMG_{index}.png", png_bytes(), max_bytes=10 * 1024 * 1024)
            session.add(TestImage(id=f"timg{index}", test_dataset_id="tds1", file_name=f"IMG_{index}.png", storage_name=storage_name, width=width, height=height, status="marked", point_id=f"p{index}"))
        session.add(TestAnnotation(id="ta0", test_image_id="timg0", test_dataset_id="tds1", test_class_id="tcls-crack", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.add(AlgorithmService(
            id="asvc1", name="gw-analyse-host", model_id="mdl1", node_id="node-1", host="127.0.0.1", port=20011, status="running",
            request_config={
                "method": "POST", "url_template": "http://{{host}}:20011/picAnalyse",
                "headers": {"Content-Type": "application/json;charset=UTF-8"},
                "body_template": {
                    "requestHostIp": "{{callback_host}}",
                    "requestHostPort": "{{callback_port}}",
                    "requestId": "{{request_id}}",
                    "objectList": [{"objectId": "{{object_id}}", "typeList": ["{{type}}"], "imageUrlList": ["{{image_url}}"]}],
                },
            },
            parse_config={"root_path": "$", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy", "type_class_map": {"tx_pb": "判别-破损"}},
            deploy_config={"base_image": "i", "start_cmd": "x", "container_name": "c", "container_port": 8000, "host_port": 20011, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "callback", "callback_timeout_s": 10, "task_type_map": {"detect": "tx_pb"}},
        ))
        session.commit()


def _patch_invocation(monkeypatch, requests_seen: list[dict], client: TestClient) -> None:
    """打桩:FTP 直接回填;picAnalyse 服务应答 {code:200} 并发起异步回调线程。"""

    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)

    def fake_ensure(settings, storage, image, *, ftp_dir):
        image.ftp_path = f"{ftp_dir}/{image.storage_name}"
        return image.ftp_path

    monkeypatch.setattr(service_invoke, "ensure_image_on_ftp", fake_ensure)

    def fake_call(request_config, context, *, timeout=30.0):
        requests_seen.append({"url": request_config["url_template"], "context": dict(context), "body_keys": list((request_config.get("body_template") or {}).keys())})
        request_id = context["request_id"]
        # 模拟分析主机:先 ACK,后台线程延迟回调平台(经 TestClient 而非真实网络)
        def deliver() -> None:
            time.sleep(0.3)
            body = dict(CALLBACK_BODY)
            body["requestId"] = request_id
            client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json=body)
        threading.Thread(target=deliver, daemon=True).start()
        return 200, 12.0, {"code": 200}

    monkeypatch.setattr(service_invoke, "call_service", fake_call)


def _wait_status(client: TestClient, task_id: str, expected: set[str], timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    payload = {}
    while time.monotonic() < deadline:
        payload = client.get(f"/api/algorithm-test/tasks/{task_id}").json()
        if payload.get("status") in expected:
            return payload
        time.sleep(0.3)
    return payload


def test_callback_mode_task_end_to_end(client: TestClient, monkeypatch) -> None:
    _seed(client)
    requests_seen: list[dict] = []
    _patch_invocation(monkeypatch, requests_seen, client)

    response = client.post("/api/algorithm-test/tasks", json={"name": "附录N回调", "service_id": "asvc1", "test_dataset_id": "tds1"})
    assert response.status_code == 201, response.text
    payload = _wait_status(client, response.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed", payload.get("error_message")

    # 请求体占位符:回调地址已注入
    first = requests_seen[0]
    assert first["context"]["callback_host"] in ("127.0.0.1", "testserver", "localhost")
    assert "callback_port" in first["context"]
    assert first["context"]["type"] == "tx_pb"
    assert first["context"]["image_url"].startswith("/AnalyseData/ywa_tmp_")

    records = client.get("/api/algorithm-test/records").json()
    record = client.get(f"/api/algorithm-test/records/{records[0]['id']}").json()
    metrics = record["metrics_auto"]
    # 回调解析:type 映射为类别名,两点 pos → bbox [10,10,40,40] 与 GT 命中
    assert metrics["overall"]["tp"] >= 1
    images = client.get(f"/api/algorithm-test/records/{records[0]['id']}/images").json()
    ok_items = [item for item in images["items"] if item["status"] == "ok"]
    assert ok_items and ok_items[0]["predictions"]
    first_pred = ok_items[0]["predictions"][0]
    assert first_pred["label"] == "判别-破损"
    assert first_pred["bbox"] == [10.0, 10.0, 40.0, 40.0]
    assert callback_registry.pending_count() == 0

    # 每图详情:请求参数(渲染后的真实调用)与回调结果(回调体原文)留存
    detail = client.get(f"/api/algorithm-test/records/{records[0]['id']}/images/{ok_items[0]['id']}/detail").json()
    assert detail["response_mode"] == "callback"
    assert detail["request_payload"]["method"] == "POST"
    assert detail["request_payload"]["url"].endswith("/picAnalyse")
    request_body = detail["request_payload"]["body"]
    assert request_body["objectList"][0]["imageUrlList"][0].startswith("/AnalyseData/ywa_tmp_")
    assert detail["response_payload"]["requestId"] == request_body["requestId"]
    assert detail["response_payload"]["resultList"][0]["objectId"] == "p1"


def test_callback_timeout_marks_failed(client: TestClient, monkeypatch) -> None:
    _seed(client)
    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)

    def fake_ensure(settings, storage, image, *, ftp_dir):
        image.ftp_path = f"{ftp_dir}/{image.storage_name}"
        return image.ftp_path

    monkeypatch.setattr(service_invoke, "ensure_image_on_ftp", fake_ensure)
    # 只 ACK 不回调 → 超时
    monkeypatch.setattr(service_invoke, "call_service", lambda request_config, context, *, timeout=30.0: (200, 5.0, {"code": 200}))

    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        service = session.get(AlgorithmService, "asvc1")
        service.deploy_config = dict(service.deploy_config, callback_timeout_s=1)
        session.commit()

    response = client.post("/api/algorithm-test/tasks", json={"name": "回调超时", "service_id": "asvc1", "test_dataset_id": "tds1"})
    payload = _wait_status(client, response.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed"  # 单图失败不阻断任务
    records = client.get("/api/algorithm-test/records").json()
    images = client.get(f"/api/algorithm-test/records/{records[0]['id']}/images").json()
    assert all(item["status"] == "call_failed" and "回调超时" in (item["error"] or "") for item in images["items"])


def test_ack_code_rejection(client: TestClient, monkeypatch) -> None:
    """picAnalyse 应答 body code=500 → 请求被拒(附录N 表N.4)。"""

    class _Response:
        status_code = 200

        def json(self):
            return {"code": 500}

    class _Client:
        def __init__(self, **kwargs): pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            return _Response()

    monkeypatch.setattr(httpx, "Client", _Client)
    from app.core.errors import ValidationError

    try:
        service_invoke.call_service({"method": "POST", "url_template": "http://x/y", "headers": {}, "body_template": {}}, {"host": "x"})
        raise SystemExit("应被 ACK code 拒绝")
    except ValidationError as exc:
        assert exc.error_code == "algorithm_service_ack_rejected"


def test_callback_route_unknown_request(client: TestClient) -> None:
    response = client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json={"requestId": "nope", "resultList": []})
    assert response.status_code == 200 and response.json()["code"] == 400
    missing = client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json={})
    assert missing.json()["code"] == 400


def test_algorithm_update_round_trip(client: TestClient, monkeypatch) -> None:
    """算法更新(3.3/3.4):组包上 FTP → 发请求 → 回调成功。"""

    _seed(client)
    import zipfile as zf
    from pathlib import Path

    uploads: list[tuple[str, str]] = []
    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: uploads.append((directory, name)))
    source_root = client.app.state.storage.data_dir / "serving"
    (source_root / "common_service_onnx").mkdir(parents=True, exist_ok=True)
    (source_root / "common_service_onnx" / "inferencer_mapping.json").write_text("{}", encoding="utf-8")
    from dataclasses import replace

    client.app.state.settings = replace(client.app.state.settings, algorithm_deploy_source_dir=source_root)

    sent: list[dict] = []

    def fake_post(url, json=None, timeout=None):
        sent.append({"url": url, "body": json})
        # 模拟分析主机:回 ACK 并回调成功结果(经 TestClient)
        def deliver() -> None:
            time.sleep(0.2)
            client.post("/api/algorithm-test/callback/algorithmUpdateResult", json={"requestId": json["requestId"], "result": "1"})
        threading.Thread(target=deliver, daemon=True).start()
        return type("R", (), {"status_code": 200, "json": lambda self: {"code": 200}})()

    monkeypatch.setattr("app.algorithm_test.algorithm_update.httpx.post", fake_post)

    response = client.post("/api/algorithm-test/appendix-n/algorithm-update", json={"model_id": "mdl1", "target_url": "http://10.20.1.15:20013", "ftp_dir": "/ywa-algo-update"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success", body
    # 请求体符合表N.10:回调 IP/端口 + requestId + algorithmPath(FTP)
    assert sent[0]["url"] == "http://10.20.1.15:20013/algorithmUpdate"
    assert set(sent[0]["body"]) == {"requestHostIp", "requestHostPort", "requestId", "algorithmPath"}
    assert uploads and uploads[0][0] == "/ywa-algo-update" and uploads[0][1].endswith(".zip")


def test_normal_image_validation(client: TestClient) -> None:
    """判别基准图:可设置,且必须同数据集。"""

    _seed(client)
    response = client.patch("/api/algorithm-test/datasets/tds1/images/timg0", json={"point_id": "p1", "normal_image_id": "timg1"})
    assert response.status_code == 200
    assert response.json()["normal_image_id"] == "timg1"
    # 跨数据集引用被拒
    response = client.patch("/api/algorithm-test/datasets/tds1/images/timg0", json={"normal_image_id": "missing"})
    assert response.status_code == 404


def test_appendix_n_callback_root_path_aliases(client: TestClient):
    """附录N 回调走国网规约的固定根路径(算法容器/分析主机不认 /api 前缀)。"""

    assert client.post("/picAnalyseRetNotify", json={}).json() == {"code": 400}
    assert client.post("/picAnalyseRetNotify", json={"requestId": "no-such"}).json() == {"code": 400}
    assert client.post("/algorithmUpdateResult", json={}).json() == {"code": 400}
    # 根路径别名与 /api 命名空间路由行为一致
    assert client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json={}).json() == {"code": 400}


def test_record_images_metrics_csv(client: TestClient, monkeypatch) -> None:
    """逐图指标明细 CSV:任务跑完后可导出,行数=图片数,计数与口径正确。"""

    import csv as _csv
    import io as _io

    _seed(client)
    _patch_invocation(monkeypatch, [], client)
    response = client.post("/api/algorithm-test/tasks", json={"name": "CSV导出", "service_id": "asvc1", "test_dataset_id": "tds1"})
    assert response.status_code == 201, response.text
    payload = _wait_status(client, response.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed", payload.get("error_message")

    records = client.get("/api/algorithm-test/records").json()
    record_id = records[0]["id"]
    response = client.get(f"/api/algorithm-test/records/{record_id}/images-metrics.csv")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    rows = list(_csv.reader(_io.StringIO(response.text.lstrip("﻿"))))
    assert rows[0][:4] == ["file_name", "image_id", "gt_count", "pred_count"]
    assert len(rows) == 3  # 表头 + 2 张图(seed 建了 timg0/timg1)
    # timg0:预测(判别-破损)与标注同类别同位置 → tp=1, fp=0, fn=0, 整图准确
    assert rows[1][1] == "timg0" and rows[1][2:] == ["1", "1", "1", "0", "0", "1", "1.0", "1.0"]
    # timg1:无标注,1 条预测 → fp=1
    assert rows[2][1] == "timg1" and rows[2][2:] == ["0", "1", "0", "1", "0", "0", "0.0", ""]
    # 404:不存在的记录
    assert client.get("/api/algorithm-test/records/no-such/images-metrics.csv").status_code == 404


def test_parse_appendix_n_callback_multi_class_map() -> None:
    """类别映射多值右值(1=class_0,class_1):解析阶段存原文,比对前再归一到等价组。"""

    payload = dict(CALLBACK_BODY)
    detections = service_invoke.parse_appendix_n_callback(payload, {"type_class_map": {"tx_pb": "判别-破损,判别-污损"}})
    assert detections[0]["label"] == "判别-破损,判别-污损"


def test_parse_appendix_n_callback_skips_no_target_receipts() -> None:
    """无定位且无置信度的结果行(判别类算法 value=0 的「无目标」回执)不产出预测。"""

    payload = {
        "requestId": "r1",
        "resultList": [{
            "objectId": "p1",
            "results": [
                {"type": "hzyw", "value": "0", "code": "2000", "conf": 0.0, "pos": []},              # 无目标回执 → 跳过
                {"type": "hzyw", "value": "1", "code": "2000", "conf": 0.93,
                 "pos": [{"areas": [{"x": 10, "y": 10}, {"x": 50, "y": 50}]}]},                       # 真检出 → 保留
                {"type": "hzyw", "value": "", "code": "2000"},                                        # 无 conf 无 pos → 跳过
                {"type": "hzyw", "value": "1", "code": "2000", "conf": 0.8},                          # 有 conf 无定位 → 保留
            ],
        }],
    }
    detections = service_invoke.parse_appendix_n_callback(payload, {})
    assert len(detections) == 2
    assert detections[0]["bbox"] == [10, 10, 40, 40] and detections[0]["score"] == 0.93
    assert detections[1]["bbox"] is None and detections[1]["score"] == 0.8


def test_parse_appendix_n_callback_value_key_fallback() -> None:
    """映射键未命中 type 时按 value 兜底:判别类算法 type 固定、类别编码在 value。

    用户的 1=class_0,class_1 配置(键是 value 的值)不改动即可生效。
    """

    payload = {
        "requestId": "r1",
        "resultList": [{
            "objectId": "p1",
            "results": [
                {"type": "hzyw", "value": "1", "code": "2000", "conf": 0.93,
                 "pos": [{"areas": [{"x": 10, "y": 10}, {"x": 50, "y": 50}]}]},
                {"type": "hzyw", "value": "0", "code": "2000", "conf": 0.0, "pos": []},  # 无目标回执 → 跳过
            ],
        }],
    }
    detections = service_invoke.parse_appendix_n_callback(payload, {"type_class_map": {"1": "class_0,class_1"}})
    assert len(detections) == 1
    assert detections[0]["label"] == "class_0,class_1"


def test_parse_appendix_n_callback_type_key_takes_priority() -> None:
    """type 与 value 都命中映射时以 type 为准(协议口径:type 是识别类型编码)。"""

    payload = {
        "requestId": "r1",
        "resultList": [{
            "objectId": "p1",
            "results": [{"type": "tx_pb", "value": "1", "code": "2000", "conf": 0.9,
                         "pos": [{"areas": [{"x": 0, "y": 0}, {"x": 10, "y": 10}]}]}],
        }],
    }
    detections = service_invoke.parse_appendix_n_callback(payload, {"type_class_map": {"tx_pb": "按type", "1": "按value"}})
    assert detections[0]["label"] == "按type"


def test_parse_appendix_n_callback_honors_jsonpath_config() -> None:
    """回调模式:JSONPath 绑定优先作用于回调体——列表根/类别取用户配置,
    未命中的字段(分数/框)按附录N 协议兜底(conf/pos)。"""

    payload = {
        "requestId": "r1",
        "resultList": [{
            "objectId": "p1",
            "results": [
                {"type": "hzyw", "value": "1", "code": "2000", "conf": 0.93,
                 "pos": [{"areas": [{"x": 10, "y": 10}, {"x": 50, "y": 50}]}]},
                {"type": "hzyw", "value": "0", "code": "2000", "conf": 0.0, "pos": []},  # 无目标回执 → 跳过
            ],
        }],
    }
    config = {
        "root_path": "$.resultList[0].results[*]",
        "label_path": "value",       # 类别取 value → 经映射翻译
        "score_path": "score",       # 行里没有 score → 兜底 conf
        "bbox_path": "bbox",         # 行里没有 bbox → 兜底 pos(两点 → 矩形)
        "bbox_format": "xyxy",
        "type_class_map": {"1": "class_0,class_1"},
    }
    detections = service_invoke.parse_appendix_n_callback(payload, config)
    assert len(detections) == 1
    assert detections[0]["label"] == "class_0,class_1"
    assert detections[0]["score"] == 0.93
    assert detections[0]["bbox"] == [10, 10, 40, 40]


def test_parse_appendix_n_callback_root_path_body_falls_back_to_protocol() -> None:
    """列表根指向整个回调体($)时不是结果数组:按协议遍历兜底(存量配置兼容)。"""

    payload = dict(CALLBACK_BODY)
    payload["requestId"] = "r1"
    config = {
        "root_path": "$",
        "label_path": "label",
        "score_path": "score",
        "bbox_path": "bbox",
        "bbox_format": "xyxy",
        "type_class_map": {"tx_pb": "判别-破损"},
    }
    detections = service_invoke.parse_appendix_n_callback(payload, config)
    assert len(detections) == 1
    assert detections[0]["label"] == "判别-破损"
    assert detections[0]["bbox"] == [10, 10, 40, 40]
    assert detections[0]["object_id"] == "p1"


def test_parse_appendix_n_callback_keeps_mapped_verdict_rows() -> None:
    """映射命中的无定位回执保留:整图判别结论(编码经映射翻译),供 classify
    数据集按 top1 准确率评估;未映射的仍按「无目标」回执跳过。"""

    payload = {
        "requestId": "r1",
        "resultList": [{
            "objectId": "p1",
            "results": [
                {"type": "hzyw", "value": "0", "code": "2000", "conf": 0.0, "pos": []},  # 映射命中 → 保留
                {"type": "hzyw", "value": "9", "code": "2000", "conf": 0.0, "pos": []},  # 未映射 → 跳过
            ],
        }],
    }
    detections = service_invoke.parse_appendix_n_callback(payload, {"type_class_map": {"0": "class_1"}})
    assert len(detections) == 1
    assert detections[0]["label"] == "class_1"
    assert detections[0]["bbox"] is None
    assert detections[0]["score"] == 0.0


def test_parse_appendix_n_callback_point_mode() -> None:
    """点位模式:value 即结论——reading 返回原文、status 经映射翻译,无定位也不跳过。"""

    payload = {
        "requestId": "r1",
        "resultList": [{"objectId": "tann-1", "results": [{"type": "light", "value": "2", "code": "2000"}]}],
    }
    reading = service_invoke.parse_appendix_n_callback(payload, {"point_mode": "reading"})
    assert reading[0]["label"] == "2" and reading[0]["bbox"] is None and reading[0]["value"] == "2"
    status = service_invoke.parse_appendix_n_callback(payload, {"point_mode": "status", "type_class_map": {"2": "亮"}})
    assert status[0]["label"] == "亮"


def test_point_status_task_end_to_end(client: TestClient, monkeypatch) -> None:
    """点位状态任务全链路:按标注框裁剪点位图逐点调用,回调 value 经映射与期望状态比对。"""

    from app.core.models import TestAnnotation, TestClassLabel as PointClass, TestDataset as PointDataset, TestImage as PointImage

    session_factory = client.app.state.database.session_factory
    storage = client.app.state.storage
    task_runner.configure(session_factory, storage, client.app.state.settings)
    with session_factory() as session:
        session.add(PointDataset(id="tds-pt", name="指示灯点位集", task_type="status"))
        session.flush()
        session.add(PointClass(id="tcls-on", test_dataset_id="tds-pt", class_index=0, name="亮", color="#22c55e"))
        session.add(PointClass(id="tcls-off", test_dataset_id="tds-pt", class_index=1, name="灭", color="#94a3b8"))
        storage_name, _w, _h = storage.write_test_image("tds-pt", "timg-pt", "panel.png", png_bytes(), max_bytes=10 * 1024 * 1024)
        session.add(PointImage(id="timg-pt", test_dataset_id="tds-pt", file_name="panel.png", storage_name=storage_name, width=640, height=480, status="marked"))
        session.add(TestAnnotation(id="tann-on", test_image_id="timg-pt", test_dataset_id="tds-pt", test_class_id="tcls-on", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.add(TestAnnotation(id="tann-off", test_image_id="timg-pt", test_dataset_id="tds-pt", test_class_id="tcls-off", type="bbox", x=200, y=200, width=40, height=40, source="manual", sort_order=1))
        session.add(AlgorithmService(
            id="asvc-pt", name="指示灯识别", algo_name="light_algo", model_id=None, node_id="node-1", host="127.0.0.1", port=20011, status="running",
            request_config={
                "method": "POST", "url_template": "http://{{host}}:20011/picAnalyse",
                "headers": {"Content-Type": "application/json;charset=UTF-8"},
                "body_template": {
                    "requestHostIp": "{{callback_host}}", "requestHostPort": "{{callback_port}}",
                    "requestId": "{{request_id}}",
                    "objectList": [{"objectId": "{{object_id}}", "typeList": ["{{type}}"], "imageUrlList": ["{{image_url}}"]}],
                },
            },
            parse_config={"root_path": "$", "label_path": "value", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy", "type_class_map": {"2": "亮", "1": "灭"}},
            deploy_config={"base_image": "i", "start_cmd": "x", "container_name": "c", "container_port": 8000, "host_port": 20011, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "callback", "callback_timeout_s": 10, "task_type_map": {"status": "light"}},
        ))
        session.commit()

    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)
    monkeypatch.setattr(service_invoke, "render_point_crop", lambda storage, dataset_id, storage_name, bbox: b"fake-jpeg")
    monkeypatch.setattr(service_invoke, "ensure_point_image_on_ftp", lambda settings, ftp_dir, name, content: f"{ftp_dir}/{name}")

    def fake_call(request_config, context, *, timeout=30.0):
        request_id = context["request_id"]
        object_id = context["object_id"]
        value = "2" if object_id == "tann-on" else "1"

        def deliver() -> None:
            time.sleep(0.2)
            client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json={
                "requestId": request_id,
                "resultList": [{"objectId": object_id, "results": [{"type": "light", "value": value, "code": "2000"}]}],
            })
        threading.Thread(target=deliver, daemon=True).start()
        return 200, 5.0, {"code": 200}

    monkeypatch.setattr(service_invoke, "call_service", fake_call)

    response = client.post("/api/algorithm-test/tasks", json={"name": "指示灯点位", "service_id": "asvc-pt", "test_dataset_id": "tds-pt"})
    assert response.status_code == 201, response.text
    payload = _wait_status(client, response.json()["id"], {"completed", "failed"})
    assert payload["status"] == "completed", payload.get("error_message")

    records = client.get("/api/algorithm-test/records").json()
    record_id = next(item["id"] for item in records if item["test_dataset_id"] == "tds-pt")
    detail = client.get(f"/api/algorithm-test/records/{record_id}").json()
    metrics = detail["metrics_auto"]
    # 两个点位:value 2→亮、1→灭,与期望状态一致 → 点位准确率 100%
    assert metrics["point"] == {"kind": "status", "total": 2, "correct": 2, "accuracy": 1.0}
    per = {row["class"]: row for row in metrics["per_class"]}
    assert per["亮"]["correct"] == 1 and per["灭"]["correct"] == 1

    images = client.get(f"/api/algorithm-test/records/{record_id}/images").json()
    assert images["total"] == 2  # 每点位一行
    labels = {}
    for item in images["items"]:
        assert item["status"] == "ok"
        prediction = item["predictions"][0]
        # 点位占位已合并:annotation_id/bbox 与解析出的结论都在
        assert prediction["annotation_id"] in ("tann-on", "tann-off")
        assert prediction["bbox"] == [10.0, 10.0, 40.0, 40.0] or prediction["bbox"] == [200.0, 200.0, 40.0, 40.0]
        labels[prediction["annotation_id"]] = prediction["label"]
    assert labels == {"tann-on": "亮", "tann-off": "灭"}

    # 每点位详情:请求参数(objectId/点位图)与回调结果留存
    point_detail = client.get(f"/api/algorithm-test/records/{record_id}/images/{images['items'][0]['id']}/detail").json()
    assert point_detail["response_mode"] == "callback"
    assert point_detail["request_payload"]["body"]["objectList"][0]["objectId"] in ("tann-on", "tann-off")
    assert point_detail["request_payload"]["body"]["objectList"][0]["typeList"] == ["light"]
    assert point_detail["request_payload"]["body"]["objectList"][0]["imageUrlList"][0].startswith("/AnalyseData/ywa_tmp_")
    assert point_detail["response_payload"]["resultList"][0]["results"][0]["value"] in ("1", "2")
    # 逐点位 CSV
    csv_response = client.get(f"/api/algorithm-test/records/{record_id}/images-metrics.csv")
    assert csv_response.status_code == 200
    assert "expected" in csv_response.text and "亮" in csv_response.text
