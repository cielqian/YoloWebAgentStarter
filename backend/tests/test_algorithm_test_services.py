"""算法服务编排与试跑校验:mock remote_client 与 FTP,本地起真实 HTTP 服务。"""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.algorithm_test import deploy_service, service_invoke
from app.algorithm_deploy import remote_client
from app.core.models import AlgorithmService, ClassLabel, Dataset, ModelVersion, TestAnnotation, TestClassLabel, TestDataset, TestImage
from app.ftp import service as ftp_service_module


def png_bytes(color: str = "#4477aa", size: tuple[int, int] = (100, 100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def seeded(client: TestClient, tmp_path: Path):
    """造齐:onnx 模型 + 训练数据集类别 + 测试数据集/图片/预期标注 + 源码目录。"""

    session_factory = client.app.state.database.session_factory
    storage = client.app.state.storage
    with session_factory() as session:
        dataset = Dataset(id="ds1", name="训练集", task_type="detect")
        session.add(dataset)
        session.flush()
        crack = ClassLabel(id="cls-crack", dataset_id="ds1", class_index=0, name="crack", color="#22c55e")
        rust = ClassLabel(id="cls-rust", dataset_id="ds1", class_index=1, name="rust", color="#f97316")
        session.add_all([crack, rust])
        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"onnx-bytes")
        model = ModelVersion(
            id="mdl1", name="yolo11n-crack", version="v3", source="training_task", artifact_type="best",
            format="onnx", task_type="detect", engine_type="ultralytics", model_path=str(model_file),
            status="active", metrics_json={}, notes="", dataset_id="ds1",
        )
        session.add(model)

        test_dataset = TestDataset(id="tds1", name="塔筒裂缝-测试集", task_type="detect", source="local")
        session.add(test_dataset)
        session.flush()
        tcls = TestClassLabel(id="tcls-crack", test_dataset_id="tds1", class_index=0, name="crack", color="#22c55e")
        tcls2 = TestClassLabel(id="tcls-rust", test_dataset_id="tds1", class_index=1, name="rust", color="#f97316")
        session.add_all([tcls, tcls2])
        storage_name, width, height = storage.write_test_image("tds1", "timg1", "IMG_0428.png", png_bytes(), max_bytes=10 * 1024 * 1024)
        image = TestImage(id="timg1", test_dataset_id="tds1", file_name="IMG_0428.png", storage_name=storage_name, width=width, height=height, status="unmarked")
        session.add(image)
        session.add(TestAnnotation(id="tann1", test_image_id="timg1", test_dataset_id="tds1", test_class_id="tcls-crack", type="bbox", x=10, y=10, width=40, height=40, source="manual", sort_order=0))
        session.commit()

    return {"model_id": "mdl1"}


def _stub_svn_project(destination, algo_name: str = "blade_crack", with_pipeline: bool = True) -> None:  # noqa: ANN001
    """模拟 SVN 工作副本:launcher/main/mapping + models/<算法>/pipeline.json。"""

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "launcher.py").write_text("print('launcher')\n", encoding="utf-8")
    (destination / "main.py").write_text("print('main')\n", encoding="utf-8")
    (destination / "inferencer_mapping.json").write_text("{}", encoding="utf-8")
    model_dir = destination / "models" / algo_name
    model_dir.mkdir(parents=True, exist_ok=True)
    if with_pipeline:
        (model_dir / "pipeline.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def fake_agent(monkeypatch):
    """mock 远端 agent 协议 + SVN/FTP 管线:记录调用并让部署停在 ready,由测试驱动状态。"""

    calls: dict[str, object] = {}
    agent_state = {"status": "ready"}

    monkeypatch.setattr(deploy_service, "_check_svn_available", lambda settings: None)
    monkeypatch.setattr(deploy_service, "_check_ftp_model_dir", lambda settings, algo_name: None)
    monkeypatch.setattr(deploy_service, "_svn_refresh", lambda settings, destination, algo_name, timeout=1800.0: _stub_svn_project(destination, algo_name) or "15440")
    def _fake_sync(settings, algo_name, target_dir):  # noqa: ANN001, ANN202
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "crack.onnx").write_bytes(b"onnx-ftp-model")
        return ["crack.onnx(1 KB)"]
    monkeypatch.setattr(deploy_service, "_sync_ftp_models", _fake_sync)

    monkeypatch.setattr(deploy_service, "check_node_services", lambda node: {"services_supported": True})
    monkeypatch.setattr(remote_client, "create_service", lambda node, spec: calls.setdefault("create", spec) or {"service_id": spec["service_id"], "status": "pending"})
    monkeypatch.setattr(remote_client, "upload_workspace", lambda node, service_id, archive: calls.setdefault("upload", str(archive)) or {"status": "ready"})
    monkeypatch.setattr(remote_client, "start_service", lambda node, service_id: calls.setdefault("start", service_id) or {"status": agent_state["status"]})
    monkeypatch.setattr(remote_client, "service_status", lambda node, service_id: {"status": agent_state["status"], "container_ip": agent_state.get("container_ip") or ""})
    monkeypatch.setattr(remote_client, "service_logs", lambda node, service_id, tail=400: "container log line")
    monkeypatch.setattr(remote_client, "stop_service", lambda node, service_id: {"status": "stopped"})
    monkeypatch.setattr(remote_client, "delete_service", lambda node, service_id: calls.setdefault("delete", service_id))
    return {"calls": calls, "state": agent_state}


def _configure_settings(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    """client fixture 的 settings 是 frozen dataclass:替换 app.state 上的副本(打桩后的管线不读源码目录)。"""

    client.app.state.settings = replace(client.app.state.settings, algorithm_deploy_source_dir=None)


def _add_node(client: TestClient, monkeypatch) -> str:
    """注册一个算法服务节点(monkeypatch 掉 SettingsService 的节点读取,避免真实配置文件)。"""

    monkeypatch.setattr(
        "app.algorithm_test.deploy_service.SettingsService.list_deploy_nodes",
        lambda self: [{"id": "node-1", "name": "node-01", "url": "http://127.0.0.1:18010", "token": "", "enabled": True}],
    )
    return "node-1"


def _wait_status(client: TestClient, service_id: str, expected: set[str], timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    payload = {}
    while time.monotonic() < deadline:
        payload = client.get(f"/api/algorithm-test/services/{service_id}").json()
        if payload.get("status") in expected:
            return payload
        time.sleep(0.2)
    return payload


def _wait_deploy_log(client: TestClient, service_id: str, fragment: str, timeout: float = 10.0) -> str:
    """部署日志由后台线程异步追加:轮询等待指定片段出现。"""

    deadline = time.monotonic() + timeout
    logs = ""
    while time.monotonic() < deadline:
        logs = client.get(f"/api/algorithm-test/services/{service_id}/deploy-logs").json()["logs"]
        if fragment in logs:
            return logs
        time.sleep(0.2)
    return logs


def test_create_service_deploys_and_reaches_running(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    response = client.post("/api/algorithm-test/services", json={
        "name": "crack-detect-v3",
        "algo_name": "blade_crack",
        "node_id": node_id,
        "request_config": {"method": "POST", "url_template": "http://{{host}}:{{port}}/picAnalyse", "headers": {}, "body_template": {"requestId": "{{request_id}}"}},
        "parse_config": {"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"},
        "deploy_config": {"base_image": "pytorch:2.3.1", "container_port": 8000, "start_cmd": "uvicorn app:app --port 8000", "health_timeout_s": 5},
    })
    assert response.status_code == 201, response.text
    service_id = response.json()["id"]
    assert response.json()["status"] in ("creating", "starting")

    fake_agent["state"]["status"] = "running"
    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload
    assert fake_agent["calls"]["create"]["health_timeout_s"] == 5
    assert payload["port"] >= 31000

    # 列表惰性同步可读
    listed = client.get("/api/algorithm-test/services").json()
    assert any(item["id"] == service_id for item in listed)

    # 停止 / 日志 / 删除
    assert client.post(f"/api/algorithm-test/services/{service_id}/stop").json()["status"] == "stopped"
    assert "container log line" in client.get(f"/api/algorithm-test/services/{service_id}/logs").json()["logs"]
    assert client.delete(f"/api/algorithm-test/services/{service_id}").status_code == 204


def test_create_service_package_layout(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """部署包结构 = 容器 /workspace:common_service_onnx 内容平铺 + SVN 代码 + FTP 覆盖的模型。"""

    uploaded: dict[str, bytes] = {}

    def fake_upload(node, service_id, archive) -> dict:  # noqa: ANN001, ANN202
        uploaded["bytes"] = archive.read_bytes()
        # 上传完成才放行 running,避免懒同步抢在部署线程前把状态翻转
        fake_agent["state"]["status"] = "running"
        return {"status": "ready"}

    monkeypatch.setattr(remote_client, "upload_workspace", fake_upload)
    node_id = _add_node(client, monkeypatch)
    response = client.post("/api/algorithm-test/services", json={
        "name": "package-layout-svc",
        "algo_name": "blade_crack",
        "node_id": node_id,
        "request_config": {"method": "POST", "url_template": "http://{{host}}:{{port}}/picAnalyse", "headers": {}, "body_template": {"requestId": "{{request_id}}"}},
        "parse_config": {"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"},
        "deploy_config": {"base_image": "pytorch:2.3.1", "container_port": 8000, "start_cmd": "uvicorn app:app --port 8000", "health_timeout_s": 5},
    })
    assert response.status_code == 201, response.text
    payload = _wait_status(client, response.json()["id"], {"running", "failed"})
    assert payload["status"] == "running", payload
    import io
    import zipfile as zf
    names = zf.ZipFile(io.BytesIO(uploaded["bytes"])).namelist()
    # 包根 = 容器 /workspace:launcher.py 平铺在根(镜像 ENTRYPOINT 找它),模型在 models/<算法名>/ 下
    assert "launcher.py" in names
    assert "main.py" in names
    assert "logs/.keep" in names
    assert "models/blade_crack/pipeline.json" in names
    assert "models/blade_crack/crack.onnx" in names
    assert not any(name.startswith("common_service_onnx/") for name in names)
    assert not any(".svn" in name for name in names)


def test_create_service_failure_lands_on_failed(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    monkeypatch.setattr(remote_client, "create_service", lambda node, spec: (_ for _ in ()).throw(deploy_service.ValidationError("algorithm_deploy_node_error", "agent 拒绝")))
    response = client.post("/api/algorithm-test/services", json={
        "name": "bad-service", "algo_name": "blade_crack", "node_id": node_id,
        "request_config": {"url_template": "http://{{host}}/x"},
        "deploy_config": {"base_image": "img", "start_cmd": "x"},
    })
    assert response.status_code == 201
    payload = _wait_status(client, response.json()["id"], {"failed"})
    assert payload["status"] == "failed"
    assert "agent 拒绝" in (payload["last_health_error"] or "")

    # 部署日志记录异常:阶段 + 原因 + 堆栈
    logs = _wait_deploy_log(client, response.json()["id"], "ValidationError")
    assert "部署失败" in logs
    assert "agent 拒绝" in logs
    assert "Traceback" in logs or "ValidationError" in logs


def _create_running_service(client: TestClient, fake_agent: dict, node_id: str, name: str = "crack-detect-v3", port: int = 31000) -> str:
    """创建服务并等到 running,返回服务 id。"""

    response = client.post("/api/algorithm-test/services", json={
        "name": name,
        "algo_name": "blade_crack",
        "node_id": node_id,
        "request_config": {"method": "POST", "url_template": "http://{{host}}:{{port}}/picAnalyse", "headers": {}, "body_template": {"requestId": "{{request_id}}"}},
        "parse_config": {"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy", "sample_response": '{"detections": []}'},
        "deploy_config": {"base_image": "pytorch:2.3.1", "container_port": 8000, "host_port": port, "start_cmd": "uvicorn app:app --port 8000", "health_timeout_s": 5},
    })
    assert response.status_code == 201, response.text
    service_id = response.json()["id"]
    fake_agent["state"]["status"] = "running"
    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload
    return service_id


def test_update_service_config_only_takes_effect_without_redeploy(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """仅改名称/调用/解析配置:即时落库,不触发重新部署。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)

    response = client.patch(f"/api/algorithm-test/services/{service_id}", json={
        "name": "crack-detect-v4",
        "parse_config": {"root_path": "$.results[*]", "label_path": "type", "score_path": "conf", "bbox_path": "box", "bbox_format": "xyxy"},
    })
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["name"] == "crack-detect-v4"
    assert payload["status"] == "running"
    assert payload["parse_config"]["root_path"] == "$.results[*]"
    assert "delete" not in fake_agent["calls"]

    # 局部更新:只传 label_path,其余解析配置保留上一行的修改
    partial = client.patch(f"/api/algorithm-test/services/{service_id}", json={"parse_config": {"label_path": "label"}})
    assert partial.status_code == 200
    assert partial.json()["parse_config"]["root_path"] == "$.results[*]"
    assert partial.json()["parse_config"]["label_path"] == "label"
    # 服务返回样例随 parse_config 持久化,局部更新不丢
    assert partial.json()["parse_config"]["sample_response"] == '{"detections": []}'

    # 同名服务不存在时才允许改名;再改回原名不与自己冲突
    conflict = client.patch(f"/api/algorithm-test/services/{service_id}", json={"name": "crack-detect-v4"})
    assert conflict.status_code == 200


def test_update_service_name_conflict_rejected(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    first = _create_running_service(client, fake_agent, node_id, name="svc-first")
    second = _create_running_service(client, fake_agent, node_id, name="svc-second", port=31001)

    response = client.patch(f"/api/algorithm-test/services/{second}", json={"name": "svc-first"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "algorithm_service_name_exists"
    assert client.get(f"/api/algorithm-test/services/{first}").json()["name"] == "svc-first"


def test_update_service_infra_change_redeploys_with_logs(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """改基础镜像(容器参数):自动清旧容器并重新部署,部署日志记录全过程。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)

    response = client.patch(f"/api/algorithm-test/services/{service_id}", json={
        "deploy_config": {"base_image": "pytorch:2.4.0", "container_port": 8000, "start_cmd": "uvicorn app:app --port 8000", "health_timeout_s": 5},
    })
    assert response.status_code == 200, response.text
    assert response.json()["status"] in ("creating", "starting")

    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload
    assert payload["deploy_config"]["base_image"] == "pytorch:2.4.0"
    # 未传 host_port/response_mode:沿用原值,不重置
    allocated_port = payload["port"]
    assert payload["deploy_config"]["host_port"] == allocated_port
    assert payload["deploy_config"]["response_mode"] == "sync"
    assert fake_agent["calls"]["delete"] == f"svc_{service_id}"

    logs = _wait_deploy_log(client, service_id, "部署完成")
    assert "配置变更,重新部署" in logs
    assert "旧容器已清理" in logs
    assert "部署完成" in logs


def test_deploy_port_conflict_auto_bumps_to_next_free_port(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """部署时 agent 绑定端口失败(真实占用):自动换下一个空闲端口重试并记入部署日志。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    attempts = {"n": 0}

    def flaky_create(node, spec):  # noqa: ANN001, ANN202
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise deploy_service.ValidationError(
                "algorithm_deploy_node_error",
                f"节点返回 HTTP 500：Bind for 0.0.0.0:{spec['host_port']} failed: port is already allocated",
            )
        # 重试通过后才放行 running,避免懒同步抢在换端口前翻转状态
        fake_agent["state"]["status"] = "running"
        fake_agent["calls"].setdefault("create", spec)
        return {"service_id": spec["service_id"], "status": "pending"}

    monkeypatch.setattr(remote_client, "create_service", flaky_create)
    response = client.post("/api/algorithm-test/services", json={
        "name": "port-bump-svc",
        "algo_name": "blade_crack",
        "node_id": node_id,
        "request_config": {"url_template": "http://{{host}}:{{port}}/picAnalyse"},
        "deploy_config": {"base_image": "img", "start_cmd": "x"},
    })
    assert response.status_code == 201, response.text
    service_id = response.json()["id"]
    assert response.json()["port"] == 31000  # 默认范围 31000-31999,首个空闲端口

    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload
    assert payload["port"] == 31001
    assert fake_agent["calls"]["create"]["host_port"] == 31001
    logs = _wait_deploy_log(client, service_id, "自动改用")
    assert "端口 31000 被占用,自动改用 31001" in logs


def test_update_service_rejected_while_deploying(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """部署进行中(creating)不允许编辑。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)
    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        service = session.get(AlgorithmService, service_id)
        service.status = "creating"
        session.commit()
    response = client.patch(f"/api/algorithm-test/services/{service_id}", json={"name": "busy-svc-renamed"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "algorithm_service_busy"
    with session_factory() as session:
        session.get(AlgorithmService, service_id).status = "running"
        session.commit()


def test_precheck_with_algo_name(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """预检按算法服务名:SVN/FTP 打桩通过时 ok=True 并回带算法名与端口。"""

    _add_node(client, monkeypatch)
    response = client.post("/api/algorithm-test/services/precheck", json={"algo_name": "blade_crack", "node_id": "node-1", "base_image": "img"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["algo"] == {"name": "blade_crack"}
    assert body["port"] >= 31000


def test_precheck_reports_ftp_model_dir_missing(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """FTP 上没有该算法的模型目录:预检失败并给出原因。"""

    _add_node(client, monkeypatch)
    monkeypatch.setattr(deploy_service, "_check_ftp_model_dir", lambda settings, algo_name: f"FTP 上没有该算法的模型目录:/ipp/suanfa_ipp/{algo_name}。")
    response = client.post("/api/algorithm-test/services/precheck", json={"algo_name": "no_such_algo", "node_id": "node-1", "base_image": "img"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert any(item["code"] == "ftp_model_dir_missing" for item in body["issues"])


def test_create_service_missing_algo_dir_lands_failed(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """SVN 工程里没有该算法的 models/<算法名>/pipeline.json:部署失败,日志提示核对服务名。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    monkeypatch.setattr(
        deploy_service, "_svn_refresh",
        lambda settings, destination, algo_name, timeout=1800.0: _stub_svn_project(destination, algo_name, with_pipeline=False) or "15440",
    )
    response = client.post("/api/algorithm-test/services", json={
        "name": "wrong-algo-name",
        "algo_name": "no_such_algo",
        "node_id": node_id,
        "request_config": {"url_template": "http://{{host}}/x"},
        "deploy_config": {"base_image": "img", "start_cmd": "x"},
    })
    assert response.status_code == 201
    payload = _wait_status(client, response.json()["id"], {"failed"})
    assert payload["status"] == "failed"
    logs = _wait_deploy_log(client, payload["id"], "请核对算法服务名")
    assert "no_such_algo" in logs


def test_redeploy_service_pulls_latest_and_restarts(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """手动重新部署:清旧容器 + 重新走 SVN/FTP 管线(拿到最新模型文件)后启动。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)

    # 部署完成后再触发重部署,并记录第一次上传的包内容做对比
    uploads: list[bytes] = []
    def capture_upload(node, sid, archive) -> dict:  # noqa: ANN001, ANN202
        uploads.append(archive.read_bytes())
        fake_agent["state"]["status"] = "running"
        return {"status": "ready"}
    monkeypatch.setattr(remote_client, "upload_workspace", capture_upload)

    response = client.post(f"/api/algorithm-test/services/{service_id}/redeploy")
    assert response.status_code == 200, response.text
    assert response.json()["status"] in ("creating", "starting")

    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload
    # 旧容器被清理 + 重新上传部署包(包含 FTP 覆盖后的模型文件)
    assert fake_agent["calls"]["delete"] == f"svc_{service_id}"
    assert len(uploads) == 1  # 打桩在创建完成之后:这里捕获到的就是重部署那次上传
    import io
    import zipfile as zf
    names = zf.ZipFile(io.BytesIO(uploads[-1])).namelist()
    assert "models/blade_crack/crack.onnx" in names
    logs = _wait_deploy_log(client, service_id, "手动重新部署")
    assert "FTP 模型同步完成" in logs
    assert "部署完成" in logs


def test_redeploy_service_rejected_while_busy(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """部署进行中不允许重新部署。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)
    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        service = session.get(AlgorithmService, service_id)
        service.status = "creating"
        session.commit()
    response = client.post(f"/api/algorithm-test/services/{service_id}/redeploy")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "algorithm_service_busy"
    with session_factory() as session:
        session.get(AlgorithmService, service_id).status = "running"
        session.commit()


def test_deploy_injects_platform_ftp_env(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """部署时注入平台 FTP 设置为容器 env 默认值;用户显式配置的同名变量优先。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    from app.settings.schemas import FtpSettingsUpdate
    from app.settings.service import SettingsService
    SettingsService(client.app.state.settings).update_ftp_settings(FtpSettingsUpdate(
        host="10.9.8.7", port=10021, username="ftp_user1", password="ftp-pass-1",
    ))

    def _create(name: str, extra_env: dict) -> dict:
        captured: dict = {}

        def recording_create(node, spec):  # noqa: ANN001, ANN202
            captured["env"] = spec["env"]
            return {"service_id": spec["service_id"], "status": "pending"}

        monkeypatch.setattr(remote_client, "create_service", recording_create)
        response = client.post("/api/algorithm-test/services", json={
            "name": name,
            "algo_name": "blade_crack",
            "node_id": node_id,
            "request_config": {"url_template": "http://{{host}}/x"},
            "deploy_config": {"base_image": "img", "start_cmd": "x", "env": extra_env},
        })
        assert response.status_code == 201, response.text
        service_id = response.json()["id"]
        # 先等部署线程真的调到 create_service,再放行 running:懒同步会在部署线程
        # 未完成时把 starting 翻成 running(agent 全局状态),抢先 assert 会拿到空 captured
        fake_agent["state"]["status"] = "running"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and "env" not in captured:
            time.sleep(0.05)
        assert "env" in captured, "部署线程未在超时内创建容器"
        payload = _wait_status(client, service_id, {"running", "failed"})
        assert payload["status"] == "running", payload
        return payload, captured["env"]

    payload, env = _create("ftp-inject-svc", {"SERVER_PORT": "20012"})
    assert env["FTP_HOST"] == "10.9.8.7"
    assert env["FTP_PORT"] == "10021"
    assert env["FTP_USERNAME"] == "ftp_user1"
    assert env["FTP_PASSWORD"] == "ftp-pass-1"
    assert env["SERVER_PORT"] == "20012"  # 用户显式配置保留
    logs = _wait_deploy_log(client, payload["id"], "已注入平台 FTP 配置")
    assert "10.9.8.7:10021" in logs
    assert "ftp-pass-1" not in logs  # 密码不回显

    # 用户显式给 FTP_HOST 时以用户为准
    _, env2 = _create("ftp-override-svc", {"FTP_HOST": "10.0.0.9"})
    assert env2["FTP_HOST"] == "10.0.0.9"


def test_validate_service_end_to_end(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """试跑校验全链路:本地起真 HTTP 服务返回固定 JSON,FTP 上传打桩。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            # 服务端模拟:识别出 crack(与预期框 10,10,40,40 高 IoU)+ 一个误检
            payload = {"detections": [
                {"label": "crack", "score": 0.92, "bbox": [10, 10, 50, 50]},
                {"label": "rust", "score": 0.55, "bbox": [70, 70, 90, 90]},
            ]}
            assert "imageUrlList" in json.dumps(body) or "requestId" in body, body
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        uploaded: list[tuple[str, str]] = []
        deleted: list[str] = []
        monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: uploaded.append((directory, name)) or None)
        monkeypatch.setattr(ftp_service_module.FtpService, "mkdir", lambda self, path: None)
        monkeypatch.setattr(ftp_service_module.FtpService, "delete", lambda self, path: deleted.append(path) or None)

        session_factory = client.app.state.database.session_factory
        with session_factory() as session:
            service = AlgorithmService(
                id="asvc1", name="crack-detect-v3", model_id="mdl1", node_id=node_id, host="127.0.0.1", port=20011,
                status="running",
                request_config={
                    "method": "POST",
                    "url_template": f"http://127.0.0.1:{port}/picAnalyse",
                    "headers": {"Content-Type": "application/json"},
                    "body_template": {
                        "requestId": "{{request_id}}",
                        "objectList": [{"objectId": "{{object_id}}", "imageUrlList": ["{{image_url}}"]}],
                    },
                },
                parse_config={"root_path": "$.detections[*]", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy"},
                deploy_config={"base_image": "img", "start_cmd": "x", "container_name": "c1", "container_port": 8000, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "sync", "task_type_map": {}},
            )
            session.add(service)
            session.commit()

        response = client.post("/api/algorithm-test/services/asvc1/validate", json={"test_dataset_id": "tds1", "image_id": "timg1"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["http_status"] == 200
        assert len(body["detections"]) == 2
        # crack 命中预期;rust 是误检;image_id 未配 point_id → objectId 字段被剔除
        assert body["matched"] == 1
        assert body["false_alarms"] == 1
        assert body["missed"] == 0
        assert "object_id" in body["skipped_placeholders"]
        # FTP 分发到按次临时目录(/AnalyseData/ywa_tmp_val_...),试跑结束整目录删除
        assert uploaded and uploaded[0][0].startswith("/AnalyseData/ywa_tmp_val_")
        assert deleted == [uploaded[0][0]]
        # 算法原始返回原样回带
        assert body["raw_response"]["detections"][0]["label"] == "crack"
        with session_factory() as session:
            image = session.get(TestImage, "timg1")
            assert image.ftp_path == uploaded[0][0] + "/" + image.storage_name
    finally:
        server.shutdown()


def test_ftp_tmp_dir_lifecycle(client: TestClient, seeded, tmp_path: Path, monkeypatch) -> None:
    """临时分发目录生命周期:目录名带 /AnalyseData/ywa_tmp_ 前缀;ensure 上传并回填 ftp_path;删除失败不影响调用方。"""

    uploads: list[str] = []
    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: uploads.append(directory) or None)
    monkeypatch.setattr(ftp_service_module.FtpService, "mkdir", lambda self, path: None)

    ftp_dir = service_invoke.new_ftp_tmp_dir("val")
    assert ftp_dir.startswith("/AnalyseData/ywa_tmp_val_")

    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        image = session.get(TestImage, "timg1")
        path = service_invoke.ensure_image_on_ftp(client.app.state.settings, client.app.state.storage, image, ftp_dir=ftp_dir)
        assert path == f"{ftp_dir}/{image.storage_name}"
        assert image.ftp_path == path
    assert uploads == [ftp_dir]

    # 删除失败只记日志,不抛异常
    def boom(self, path):  # noqa: ANN001, ANN202
        raise RuntimeError("ftp down")
    monkeypatch.setattr(ftp_service_module.FtpService, "delete", boom)
    service_invoke.delete_ftp_tmp_dir(client.app.state.settings, ftp_dir)


def test_deploy_nodes_crud(client: TestClient, monkeypatch) -> None:
    """算法服务节点在独立配置列表上 CRUD,与训练节点互不影响。"""

    # 添加(在线检查失败也允许保存,只标 offline)
    response = client.post("/api/algorithm-test/deploy/nodes", json={"name": "test-node", "url": "http://127.0.0.1:18010", "token": "", "enabled": True})
    assert response.status_code == 201, response.text
    node = response.json()
    assert node["name"] == "test-node"

    listed = client.get("/api/algorithm-test/deploy/nodes").json()
    assert any(item["id"] == node["id"] for item in listed)
    target = next(item for item in listed if item["id"] == node["id"])
    assert target["status"] == "offline"  # 本地无 agent
    assert target["token_configured"] is False

    # 训练节点列表不受影响
    training = client.get("/api/training/nodes").json()
    assert all(item["id"] != node["id"] for item in training)

    # 重复地址拒绝
    duplicate = client.post("/api/algorithm-test/deploy/nodes", json={"name": "dup", "url": "http://127.0.0.1:18010", "token": "", "enabled": True})
    assert duplicate.status_code == 409

    # 测试连接(不可达 → ok=False 而非报错)
    test_result = client.post("/api/algorithm-test/deploy/nodes/test", json={"url": "http://127.0.0.1:1", "token": ""})
    assert test_result.status_code == 200
    assert test_result.json()["ok"] is False

    # 非法 URL
    assert client.post("/api/algorithm-test/deploy/nodes/test", json={"url": "ftp://x", "token": ""}).json()["ok"] is False

    assert client.delete(f"/api/algorithm-test/deploy/nodes/{node['id']}").status_code == 204
    assert client.get("/api/algorithm-test/deploy/nodes").json() == []


def test_deploy_network_mode_uses_container_ip(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """macvlan 网络模式:不分配宿主端口,接口地址 = 容器IP:容器端口(复用宿主机网段)。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    fake_agent["state"]["container_ip"] = "10.20.30.40"
    response = client.post("/api/algorithm-test/services", json={
        "name": "net-mode-svc",
        "algo_name": "blade_crack",
        "node_id": node_id,
        "request_config": {"url_template": "http://{{host}}:{{port}}/picAnalyse"},
        "deploy_config": {"base_image": "img", "start_cmd": "x", "network": "ywa-lan", "container_port": 20012},
    })
    assert response.status_code == 201, response.text
    payload = response.json()
    service_id = payload["id"]
    # 网络模式:记录端口 = 容器端口(不做宿主端口映射,不在 31000 段分配)
    assert payload["port"] == 20012
    fake_agent["state"]["status"] = "running"
    result = _wait_status(client, service_id, {"running", "failed"})
    assert result["status"] == "running", result
    # 接口地址跟随 agent 上报的容器 IP
    assert result["host"] == "10.20.30.40"
    assert result["port"] == 20012
    logs = _wait_deploy_log(client, service_id, "复用宿主机网络")
    assert "http://10.20.30.40:20012" in logs


def test_validate_service_callback_mode(client: TestClient, seeded, tmp_path: Path, monkeypatch) -> None:
    """附录N 回调模式试跑:登记等待 → ACK → 回调线程投递 → 平台解析比对并回带回调原文。

    回归背景:此前试跑校验不为回调登记等待者,容器回调按 requestId 找不到
    记录被拒({code:400}),回调内容在试跑里丢失。
    """

    _configure_settings(client, tmp_path, monkeypatch)
    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        session.add(AlgorithmService(
            id="asvc-cb", name="cb-validate", algo_name="blade_crack", node_id="node-1", host="127.0.0.1", port=20012, status="running",
            request_config={"method": "POST", "url_template": "http://127.0.0.1:1/picAnalyse", "headers": {}, "body_template": {"requestId": "{{request_id}}"}},
            parse_config={"root_path": "$", "label_path": "label", "score_path": "score", "bbox_path": "bbox", "bbox_format": "xyxy", "type_class_map": {"tx_pb": "crack"}},
            deploy_config={"base_image": "img", "start_cmd": "x", "container_name": "c1", "container_port": 20012, "health_timeout_s": 5, "restart_policy": "no", "response_mode": "callback", "callback_timeout_s": 10, "task_type_map": {}},
        ))
        session.commit()

    deleted: list[str] = []
    monkeypatch.setattr(ftp_service_module.FtpService, "upload", lambda self, directory, name, data: None)
    monkeypatch.setattr(ftp_service_module.FtpService, "mkdir", lambda self, path: None)
    monkeypatch.setattr(ftp_service_module.FtpService, "delete", lambda self, path: deleted.append(path) or None)

    def fake_call(request_config, context, *, timeout=30.0):  # noqa: ANN001, ANN202
        def deliver() -> None:
            time.sleep(0.3)
            # 模拟算法容器:按附录N 规约回调平台(此处直接打平台命名空间路由)
            client.post("/api/algorithm-test/callback/picAnalyseRetNotify", json={
                "requestId": context["request_id"],
                "resultList": [{"objectId": "p1", "results": [{
                    "type": "tx_pb", "value": "1", "code": "2000", "resImageUrl": "",
                    "pos": [{"areas": [{"x": 10, "y": 10}, {"x": 50, "y": 50}]}],
                    "conf": 0.9123, "desc": "缺陷",
                }]}],
            })
        threading.Thread(target=deliver, daemon=True).start()
        return 200, 12.0, {"code": 200}

    monkeypatch.setattr(service_invoke, "call_service", fake_call)

    response = client.post("/api/algorithm-test/services/asvc-cb/validate", json={"test_dataset_id": "tds1", "image_id": "timg1"})
    assert response.status_code == 200, response.text
    body = response.json()
    # 回调解析出 crack(tx_pb 映射),IoU 0.64 ≥ 0.5 命中唯一预期
    assert body["matched"] == 1 and body["missed"] == 0 and body["false_alarms"] == 0
    assert body["detections"][0]["label"] == "crack"
    assert body["detections"][0]["score"] == 0.9123
    assert body["callback_payload"] and body["callback_payload"]["requestId"]
    assert body["raw_response"] == {"code": 200}  # 回调模式下原始返回 = ACK 应答体
    # 回调模式:延迟删除临时目录(2 分钟后),不影响断言


def test_redeploy_backfills_missing_container_name_and_port(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """直插/历史数据的兜底:空容器名与空宿主端口在重部署时自动补齐,spec 始终合法。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)

    # 模拟直插数据:清空容器名与宿主端口(服务回到可重部署的终态)
    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        from app.core.models import AlgorithmService

        service = session.get(AlgorithmService, service_id)
        config = dict(service.deploy_config)
        config["container_name"] = ""
        config["host_port"] = None
        service.deploy_config = config
        service.port = None
        service.status = "stopped"
        session.commit()

    # 覆盖 fixture 的 setdefault 桩(只记首次 create),改为记录最新一次重部署的 spec
    def recording_create(node, spec):  # noqa: ANN001, ANN202
        fake_agent["calls"]["create"] = spec
        return {"service_id": spec["service_id"], "status": "pending"}
    monkeypatch.setattr(remote_client, "create_service", recording_create)

    response = client.post(f"/api/algorithm-test/services/{service_id}/redeploy")
    assert response.status_code == 200, response.text
    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload

    spec = fake_agent["calls"]["create"]
    # 容器名与宿主端口都已兜底生成,agent 侧校验可通过
    assert spec["name"] and spec["name"] != ""
    assert 1 <= spec["host_port"] <= 65535
    assert spec["network"] is None
    # 兜底值已回写服务配置与接口地址(host 同步回写,任务快照才能解析 {{host}})
    with session_factory() as session:
        service = session.get(AlgorithmService, service_id)
        assert service.deploy_config["container_name"] == spec["name"]
        assert service.port == spec["host_port"]
        assert service.host


def test_redeploy_network_mode_spec_carries_network(client: TestClient, seeded, fake_agent, tmp_path: Path, monkeypatch) -> None:
    """网络模式(macvlan):spec 携带 network,宿主端口口径 = 容器端口(不做端口映射)。"""

    _configure_settings(client, tmp_path, monkeypatch)
    node_id = _add_node(client, monkeypatch)
    service_id = _create_running_service(client, fake_agent, node_id)

    session_factory = client.app.state.database.session_factory
    with session_factory() as session:
        from app.core.models import AlgorithmService

        service = session.get(AlgorithmService, service_id)
        config = dict(service.deploy_config)
        config["network"] = "algonet"
        service.deploy_config = config
        service.status = "stopped"
        session.commit()

    # 覆盖 fixture 的 setdefault 桩(只记首次 create),改为记录最新一次重部署的 spec
    def recording_create(node, spec):  # noqa: ANN001, ANN202
        fake_agent["calls"]["create"] = spec
        return {"service_id": spec["service_id"], "status": "pending"}
    monkeypatch.setattr(remote_client, "create_service", recording_create)

    response = client.post(f"/api/algorithm-test/services/{service_id}/redeploy")
    assert response.status_code == 200, response.text
    payload = _wait_status(client, service_id, {"running", "failed"})
    assert payload["status"] == "running", payload

    spec = fake_agent["calls"]["create"]
    assert spec["network"] == "algonet"
    assert spec["host_port"] == spec["container_port"]
