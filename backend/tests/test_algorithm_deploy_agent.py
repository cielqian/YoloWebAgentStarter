"""算法服务部署:agent 侧 ServiceManager 与平台侧部署包模板的测试。

agent.py 以独立脚本形式运行,这里用 importlib 按路径加载做单元验证;
docker 相关路径依赖 docker 可用性,CI/无 docker 环境只跑校验与解压分支。
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

AGENT_PATH = Path(__file__).resolve().parents[2] / "compute-agent" / "agent.py"

if not AGENT_PATH.is_file():
    pytest.skip("compute-agent/agent.py not found", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("ywa_agent", AGENT_PATH)
agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent)


@pytest.fixture
def manager(tmp_path: Path):
    return agent.ServiceManager(tmp_path / "svc")


def _ensure_pending(manager, service_id: str = "s1") -> None:
    """无 docker 环境下 create 会被 501 拦截,直接注入等价内存态继续测解压与状态。"""

    if service_id not in manager.services:
        try:
            manager.create({"service_id": service_id, "name": "crack-v3", "base_image": "img", "host_port": 8000, "start_cmd": "x"})
        except agent.TaskError as exc:
            assert exc.status == 501
            manager.services[service_id] = {
                "service_id": service_id, "spec": {"name": "crack-v3"}, "status": "pending",
                "error": None, "container_id": None, "created_at": 0, "started_at": None, "stopped_at": None,
            }
            manager.workspace(service_id).mkdir(parents=True, exist_ok=True)


def _zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_create_validates_spec(manager) -> None:
    for bad, code in [
        ({"service_id": "bad name"}, 400),
        ({}, 400),
        ({"service_id": "s2", "name": "ok", "base_image": "a;b", "host_port": 1, "start_cmd": "x"}, 400),
        ({"service_id": "s3", "name": "ok", "base_image": "img", "host_port": 0, "start_cmd": "x"}, 400),
        ({"service_id": "s4", "name": "ok", "base_image": "img", "host_port": 1, "start_cmd": "x", "gpu_device": "gpu0"}, 400),
        ({"service_id": "s5", "name": "ok", "base_image": "img", "host_port": 1, "start_cmd": "x", "restart_policy": "always!"}, 400),
    ]:
        with pytest.raises(agent.TaskError) as excinfo:
            manager.create(bad)
        assert excinfo.value.status == code, bad


def test_receive_package_extracts_and_blocks_traversal(manager, tmp_path: Path) -> None:
    _ensure_pending(manager)
    result = manager.receive_package("s1", _zip_bytes({"common_service_onnx/models/tag/pipeline.json": "{}", "app.py": "print('hi')"}))
    assert result["status"] == "ready"
    assert (manager.root / "s1" / "deploy" / "common_service_onnx" / "models" / "tag" / "pipeline.json").is_file()

    # ready 状态允许覆盖重传
    assert manager.receive_package("s1", _zip_bytes({"app.py": "print('v2')"}))["status"] == "ready"

    # 路径穿越被拒,状态落 failed
    with pytest.raises(agent.TaskError) as excinfo:
        manager.receive_package("s1", _zip_bytes({"../evil.txt": "x"}))
    assert excinfo.value.status == 400
    assert manager.status("s1")["status"] == "failed"


def test_load_existing_recovers_state(tmp_path: Path) -> None:
    root = tmp_path / "svc"
    first = agent.ServiceManager(root)
    _ensure_pending(first)
    # 手工落一个 deploying 中断的状态文件
    record = first.services["s1"]
    record["status"] = "deploying"
    first._persist("s1")

    second = agent.ServiceManager(root)
    second.load_existing()
    assert second.status("s1")["status"] == "failed"


def test_build_workspace_structure(tmp_path: Path) -> None:
    from app.algorithm_deploy.templates import build_workspace, class_name_for, remove_workspace, sanitize_tag

    assert sanitize_tag("Tower-Crack v3") == "ywa_tower_crack_v3"
    assert sanitize_tag("") == "ywa_model"
    assert class_name_for("ywa_crack_detect") == "YwaCrackDetect"

    source_root = tmp_path / "source"
    (source_root / "common_service_onnx" / "core").mkdir(parents=True)
    (source_root / "common_service_onnx" / "core" / "abstract_inference.py").write_text("class AbstractModelInferencer: pass\n", encoding="utf-8")
    (source_root / "common_service_onnx" / "__pycache__").mkdir(parents=True)
    (source_root / "common_service_onnx" / "__pycache__" / "junk.pyc").write_bytes(b"x")
    (source_root / "common_service_onnx" / "inferencer_mapping.json").write_text("{}", encoding="utf-8")
    model_src = tmp_path / "model.onnx"
    model_src.write_bytes(b"onnx-bytes")

    tag = sanitize_tag("yolo11n-crack")
    workspace = build_workspace(tmp_path / "deploy", source_root, tag, model_src, "onnx", ["裂缝", "锈蚀"], 0.25, 0.5, 1, 640)

    model_dir = workspace / "models" / tag
    assert (model_dir / "model.onnx").read_bytes() == b"onnx-bytes"
    inferencer_src = (model_dir / f"{tag}_inferencer.py").read_text(encoding="utf-8")
    assert "裂缝" in inferencer_src
    compile(inferencer_src, "inferencer.py", "exec")
    compile((model_dir / f"{tag}_response_builder.py").read_text(encoding="utf-8"), "builder.py", "exec")
    pipeline = json.loads((model_dir / "pipeline.json").read_text(encoding="utf-8"))
    entry = pipeline["inferencers"][0]
    assert entry["inference_class"] == class_name_for(tag)
    assert entry["models"][0]["classes"] == ["裂缝", "锈蚀"]
    assert entry["models"][0]["new_shape"] == [640, 640]
    mapping = json.loads((workspace / "inferencer_mapping.json").read_text(encoding="utf-8"))
    assert mapping[tag] == f"{tag}_pipeline"
    assert not (workspace / "__pycache__").exists()
    assert (tmp_path / "deploy" / "logs").is_dir()

    remove_workspace(tmp_path / "deploy")
    assert not (tmp_path / "deploy").exists()


def test_build_workspace_om_entry(tmp_path: Path) -> None:
    from app.algorithm_deploy.templates import build_workspace

    source_root = tmp_path / "source"
    (source_root / "common_service_onnx").mkdir(parents=True)
    (source_root / "common_service_onnx" / "inferencer_mapping.json").write_text("{}", encoding="utf-8")
    model_src = tmp_path / "model.om"
    model_src.write_bytes(b"om-bytes")
    workspace = build_workspace(tmp_path / "deploy", source_root, "ywa_om_model", model_src, "om", ["a"], 0.25, 0.5, 1, 640)
    entry = json.loads((workspace / "models" / "ywa_om_model" / "pipeline.json").read_text(encoding="utf-8"))["inferencers"][0]["models"][0]
    assert entry["om_path"] == "model.om"
    assert entry["path"] == "model.om"


def test_build_workspace_autoseeds_missing_source(tmp_path: Path) -> None:
    """源码目录缺 common_service_onnx 时,从仓库内置基线自动播种再组包(不报错)。"""
    from app.algorithm_deploy.templates import build_workspace, ensure_service_source, resolve_service_source

    # 内置基线本身可用:主入口与注册表存在
    bundled = resolve_service_source(None)
    assert (bundled / "common_service_onnx" / "main.py").is_file()
    assert (bundled / "common_service_onnx" / "inferencer_mapping.json").is_file()

    # 未配置源码目录(None):直接用内置基线
    assert ensure_service_source(None) == bundled / "common_service_onnx"

    # 配置了目录但缺 common_service_onnx:自动播种后可正常组包
    empty_root = tmp_path / "configured"
    empty_root.mkdir()
    source = ensure_service_source(empty_root)
    assert (source / "main.py").is_file()
    assert (source / "core" / "abstract_inference.py").is_file()

    model_src = tmp_path / "m.onnx"
    model_src.write_bytes(b"onnx-bytes")
    workspace = build_workspace(tmp_path / "deploy", empty_root, "tag", model_src, "onnx", ["a"], 0.25, 0.5, 1, 640)
    assert (workspace / "models" / "tag" / "pipeline.json").is_file()
    assert (workspace / "main.py").is_file()


def test_build_workspace_broken_install_still_errors(tmp_path: Path, monkeypatch) -> None:
    """内置基线缺失(安装损坏)时保留明确报错。"""
    import app.algorithm_deploy.templates as templates
    from app.algorithm_deploy.templates import build_workspace
    from app.core.errors import ValidationError

    monkeypatch.setattr(templates, "_BUNDLED_SERVICE_DIR", tmp_path / "missing")
    with pytest.raises(ValidationError) as excinfo:
        build_workspace(tmp_path / "deploy", tmp_path / "empty", "tag", tmp_path / "m.onnx", "onnx", ["a"], 0.25, 0.5, 1, 640)
    assert excinfo.value.error_code == "algorithm_serving_code_missing"


def _run_deploy_capture(monkeypatch, manager, service_id: str) -> list[list[str]]:
    """直接驱动 _deploy 并捕获全部 docker 命令(docker 不可用环境也可测)。"""

    import subprocess

    commands: list[list[str]] = []

    def fake_docker(args, timeout=None):  # noqa: ANN001, ANN202
        commands.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout="container-id-123\n", stderr="")

    monkeypatch.setattr(manager, "_docker", fake_docker)
    monkeypatch.setattr(manager, "_container_state_by_name", lambda name: None)
    monkeypatch.setattr(manager, "_image_present", lambda image: True)
    monkeypatch.setattr(manager, "_wait_healthy", lambda host, port, timeout: True)
    manager._deploy(service_id)
    return commands


def _ready_service(manager, service_id: str, gpu_device) -> None:
    """注入 ready 状态的服务记录(绕开 docker 依赖)。"""

    manager.services[service_id] = {
        "service_id": service_id,
        "spec": {"name": f"c-{service_id}", "base_image": "img", "host_port": 8000, "container_port": 8000,
                 "start_cmd": "x", "restart_policy": "no", "gpu_device": gpu_device, "env": {}, "health_timeout_s": 5},
        "status": "ready", "error": None, "container_id": None, "created_at": 0, "started_at": None, "stopped_at": None,
    }
    manager.workspace(service_id).mkdir(parents=True, exist_ok=True)


def test_deploy_gpu_device_defaults_to_all(monkeypatch, manager, tmp_path: Path) -> None:
    """gpu_device 空/未配置 = --gpus all(等效 compose 的 nvidia + count: all)。"""

    for gpu in (None, ""):
        _ready_service(manager, "g-all", gpu)
        commands = _run_deploy_capture(monkeypatch, manager, "g-all")
        run = next(c for c in commands if c[:1] == ["run"])
        assert ["--gpus", "all"] in _pairs(run)


def test_deploy_gpu_device_specific_and_none(monkeypatch, manager) -> None:
    """指定卡号 → device 列表;none → 完全不挂(纯 CPU/昇腾节点)。"""

    _ready_service(manager, "g-idx", "0,1")
    commands = _run_deploy_capture(monkeypatch, manager, "g-idx")
    run = next(c for c in commands if c[:1] == ["run"])
    assert ["--gpus", "device=0,1"] in _pairs(run)

    _ready_service(manager, "g-none", "none")
    commands = _run_deploy_capture(monkeypatch, manager, "g-none")
    run = next(c for c in commands if c[:1] == ["run"])
    assert "--gpus" not in run


def test_create_accepts_gpu_none(manager) -> None:
    """校验器接受 none(显式不挂 GPU)。"""

    try:
        manager.create({"service_id": "s-none", "name": "ok", "base_image": "img", "host_port": 8000, "start_cmd": "x", "gpu_device": "none"})
    except agent.TaskError as exc:
        assert exc.status == 501  # 无 docker 环境在能力探测处 501,但 gpu 校验已通过
    else:
        assert manager.services["s-none"]["spec"]["gpu_device"] == "none"


def _pairs(command: list[str]) -> list[list[str]]:
    return [command[i:i + 2] for i in range(len(command) - 1)]


def test_deploy_network_mode_uses_macvlan(monkeypatch, manager) -> None:
    """network 模式:--network 替代 -p;健康探测容器IP:容器端口;上报容器 IP。"""

    import subprocess

    commands: list[list[str]] = []
    health_probes: list[tuple[str, int]] = []

    def fake_docker(args, timeout=None):  # noqa: ANN001, ANN202
        commands.append(list(args))
        if args[:1] == ["inspect"]:
            return subprocess.CompletedProcess(args, 0, stdout="10.20.30.40\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="container-id-123\n", stderr="")

    monkeypatch.setattr(manager, "_docker", fake_docker)
    monkeypatch.setattr(manager, "_container_state_by_name", lambda name: None)
    monkeypatch.setattr(manager, "_image_present", lambda image: True)
    monkeypatch.setattr(manager, "_wait_healthy", lambda host, port, timeout: health_probes.append((host, port)) or True)
    _ready_service(manager, "g-net", None)
    manager.services["g-net"]["spec"]["network"] = "ywa-lan"
    manager.services["g-net"]["spec"]["container_port"] = 20012
    manager._deploy("g-net")

    run = next(c for c in commands if c[:1] == ["run"])
    assert "--network" in run and run[run.index("--network") + 1] == "ywa-lan"
    assert "-p" not in run
    inspect = next(c for c in commands if c[:1] == ["inspect"])
    assert inspect[:3] == ["inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"]
    assert health_probes == [("10.20.30.40", 20012)]
    assert manager.services["g-net"]["container_ip"] == "10.20.30.40"
    assert manager.services["g-net"]["status"] == "running"


def test_create_rejects_bad_network_name(manager) -> None:
    with pytest.raises(agent.TaskError) as excinfo:
        manager.create({"service_id": "s-badnet", "name": "ok", "base_image": "img", "host_port": 8000, "start_cmd": "x", "network": "bad name!"})
    assert excinfo.value.status == 400
