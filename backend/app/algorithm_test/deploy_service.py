"""算法服务的平台侧编排:模型 → 部署包 → compute-agent 容器,以及生命周期代理。

数据落在 algorithm_services 表(P1 迁移 0040 已建);对节点的所有交互走
algorithm_deploy.remote_client,部署包组装用 algorithm_deploy.templates。
状态机:creating → starting → running / stopped / failed;部署在后台线程执行,
每次查询会从 agent 拉取真实状态做惰性同步(节点离线时保留库内状态)。
"""

from __future__ import annotations

import logging
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.algorithm_deploy import remote_client
from app.algorithm_deploy.templates import build_workspace, remove_workspace, sanitize_tag
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import AlgorithmService, ClassLabel, ModelVersion
from app.core.storage import Storage
from app.core.time import utc_now
from app.settings.service import SettingsService
from app.training.runtime.remote_nodes import RemoteNodeUnavailable, fetch_node_snapshot

logger = logging.getLogger("ywa")


def get_service(session: Session, service_id: str) -> AlgorithmService:
    service = session.get(AlgorithmService, service_id)
    if service is None:
        raise NotFoundError("algorithm_service_not_found", "Algorithm service was not found.")
    return service


def find_node(settings: Settings, node_id: str) -> dict[str, Any]:
    """算法服务部署节点:独立的「Agent 配置-算法服务节点」列表(settings.json algorithm_deploy_nodes)。"""

    node = next((item for item in SettingsService(settings).list_deploy_nodes() if item.get("id") == node_id), None)
    if node is None:
        raise NotFoundError("deploy_node_not_found", "Target agent node was not found.")
    return node


def check_node_services(node: dict[str, Any]) -> dict[str, Any]:
    """/health 检查 services_supported;返回 health payload。"""

    base = str(node.get("url") or "").rstrip("/")
    headers = {"X-Agent-Token": node["token"]} if str(node.get("token") or "").strip() else {}
    try:
        with httpx.Client(timeout=8.0) as client:
            response = client.get(f"{base}/health", headers=headers)
        if response.status_code != 200:
            raise RemoteNodeUnavailable(f"agent /health returned HTTP {response.status_code}")
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RemoteNodeUnavailable(f"节点不可达或 /health 异常: {exc.__class__.__name__}") from exc
    if not payload.get("services_supported"):
        raise ValidationError("algorithm_deploy_unsupported", "该节点 agent 版本过旧,不支持算法服务部署(需 v0.5.0+)。")
    return payload


def _model_classes(session: Session, model: ModelVersion) -> list[str]:
    """部署组包的类别表:优先模型自带的类别(本地上传时手动输入,存 metrics_json.classes,
    顺序即训练时的 class index);否则回退模型关联数据集的类别库。"""

    embedded = (model.metrics_json or {}).get("classes")
    if isinstance(embedded, list) and embedded:
        return [str(item) for item in embedded]
    if not model.dataset_id:
        raise ValidationError("algorithm_deploy_classes_missing", "模型未关联数据集,也未携带类别表(本地上传时请填写类别列表)。")
    rows = list(
        session.scalars(
            select(ClassLabel).where(ClassLabel.dataset_id == model.dataset_id).order_by(ClassLabel.class_index)
        )
    )
    if not rows:
        raise ValidationError("algorithm_deploy_classes_missing", "模型关联的数据集没有类别。")
    return [item.name for item in rows]


def _allocate_port(session: Session, settings: Settings, node: dict[str, Any], requested: int | None) -> int:
    """端口分配:显式指定则校验空闲;否则在配置范围内找空闲(平台已用 + agent 已用)。"""

    used_by_platform = set(
        session.scalars(select(AlgorithmService.port).where(AlgorithmService.status.in_(("creating", "starting", "running"))))
    )
    try:
        agent_services = remote_client._call(node, "GET", "/services", timeout=remote_client._POLL_TIMEOUT).get("services") or []
    except ValidationError:
        agent_services = []
    used_by_agent = {int((item.get("spec") or {}).get("host_port") or 0) for item in agent_services}
    used = {port for port in (*used_by_platform, *used_by_agent) if port}
    if requested is not None:
        if not settings.algorithm_deploy_port_min <= requested <= settings.algorithm_deploy_port_max:
            raise ValidationError(
                "algorithm_deploy_port_out_of_range",
                f"端口必须在 {settings.algorithm_deploy_port_min}-{settings.algorithm_deploy_port_max} 范围内。",
            )
        if requested in used:
            raise ConflictError("algorithm_deploy_port_taken", f"端口 {requested} 已被占用。")
        return requested
    for port in range(settings.algorithm_deploy_port_min, settings.algorithm_deploy_port_max + 1):
        if port not in used:
            return port
    raise ValidationError("algorithm_deploy_port_exhausted", "端口范围内没有空闲端口。")


def _deploy_config_defaults(deploy_config: dict, model: ModelVersion, port: int) -> dict:
    config = dict(deploy_config or {})
    config.setdefault("base_image", "")
    config.setdefault("container_name", "")
    config.setdefault("container_port", port)
    config.setdefault("start_cmd", "")
    config.setdefault("model_target_dir", "")
    config.setdefault("health_timeout_s", 120)
    config.setdefault("restart_policy", "no")
    config.setdefault("gpu_device", None)
    config.setdefault("response_mode", "sync")
    config.setdefault("task_type_map", {})
    return config


def precheck(session: Session, settings: Settings, model_id: str, node_id: str, base_image: str, port: int | None) -> dict[str, Any]:
    """创建前的启动预检:模型格式/节点能力/镜像白名单/端口,返回预检结果。"""

    checks: dict[str, Any] = {"ok": True, "issues": []}
    model = session.get(ModelVersion, model_id)
    if model is None:
        checks["ok"] = False
        checks["issues"].append({"code": "model_not_found", "message": "模型不存在。"})
        return checks
    if model.format not in ("onnx", "om"):
        checks["ok"] = False
        checks["issues"].append({
            "code": "model_format_unsupported",
            "message": f"部署要求 ONNX 或 OM 格式,当前为 {model.format.upper()};请先在模型页导出 ONNX 或转换 OM。",
        })
    if settings.algorithm_deploy_base_images and base_image not in settings.algorithm_deploy_base_images:
        checks["ok"] = False
        checks["issues"].append({"code": "base_image_denied", "message": f"镜像 {base_image} 不在白名单内。"})
    try:
        node = find_node(settings, node_id)
    except NotFoundError:
        checks["ok"] = False
        checks["issues"].append({"code": "node_not_found", "message": "目标节点不存在。"})
        return checks
    try:
        check_node_services(node)
    except (RemoteNodeUnavailable, ValidationError) as exc:
        checks["ok"] = False
        checks["issues"].append({"code": "node_unavailable", "message": str(exc)})
        return checks
    if checks["ok"]:
        try:
            checks["port"] = _allocate_port(session, settings, node, port)
        except (ValidationError, ConflictError) as exc:
            checks["ok"] = False
            checks["issues"].append({"code": getattr(exc, "error_code", "port_error"), "message": str(exc)})
    checks["model"] = {"id": model.id, "name": model.name, "version": model.version, "format": model.format}
    return checks


def _service_workspace(storage: Storage, service_id: str) -> Path:
    directory = storage.data_dir / "algorithm-deploy" / service_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _node_host(node: dict[str, Any]) -> str | None:
    from urllib.parse import urlparse

    parsed = urlparse(str(node.get("url") or ""))
    return parsed.hostname


def _zip_workspace(workspace_parent: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(workspace_parent.rglob("*")):
            if path.is_file() and path != archive:
                bundle.write(path, path.relative_to(workspace_parent))


def create_service(
    session_factory: sessionmaker[Session],
    storage: Storage,
    settings: Settings,
    *,
    name: str,
    model_id: str,
    node_id: str,
    request_config: dict,
    parse_config: dict,
    deploy_config: dict,
    port: int | None,
) -> AlgorithmService:
    """校验并落库 creating 记录,后台线程执行部署;返回创建后的服务。"""

    with session_factory() as session:
        duplicate = session.scalar(select(AlgorithmService).where(AlgorithmService.name == name))
        if duplicate is not None:
            raise ConflictError("algorithm_service_name_exists", "同名算法服务已存在。")
        model = session.get(ModelVersion, model_id)
        if model is None:
            raise NotFoundError("model_not_found", "Model was not found.")
        if model.format not in ("onnx", "om"):
            raise ValidationError("model_format_unsupported", "部署要求 ONNX 或 OM 格式;请先导出/转换。")
        if not settings.algorithm_deploy_source_dir or not (Path(settings.algorithm_deploy_source_dir) / "common_service_onnx").is_dir():
            raise ValidationError(
                "algorithm_serving_code_missing",
                "未配置算法服务源码目录(YWA_ALGO_DEPLOY_SOURCE_DIR,需包含 common_service_onnx/)。",
            )
        node = find_node(settings, node_id)
        check_node_services(node)
        resolved_port = _allocate_port(session, settings, node, port)
        config = _deploy_config_defaults(deploy_config, model, resolved_port)
        if not config["base_image"]:
            raise ValidationError("algorithm_deploy_base_image_denied", "必须指定基础镜像。")
        if settings.algorithm_deploy_base_images and config["base_image"] not in settings.algorithm_deploy_base_images:
            raise ValidationError("algorithm_deploy_base_image_denied", f"镜像 {config['base_image']} 不在白名单内。")
        if not config["container_name"]:
            config["container_name"] = f"ywa-{new_id('svc')[:12]}"
        service = AlgorithmService(
            id=new_id("asvc"),
            name=name,
            model_id=model.id,
            node_id=node_id,
            host=_node_host(node),
            port=resolved_port,
            status="creating",
            request_config=request_config,
            parse_config=parse_config,
            deploy_config=config,
        )
        session.add(service)
        session.commit()
        session.refresh(service)
        service_id = service.id

    threading.Thread(target=_deploy_job, args=(session_factory, storage, settings, service_id), daemon=True, name=f"algo-deploy-{service_id}").start()

    with session_factory() as session:
        return get_service(session, service_id)


def _deploy_job(session_factory: sessionmaker[Session], storage: Storage, settings: Settings, service_id: str) -> None:
    def update(**fields: Any) -> None:
        with session_factory() as session:
            service = session.get(AlgorithmService, service_id)
            if service is None:
                return
            for key, value in fields.items():
                setattr(service, key, value)
            session.commit()

    workspace_root = _service_workspace(storage, service_id)
    try:
        with session_factory() as session:
            service = get_service(session, service_id)
            model = session.get(ModelVersion, service.model_id)
            node = find_node(settings, service.node_id)
            host_port = int(service.port or 0)
            classes = _model_classes(session, model)
            tag = sanitize_tag(f"{model.name}-{service.id[-8:]}")
            config = service.deploy_config
            build_workspace(
                _service_workspace(storage, service_id),
                Path(settings.algorithm_deploy_source_dir or ""),
                tag,
                Path(model.model_path),
                model.format,
                classes,
                conf_threshold=0.25,
                iou_threshold=0.5,
                sessions=1,
                img_size=640,
                model_rel_dir=str(config.get("model_target_dir") or ""),
            )
        update(status="starting")

        # 部署包:workspace 目录(common_service_onnx/ + logs/)整体 zip
        archive = workspace_root / "package.zip"
        _zip_workspace(workspace_root, archive)

        remote_client.create_service(node, {
            "service_id": f"svc_{service_id}",
            "name": config["container_name"],
            "base_image": config["base_image"],
            "host_port": host_port,
            "container_port": config["container_port"],
            "start_cmd": config["start_cmd"],
            "gpu_device": config.get("gpu_device"),
            "restart_policy": config["restart_policy"],
            "env": config.get("env") or {},
            "health_timeout_s": config["health_timeout_s"],
        })
        remote_client.upload_workspace(node, f"svc_{service_id}", archive)
        remote_client.start_service(node, f"svc_{service_id}")
        # 轮询 agent 直到终态(健康探测在 agent 侧完成)
        deadline = time.monotonic() + max(60, int(config["health_timeout_s"]) + 60)
        final = "failed"
        error = "部署状态轮询超时。"
        while time.monotonic() < deadline:
            status_payload = remote_client.service_status(node, f"svc_{service_id}")
            if status_payload.get("status") == "running":
                final, error = "running", None
                break
            if status_payload.get("status") == "failed":
                final, error = "failed", status_payload.get("error") or "agent 侧部署失败。"
                break
            time.sleep(3)
        update(status=final, last_health_at=utc_now(), last_health_error=error)
    except Exception as exc:  # noqa: BLE001 - 失败必须落到状态
        logger.warning("算法服务 %s 部署失败:%s", service_id, exc)
        update(status="failed", last_health_error=str(exc)[:800])
    finally:
        # 部署产物已上传 agent,本地暂存清掉
        remove_workspace(workspace_root / "common_service_onnx")
        (workspace_root / "package.zip").unlink(missing_ok=True)


def sync_service_status(session: Session, settings: Settings, service: AlgorithmService) -> AlgorithmService:
    """惰性同步:从 agent 拉真实状态(容器在跑而库说停了/反之),节点离线只记录错误。"""

    if service.status in ("creating", "deleting"):
        return service
    try:
        node = find_node(settings, service.node_id)
        payload = remote_client.service_status(node, f"svc_{service.id}")
    except (NotFoundError, ValidationError) as exc:
        service.last_health_at = utc_now()
        service.last_health_error = str(exc)[:400] if not isinstance(exc, NotFoundError) else "节点已被删除。"
        session.commit()
        return service
    service.last_health_at = utc_now()
    remote_status = str(payload.get("status") or "")
    terminal = ("running", "stopped", "failed")
    if remote_status in terminal and service.status != remote_status:
        service.status = remote_status
    # failed 的错误信息保留(agent 侧的 error 一并带过来),只有健康状态才清错误
    if remote_status == "failed":
        service.last_health_error = str(payload.get("error") or service.last_health_error or "")
    elif remote_status == "running":
        service.last_health_error = None
    session.commit()
    session.refresh(service)
    return service


def list_services(session: Session, settings: Settings) -> list[AlgorithmService]:
    services = list(session.scalars(select(AlgorithmService).order_by(AlgorithmService.created_at.desc())))
    for service in services:
        try:
            sync_service_status(session, settings, service)
        except Exception:  # noqa: BLE001 - 单个节点异常不影响整表
            continue
    return services


def start_service(session: Session, settings: Settings, service_id: str) -> AlgorithmService:
    service = get_service(session, service_id)
    node = find_node(settings, service.node_id)
    remote_client.start_service(node, f"svc_{service.id}")
    service.status = "starting"
    session.commit()
    session.refresh(service)
    return service


def stop_service(session: Session, settings: Settings, service_id: str) -> AlgorithmService:
    service = get_service(session, service_id)
    node = find_node(settings, service.node_id)
    remote_client.stop_service(node, f"svc_{service.id}")
    service.status = "stopped"
    session.commit()
    session.refresh(service)
    return service


def service_logs(session: Session, settings: Settings, service_id: str, tail: int = 400) -> str:
    service = get_service(session, service_id)
    node = find_node(settings, service.node_id)
    return remote_client.service_logs(node, f"svc_{service.id}", tail=tail)


def delete_service(session: Session, settings: Settings, storage: Storage, service_id: str) -> None:
    service = get_service(session, service_id)
    try:
        node = find_node(settings, service.node_id)
        remote_client.delete_service(node, f"svc_{service.id}")
    except (NotFoundError, ValidationError) as exc:
        logger.info("算法服务 %s 删除时节点不可达(%s),仅清理平台记录。", service_id, exc)
    session.delete(service)
    session.commit()
    remove_workspace(_service_workspace(storage, service_id))
