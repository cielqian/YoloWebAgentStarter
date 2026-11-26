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
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.algorithm_deploy import remote_client
from app.algorithm_deploy.templates import build_workspace, ensure_service_source, remove_workspace, sanitize_tag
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
    """部署组包的类别表(仅 inferencer 模板的默认映射,非测试比对依据):

    - 模型自带(历史手动上传,存 metrics_json.classes)优先;
    - 否则若关联训练数据集,取其类别库;
    - 都没有则返回空列表——inferencer 模板对越界 index 已容错(输出 str(index)),
      端到端比对的类别权威来源是测试数据集的标注,与服务内部映射无关。
    """

    embedded = (model.metrics_json or {}).get("classes")
    if isinstance(embedded, list) and embedded:
        return [str(item) for item in embedded]
    if model.dataset_id:
        rows = list(
            session.scalars(
                select(ClassLabel).where(ClassLabel.dataset_id == model.dataset_id).order_by(ClassLabel.class_index)
            )
        )
        if rows:
            return [item.name for item in rows]
    return []


def _allocate_port(session: Session, settings: Settings, node: dict[str, Any], requested: int | None, exclude: set[int] | None = None) -> int:
    """端口分配:显式指定则校验空闲;否则在配置范围内找空闲(平台已用 + agent 已用 + 排除重试撞过的)。"""

    used_by_platform = set(
        session.scalars(select(AlgorithmService.port).where(AlgorithmService.status.in_(("creating", "starting", "running"))))
    )
    try:
        agent_services = remote_client._call(node, "GET", "/services", timeout=remote_client._POLL_TIMEOUT).get("services") or []
    except ValidationError:
        agent_services = []
    used_by_agent = {int((item.get("spec") or {}).get("host_port") or 0) for item in agent_services}
    used = {port for port in (*used_by_platform, *used_by_agent, *(exclude or set())) if port}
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


# agent 侧 docker 绑定端口失败的报错特征(平台/agent 已用列表之外的真实占用)
_PORT_CONFLICT_MARKERS = ("port is already allocated", "port is already in use", "address already in use")


def _is_port_conflict(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _PORT_CONFLICT_MARKERS)


# 容器端口默认值:goldwind runtime 服务监听 20012(SERVER_PORT 环境变量可覆盖)
_DEFAULT_CONTAINER_PORT = 20012


def _deploy_config_defaults(deploy_config: dict, model: ModelVersion, port: int) -> dict:
    config = dict(deploy_config or {})
    config.setdefault("base_image", "")
    config.setdefault("container_name", "")
    config.setdefault("container_port", _DEFAULT_CONTAINER_PORT)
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


def _package_workspace(workspace_root: Path, archive: Path) -> None:
    """部署包结构 = agent 解压根(即容器 /workspace 挂载内容)。

    common_service_onnx 的「内容」平铺在包根:launcher.py 位于 /workspace/launcher.py,
    与 goldwind runtime 镜像 ENTRYPOINT(python3 /workspace/launcher.py)对齐;
    另放 logs/.keep 使解压出 logs/ 目录,agent 会附加挂载 /logs(与 /workspace/logs 同源)。
    """

    source_root = workspace_root / "common_service_onnx"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source_root.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(source_root))
        bundle.writestr("logs/.keep", "")


_LOG_MAX_CHARS = 60_000


def _append_deploy_log(session_factory: sessionmaker[Session], service_id: str, message: str) -> None:
    """追加一行平台侧部署日志(组包/上传/启动/异常);超长时保留最近内容。"""

    line = f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] {message}"
    with session_factory() as session:
        service = session.get(AlgorithmService, service_id)
        if service is None:
            return
        merged = f"{(service.deploy_log or '').rstrip()}\n{line}".strip()
        if len(merged) > _LOG_MAX_CHARS:
            merged = f"(…历史日志已截断…)\n{merged[-_LOG_MAX_CHARS:]}"
        service.deploy_log = merged
        session.commit()


def deploy_logs(session: Session, service_id: str) -> str:
    """平台侧部署日志全文(与 agent 容器日志分开)。"""

    return get_service(session, service_id).deploy_log or ""


# 这些字段变化必须重新部署(容器参数);调用/解析配置运行时直读 DB,改了即时生效无需重建
_DEPLOY_INFRA_KEYS = ("base_image", "container_name", "container_port", "start_cmd", "model_target_dir", "health_timeout_s", "restart_policy", "gpu_device", "env")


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
        # 源码目录缺失时从仓库内置基线自动播种(未配置 YWA_ALGO_DEPLOY_SOURCE_DIR 则直接用内置基线)
        ensure_service_source(settings.algorithm_deploy_source_dir)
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

    _append_deploy_log(session_factory, service_id, (
        f"开始部署:模型={model.name} {model.version}({model.format.upper()})"
        f" 节点={node.get('name')} 镜像={config['base_image']}"
        f" 宿主端口={resolved_port} 容器名={config['container_name']}"
    ))
    threading.Thread(target=_deploy_job, args=(session_factory, storage, settings, service_id), daemon=True, name=f"algo-deploy-{service_id}").start()

    with session_factory() as session:
        return get_service(session, service_id)


def update_service(
    session_factory: sessionmaker[Session],
    storage: Storage,
    settings: Settings,
    service_id: str,
    *,
    name: str | None = None,
    model_id: str | None = None,
    node_id: str | None = None,
    request_config: dict | None = None,
    parse_config: dict | None = None,
    deploy_config: dict | None = None,
    port: int | None = None,
) -> AlgorithmService:
    """编辑服务配置;容器参数(model/节点/镜像/端口等)变化时自动重新部署。

    仅调用与解析配置变化时只落库——这两类配置运行时直读 DB,无需重建容器。
    """

    redeploy = False
    with session_factory() as session:
        service = get_service(session, service_id)
        if service.status in ("creating", "starting", "deleting"):
            raise ConflictError("algorithm_service_busy", "服务正在部署或删除中,请稍后再编辑。")
        if name is not None and name != service.name:
            duplicate = session.scalar(select(AlgorithmService).where(AlgorithmService.name == name, AlgorithmService.id != service_id))
            if duplicate is not None:
                raise ConflictError("algorithm_service_name_exists", "同名算法服务已存在。")
            service.name = name
        if model_id is not None and model_id != service.model_id:
            model = session.get(ModelVersion, model_id)
            if model is None:
                raise NotFoundError("model_not_found", "Model was not found.")
            if model.format not in ("onnx", "om"):
                raise ValidationError("model_format_unsupported", "部署要求 ONNX 或 OM 格式;请先导出/转换。")
            service.model_id = model_id
        if node_id is not None and node_id != service.node_id:
            node = find_node(settings, node_id)
            check_node_services(node)
            service.node_id = node_id
            service.host = _node_host(node)
            service.port = _allocate_port(session, settings, node, None)  # 换节点必须重新分配端口
            redeploy = True
        if request_config is not None:
            # 局部更新:只覆盖请求里出现的键,未带的保留原值
            service.request_config = {**(service.request_config or {}), **request_config}
        if parse_config is not None:
            service.parse_config = {**(service.parse_config or {}), **parse_config}
        if deploy_config is not None:
            old = dict(service.deploy_config or {})
            patch = dict(deploy_config)
            infra_changed = False
            if port is not None:
                if int(port) != int(service.port or 0):
                    service.port = _allocate_port(session, settings, find_node(settings, service.node_id), int(port))
                    infra_changed = True
                patch["host_port"] = service.port
            else:
                patch.pop("host_port", None)  # 未指定端口:沿用已分配端口
            new = {**old, **patch}
            infra_changed = infra_changed or any(
                key in patch and (old.get(key) or None) != (patch.get(key) or None) for key in _DEPLOY_INFRA_KEYS
            )
            if infra_changed:
                ensure_service_source(settings.algorithm_deploy_source_dir)
                if not str(new.get("base_image") or "").strip():
                    raise ValidationError("algorithm_deploy_base_image_denied", "必须指定基础镜像。")
                if settings.algorithm_deploy_base_images and new["base_image"] not in settings.algorithm_deploy_base_images:
                    raise ValidationError("algorithm_deploy_base_image_denied", f"镜像 {new['base_image']} 不在白名单内。")
            service.deploy_config = new
            redeploy = redeploy or infra_changed
        elif port is not None and int(port) != int(service.port or 0):
            service.port = _allocate_port(session, settings, find_node(settings, service.node_id), int(port))
            service.deploy_config = {**service.deploy_config, "host_port": service.port}
            redeploy = True
        if redeploy:
            service.status = "creating"
            service.last_health_error = None
        session.commit()
        session.refresh(service)

    if redeploy:
        _append_deploy_log(session_factory, service_id, f"===== 配置变更,重新部署 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")
        threading.Thread(target=_redeploy_job, args=(session_factory, storage, settings, service_id), daemon=True, name=f"algo-redeploy-{service_id}").start()
    with session_factory() as session:
        return get_service(session, service_id)


def _redeploy_job(session_factory: sessionmaker[Session], storage: Storage, settings: Settings, service_id: str) -> None:
    """重新部署:先尽力清掉节点上的旧容器,再走完整部署管线。"""

    try:
        with session_factory() as session:
            node = find_node(settings, get_service(session, service_id).node_id)
        remote_client.delete_service(node, f"svc_{service_id}")
        _append_deploy_log(session_factory, service_id, "旧容器已清理")
    except Exception as exc:  # noqa: BLE001 - 旧容器可能不存在,不影响重部署
        _append_deploy_log(session_factory, service_id, f"旧容器清理跳过:{exc.__class__.__name__}")
    _deploy_job(session_factory, storage, settings, service_id)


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
    last_stage = ""
    try:
        with session_factory() as session:
            service = get_service(session, service_id)
            model = session.get(ModelVersion, service.model_id)
            node = find_node(settings, service.node_id)
            host_port = int(service.port or 0)
            classes = _model_classes(session, model)
            tag = sanitize_tag(f"{model.name}-{service.id[-8:]}")
            config = service.deploy_config
            last_stage = "组包"
            build_workspace(
                _service_workspace(storage, service_id),
                settings.algorithm_deploy_source_dir,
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
        _append_deploy_log(session_factory, service_id, f"部署包组包完成 tag={tag} 模型目录={config.get('model_target_dir') or f'models/{tag}'}")
        update(status="starting")

        # 部署包:common_service_onnx 内容平铺在包根(agent 解压根即容器 /workspace)
        archive = workspace_root / "package.zip"
        _package_workspace(workspace_root, archive)
        _append_deploy_log(session_factory, service_id, f"部署包打包完成({archive.stat().st_size // 1024} KB),上传至节点 {node.get('name')}")

        last_stage = "创建容器"
        # 真实端口占用(平台/agent 已用列表之外的进程)在 agent 绑定端口时才暴露:
        # 自动换下一个空闲端口重试,最多 3 次,每次换端口记入部署日志
        spec = {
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
        }
        tried_ports = {host_port}
        for attempt in range(4):
            try:
                remote_client.create_service(node, spec)
                last_stage = "上传部署包"
                remote_client.upload_workspace(node, f"svc_{service_id}", archive)
                last_stage = "启动容器"
                remote_client.start_service(node, f"svc_{service_id}")
                break
            except ValidationError as exc:
                if attempt >= 3 or not _is_port_conflict(str(exc)):
                    raise
                with session_factory() as session:
                    service = session.get(AlgorithmService, service_id)
                    if service is None:
                        raise
                    new_port = _allocate_port(session, settings, node, None, exclude=tried_ports)
                    service.port = new_port
                    service.deploy_config = {**(service.deploy_config or {}), "host_port": new_port}
                    session.commit()
                _append_deploy_log(session_factory, service_id, f"端口 {host_port} 被占用,自动改用 {new_port} 重试({attempt + 1}/3)")
                host_port = new_port
                spec["host_port"] = new_port
                tried_ports.add(new_port)
                try:
                    remote_client.delete_service(node, f"svc_{service_id}")  # 上次可能留下半创建容器
                except Exception:  # noqa: BLE001 - 容器不存在时忽略
                    pass
        _append_deploy_log(session_factory, service_id, f"容器已启动,等待健康探测(超时 {config['health_timeout_s']}s,镜像拉取/启动异常见容器日志)")
        # 轮询 agent 直到终态(健康探测在 agent 侧完成)
        deadline = time.monotonic() + max(60, int(config["health_timeout_s"]) + 60)
        final = "failed"
        error = "部署状态轮询超时。"
        seen_stage = ""
        while time.monotonic() < deadline:
            status_payload = remote_client.service_status(node, f"svc_{service_id}")
            remote_status = str(status_payload.get("status") or "")
            if remote_status and remote_status != seen_stage:
                seen_stage = remote_status
                detail = f"({status_payload.get('error')})" if status_payload.get("error") else ""
                _append_deploy_log(session_factory, service_id, f"健康探测:agent 状态 {remote_status}{detail}")
            if status_payload.get("status") == "running":
                final, error = "running", None
                break
            if status_payload.get("status") == "failed":
                final, error = "failed", status_payload.get("error") or "agent 侧部署失败。"
                break
            time.sleep(3)
        update(status=final, last_health_at=utc_now(), last_health_error=error)
        if final == "running":
            _append_deploy_log(session_factory, service_id, f"部署完成,服务已运行:http://{_node_host(node)}:{host_port}")
        else:
            _append_deploy_log(session_factory, service_id, f"部署失败:{error}")
    except Exception as exc:  # noqa: BLE001 - 失败必须落到状态
        logger.warning("算法服务 %s 部署失败:%s", service_id, exc)
        update(status="failed", last_health_error=str(exc)[:800])
        _append_deploy_log(session_factory, service_id, f"部署失败({last_stage or '准备'}阶段):{exc}")
        _append_deploy_log(session_factory, service_id, traceback.format_exc().strip()[-1500:])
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
