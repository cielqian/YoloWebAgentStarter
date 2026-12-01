"""算法服务的平台侧编排:算法服务名 → SVN 工程化代码 + FTP 模型 → 部署包 → compute-agent 容器。

部署管线(用户需求 2026-11):按服务配置的「算法服务名」,
1. 从 SVN 拉最新工程化代码 common_service_onnx(稀疏检出/增量更新,只含该算法的 models 子树);
2. 从 FTP ipp/suanfa_ipp/<算法服务名>/ 拉最新 .om/.onnx/.rknn 模型文件,
   覆盖写入工程 models/<算法服务名>/;
3. 打包上传 agent 启动容器(goldwind runtime 镜像 ENTRYPOINT = /workspace/launcher.py)。

数据落在 algorithm_services 表(P1 迁移 0040 已建;0044 起 model_id 仅旧数据保留,
新增 algo_name 列);对节点的所有交互走 algorithm_deploy.remote_client。
状态机:creating → starting → running / stopped / failed;部署在后台线程执行,
每次查询会从 agent 拉取真实状态做惰性同步(节点离线时保留库内状态)。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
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
from app.algorithm_deploy.templates import remove_workspace
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import AlgorithmService
from app.core.storage import Storage
from app.core.time import utc_now
from app.ftp.service import FtpService, join_ftp_path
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


def _validate_algo_name(value: str) -> str:
    """算法服务名:去空白;必须是目录名(SVN models/ 与 FTP ipp/suanfa_ipp/ 下的算法目录)。"""

    cleaned = (value or "").strip()
    if not cleaned:
        raise ValidationError("algorithm_name_missing", "必须填写算法服务名。")
    if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
        raise ValidationError("algorithm_name_invalid", "算法服务名不能包含路径分隔符。")
    return cleaned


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


def _deploy_config_defaults(deploy_config: dict, port: int) -> dict:
    config = dict(deploy_config or {})
    config.setdefault("base_image", "")
    config.setdefault("container_name", "")
    config.setdefault("container_port", _DEFAULT_CONTAINER_PORT)
    config.setdefault("start_cmd", "")
    config.setdefault("model_target_dir", "")
    config.setdefault("health_timeout_s", 120)
    config.setdefault("restart_policy", "no")
    config.setdefault("gpu_device", None)
    config.setdefault("network", "")
    config.setdefault("response_mode", "sync")
    config.setdefault("task_type_map", {})
    return config


def _svn_command(settings: Settings, *args: str) -> list[str]:
    command = ["svn", *args, "--non-interactive", "--no-auth-cache"]
    if settings.algorithm_svn_username:
        command += ["--username", settings.algorithm_svn_username]
    if settings.algorithm_svn_password:
        command += ["--password", settings.algorithm_svn_password]
    command += ["--trust-server-cert"]
    return command


def _svn_refresh(settings: Settings, destination: Path, algo_name: str, timeout: float = 1800.0) -> str:
    """把 SVN 工程化代码同步到 destination(工作副本),返回版本号文本。

    - 首次:稀疏检出(--depth immediates 拿顶层骨架)→ 全量更新除 models 外的顶层条目
      → models 只更新目标算法子树。工程全量 2.3GB(66 个算法的模型都在 SVN 里),
      稀疏检出把首次拉取压缩到只含本服务需要的代码 + models/<算法名>。
    - 后续:svn update 增量(工作副本 ambient depth 不变,只拉已有子树的变更),
      --accept mine-full 保证 FTP 覆盖过的模型二进制不被回滚。
    """

    if not str(settings.algorithm_svn_url or "").strip():
        raise ValidationError("algorithm_svn_unconfigured", "未配置算法工程 SVN 地址(YWA_ALGO_SVN_URL)。")
    url = str(settings.algorithm_svn_url).rstrip("/")
    try:
        if (destination / ".svn").is_dir():
            _run_svn_update(settings, ["update", str(destination)], timeout, extra=["--accept", "mine-full"])
            _prune_other_algo_subtrees(settings, destination, algo_name, timeout)
            # 编辑过算法服务名:新算法的 models 子树不在工作副本里,补拉
            # (--set-depth 才能把已收空/未物化的条目展开,--depth 只做限制)
            if not (destination / "models" / algo_name).is_dir():
                _run_svn_update(settings, ["update", "--set-depth", "infinity", str(destination / "models" / algo_name)], timeout)
        else:
            destination.mkdir(parents=True, exist_ok=True)
            _run_svn_update(settings, ["checkout", "--force", "--depth", "immediates", url, str(destination)], timeout)
            # 顶层条目是深度占位:除 models 外全量展开
            children = [str(item) for item in destination.iterdir() if item.name != "models"]
            if children:
                _run_svn_update(settings, ["update", "--set-depth", "infinity", *children], timeout)
            _run_svn_update(settings, ["update", "--depth", "empty", str(destination / "models")], timeout)
            _run_svn_update(settings, ["update", "--set-depth", "infinity", str(destination / "models" / algo_name)], timeout)
    except Exception:
        # 半拉子的工作副本直接删掉,下次部署重新检出
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return _svn_revision(settings, destination)


def _prune_other_algo_subtrees(settings: Settings, destination: Path, algo_name: str, timeout: float) -> None:
    """算法服务名变更后,把工作副本里旧算法的 models 子树收空并删掉,避免旧模型进部署包。"""

    models_dir = destination / "models"
    if not models_dir.is_dir():
        return
    for child in models_dir.iterdir():
        # SVN 1.7+ 只有工作副本根有 .svn:版本化与否要用 svn info 判断(FTP 拉的目录不版本化)
        if child.name == algo_name or not child.is_dir() or not _svn_path_versioned(settings, child):
            continue
        _run_svn_update(settings, ["update", "--set-depth", "empty", str(child)], timeout)
        shutil.rmtree(child, ignore_errors=True)


def _svn_path_versioned(settings: Settings, path: Path) -> bool:
    try:
        completed = subprocess.run(
            _svn_command(settings, "info", str(path)),
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
    except Exception:  # noqa: BLE001 - info 失败按未版本化处理
        return False
    return completed.returncode == 0


def _run_svn_update(settings: Settings, args: list[str], timeout: float, extra: list[str] | None = None) -> None:
    command = _svn_command(settings, *args, *(extra or []))
    try:
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError as exc:
        raise ValidationError("algorithm_svn_missing", "平台侧未安装 svn 命令行工具,请安装后重试。") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValidationError("algorithm_svn_timeout", f"SVN 操作超时({timeout:.0f}s)。") from exc
    if completed.returncode != 0:
        detail = [line.strip() for line in (completed.stderr or completed.stdout or "").splitlines() if line.strip()]
        raise ValidationError("algorithm_svn_failed", f"SVN 操作失败:{detail[-1] if detail else '未知错误'}")


def _svn_revision(settings: Settings, destination: Path) -> str:
    """工作副本当前版本号(仅用于部署日志展示,失败不致命)。"""

    try:
        command = _svn_command(settings, "info", "--show-item", "revision", str(destination))
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        revision = (completed.stdout or "").strip()
        return revision if revision.isdigit() else "?"
    except Exception:  # noqa: BLE001 - 日志信息,失败不致命
        return "?"


def _check_svn_available(settings: Settings) -> str | None:
    """预检:SVN 仓库可达(svn info),返回错误信息或 None。"""

    if not str(settings.algorithm_svn_url or "").strip():
        return "未配置算法工程 SVN 地址(YWA_ALGO_SVN_URL)。"
    try:
        command = _svn_command(settings, "info", str(settings.algorithm_svn_url).rstrip("/"))
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    except FileNotFoundError:
        return "平台侧未安装 svn 命令行工具,请安装后重试。"
    except subprocess.TimeoutExpired:
        return "SVN 仓库连接超时(60s)。"
    if completed.returncode != 0:
        detail = [line.strip() for line in (completed.stderr or completed.stdout or "").splitlines() if line.strip()]
        return f"SVN 仓库不可访问:{detail[-1] if detail else '未知错误'}"
    return None


_MODEL_SUFFIXES = (".om", ".onnx", ".rknn")


def _ftp_model_entries(settings: Settings, algo_name: str) -> list[Any]:
    """FTP ipp/suanfa_ipp/<算法服务名>/ 下的模型文件条目;目录不存在/没有模型文件抛 ValidationError。"""

    ftp = FtpService(settings)
    base = join_ftp_path(settings.algorithm_model_ftp_dir, algo_name)
    try:
        entries = ftp.list_dir(base).entries
    except NotFoundError as exc:
        raise ValidationError("algorithm_model_dir_missing", f"FTP 上没有该算法的模型目录:{base}。") from exc
    targets = [item for item in entries if not item.is_dir and item.name.lower().endswith(_MODEL_SUFFIXES)]
    if not targets:
        raise ValidationError("algorithm_model_missing", f"FTP 目录 {base} 中没有 .om/.onnx/.rknn 模型文件。")
    return targets


def _check_ftp_model_dir(settings: Settings, algo_name: str) -> str | None:
    """预检:FTP 模型目录存在且含模型文件,返回错误信息或 None。"""

    try:
        _ftp_model_entries(settings, algo_name)
    except ValidationError as exc:
        return exc.message
    return None


def _sync_ftp_models(settings: Settings, algo_name: str, target_dir: Path) -> list[str]:
    """FTP 拉取该算法的最新模型文件,覆盖写入 models/<算法服务名>/;返回「文件名(大小)」列表用于部署日志。"""

    targets = _ftp_model_entries(settings, algo_name)
    ftp = FtpService(settings)
    target_dir.mkdir(parents=True, exist_ok=True)
    synced: list[str] = []
    with ftp._managed_client() as client:
        for entry in targets:
            data = ftp._download_limited(client, entry.path, settings.max_upload_bytes)
            if data is None:
                raise ValidationError("algorithm_model_download_failed", f"FTP 模型文件下载失败或超过单文件上限:{entry.name}。")
            (target_dir / entry.name).write_bytes(data)
            synced.append(f"{entry.name}({len(data) // 1024} KB)")
    return synced


def precheck(session: Session, settings: Settings, algo_name: str, node_id: str, base_image: str, port: int | None) -> dict[str, Any]:
    """创建前的启动预检:算法服务名(SVN/FTP)/镜像白名单/节点能力/端口,返回预检结果。"""

    checks: dict[str, Any] = {"ok": True, "issues": []}
    algo = (algo_name or "").strip()
    if not algo:
        checks["ok"] = False
        checks["issues"].append({"code": "algorithm_name_missing", "message": "必须填写算法服务名。"})
    else:
        svn_error = _check_svn_available(settings)
        if svn_error:
            checks["ok"] = False
            checks["issues"].append({"code": "svn_unavailable", "message": svn_error})
        ftp_error = _check_ftp_model_dir(settings, algo)
        if ftp_error:
            checks["ok"] = False
            checks["issues"].append({"code": "ftp_model_dir_missing", "message": ftp_error})
    if settings.algorithm_deploy_base_images and base_image not in settings.algorithm_deploy_base_images:
        checks["ok"] = False
        checks["issues"].append({"code": "base_image_denied", "message": f"镜像 {base_image} 不在白名单内。"})
    node: dict[str, Any] | None = None
    try:
        node = find_node(settings, node_id)
    except NotFoundError:
        checks["ok"] = False
        checks["issues"].append({"code": "node_not_found", "message": "目标节点不存在。"})
        checks["algo"] = {"name": algo}
        return checks
    try:
        check_node_services(node)
    except (RemoteNodeUnavailable, ValidationError) as exc:
        checks["ok"] = False
        checks["issues"].append({"code": "node_unavailable", "message": str(exc)})
        checks["algo"] = {"name": algo}
        return checks
    if checks["ok"]:
        try:
            checks["port"] = _allocate_port(session, settings, node, port)
        except (ValidationError, ConflictError) as exc:
            checks["ok"] = False
            checks["issues"].append({"code": getattr(exc, "error_code", "port_error"), "message": str(exc)})
    checks["algo"] = {"name": algo}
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
    .svn 元数据(工作副本)不进包。
    """

    source_root = workspace_root / "common_service_onnx"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source_root.rglob("*")):
            if path.is_file() and ".svn" not in path.relative_to(source_root).parts:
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
_DEPLOY_INFRA_KEYS = ("base_image", "container_name", "container_port", "start_cmd", "health_timeout_s", "restart_policy", "gpu_device", "network", "env")


def create_service(
    session_factory: sessionmaker[Session],
    storage: Storage,
    settings: Settings,
    *,
    name: str,
    algo_name: str,
    node_id: str,
    request_config: dict,
    parse_config: dict,
    deploy_config: dict,
    port: int | None,
) -> AlgorithmService:
    """校验并落库 creating 记录,后台线程执行部署;返回创建后的服务。

    部署管线在后台按算法服务名拉 SVN 工程化代码 + FTP 模型文件;名字写错等
    问题都会落到服务状态 failed 与部署日志里(创建接口只做快速校验)。
    """

    cleaned_algo = _validate_algo_name(algo_name)
    with session_factory() as session:
        duplicate = session.scalar(select(AlgorithmService).where(AlgorithmService.name == name))
        if duplicate is not None:
            raise ConflictError("algorithm_service_name_exists", "同名算法服务已存在。")
        node = find_node(settings, node_id)
        check_node_services(node)
        # 网络模式(macvlan 等):容器直接进节点网段,不做宿主端口映射,记录端口 = 容器端口;
        # 默认桥接:分配宿主端口
        if str((deploy_config or {}).get("network") or "").strip():
            resolved_port = int((deploy_config or {}).get("container_port") or _DEFAULT_CONTAINER_PORT)
        else:
            resolved_port = _allocate_port(session, settings, node, port)
        config = _deploy_config_defaults(deploy_config, resolved_port)
        if not config["base_image"]:
            raise ValidationError("algorithm_deploy_base_image_denied", "必须指定基础镜像。")
        if settings.algorithm_deploy_base_images and config["base_image"] not in settings.algorithm_deploy_base_images:
            raise ValidationError("algorithm_deploy_base_image_denied", f"镜像 {config['base_image']} 不在白名单内。")
        if not config["container_name"]:
            config["container_name"] = f"ywa-{new_id('svc')[:12]}"
        service = AlgorithmService(
            id=new_id("asvc"),
            name=name,
            algo_name=cleaned_algo,
            model_id=None,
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
        f"开始部署:算法={cleaned_algo} 节点={node.get('name')} 镜像={config['base_image']}"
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
    algo_name: str | None = None,
    node_id: str | None = None,
    request_config: dict | None = None,
    parse_config: dict | None = None,
    deploy_config: dict | None = None,
    port: int | None = None,
) -> AlgorithmService:
    """编辑服务配置;容器参数(算法服务名/节点/镜像/端口等)变化时自动重新部署。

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
        if algo_name is not None and algo_name.strip() != (service.algo_name or "").strip():
            service.algo_name = _validate_algo_name(algo_name)
            redeploy = True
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
            if infra_changed and not str(new.get("base_image") or "").strip():
                raise ValidationError("algorithm_deploy_base_image_denied", "必须指定基础镜像。")
            if infra_changed and settings.algorithm_deploy_base_images and new["base_image"] not in settings.algorithm_deploy_base_images:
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


def redeploy_service(
    session_factory: sessionmaker[Session],
    storage: Storage,
    settings: Settings,
    service_id: str,
) -> AlgorithmService:
    """手动重新部署:不改配置,清旧容器后重新拉 SVN 最新工程代码 + FTP 最新模型并启动。

    FTP 上的模型更新后,对服务点一次「重新部署」即可换到最新模型(SVN 增量更新
    秒级完成,模型文件全量覆盖 models/<算法服务名>/)。
    """

    with session_factory() as session:
        service = get_service(session, service_id)
        if service.status in ("creating", "starting", "deleting"):
            raise ConflictError("algorithm_service_busy", "服务正在部署或删除中,请稍后再操作。")
        service.status = "creating"
        service.last_health_error = None
        session.commit()

    _append_deploy_log(session_factory, service_id, f"===== 手动重新部署 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")
    threading.Thread(target=_redeploy_job, args=(session_factory, storage, settings, service_id), daemon=True, name=f"algo-redeploy-{service_id}").start()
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
    last_stage = ""
    try:
        with session_factory() as session:
            service = get_service(session, service_id)
            algo_name = (service.algo_name or "").strip()
            if not algo_name:
                raise ValidationError("algorithm_name_missing", "该服务未配置算法服务名(旧版按模型部署的服务),请在编辑里填写后重新部署。")
            node = find_node(settings, service.node_id)
            host_port = int(service.port or 0)
            # 先拷贝再改:JSON 列的原地修改会污染 ORM 的旧值快照,导致变更不被落库
            config = dict(service.deploy_config or {})
            # 容器名兜底:新建路径会生成,但直插/历史数据可能为空——空名会被
            # agent 以 spec.name 非法容器名拒绝
            mutated = False
            if not str(config.get("container_name") or "").strip():
                config["container_name"] = f"ywa-{new_id('svc')[:12]}"
                mutated = True
            network = str(config.get("network") or "").strip()
            if network:
                # 网络模式(macvlan 等):不做宿主端口映射,记录口径与创建路径一致 = 容器端口
                host_port = int(config.get("container_port") or _DEFAULT_CONTAINER_PORT)
            elif not 1 <= host_port <= 65535:
                # 宿主端口兜底:直插/历史数据可能没有端口——分配一个
                # (agent 对 spec.host_port 强校验 1-65535)
                host_port = _allocate_port(session, settings, node, None)
            if config.get("host_port") != host_port or int(service.port or 0) != host_port:
                config["host_port"] = host_port
                mutated = True
            if mutated:
                service.port = host_port
                service.deploy_config = config
                session.commit()
        _append_deploy_log(session_factory, service_id, (
            f"开始部署:算法={algo_name} 节点={node.get('name')} 镜像={config['base_image']}"
            f" 宿主端口={host_port} 容器名={config['container_name']}"
        ))
        update(status="starting")

        # 1. SVN 拉最新工程化代码(工作副本:首次稀疏检出,之后增量更新)
        last_stage = "SVN 拉取工程化代码"
        source_root = workspace_root / "common_service_onnx"
        _append_deploy_log(session_factory, service_id, f"正在从 SVN 同步最新工程化代码:{settings.algorithm_svn_url}")
        revision = _svn_refresh(settings, source_root, algo_name)
        file_count = sum(1 for path in source_root.rglob("*") if path.is_file() and ".svn" not in path.relative_to(source_root).parts)
        _append_deploy_log(session_factory, service_id, f"SVN 同步完成:revision {revision},{file_count} 个文件(工程 models/ 仅含 {algo_name} 子树)")

        # 2. FTP 模型文件覆盖到 models/<算法服务名>/
        last_stage = "FTP 同步模型文件"
        model_dir = source_root / "models" / algo_name
        if not (model_dir / "pipeline.json").is_file():
            raise ValidationError("algorithm_project_missing", f"SVN 工程里没有该算法的配置目录(models/{algo_name}/pipeline.json),请核对算法服务名。")
        synced = _sync_ftp_models(settings, algo_name, model_dir)
        _append_deploy_log(session_factory, service_id, f"FTP 模型同步完成({len(synced)} 个,覆盖旧文件):{', '.join(synced)} → models/{algo_name}/")

        update(status="starting")
        last_stage = "打包上传"
        _append_deploy_log(session_factory, service_id, "部署包组包完成")
        # 部署包:common_service_onnx 内容平铺在包根(agent 解压根即容器 /workspace)
        archive = workspace_root / "package.zip"
        _package_workspace(workspace_root, archive)
        _append_deploy_log(session_factory, service_id, f"部署包打包完成({archive.stat().st_size // 1024} KB),上传至节点 {node.get('name')}")

        last_stage = "创建容器"
        # 注入平台 FTP 设置,供算法容器下载图片(utils/ftp_client.py 读 FTP_* 环境变量):
        # 用户在向导里显式配置的同名变量优先(setdefault),平台设置留空的键沿用工程内置默认值
        env = dict(config.get("env") or {})
        try:
            ftp_settings = SettingsService(settings).get_ftp_settings_internal()
            if ftp_settings.host:
                env.setdefault("FTP_HOST", ftp_settings.host)
            if ftp_settings.port:
                env.setdefault("FTP_PORT", str(ftp_settings.port))
            if ftp_settings.username:
                env.setdefault("FTP_USERNAME", ftp_settings.username)
            if ftp_settings.password:
                env.setdefault("FTP_PASSWORD", ftp_settings.password)
            _append_deploy_log(session_factory, service_id, (
                f"已注入平台 FTP 配置:FTP_HOST={ftp_settings.host}:{ftp_settings.port}"
                f" FTP_USERNAME={ftp_settings.username}(密码不回显;容器内可用同名环境变量覆盖)"
            ))
        except Exception as exc:  # noqa: BLE001 - FTP 设置读取失败不阻塞部署,容器用工程内置默认值
            logger.warning("算法服务 %s 读取平台 FTP 设置失败,env 不注入 FTP_*:%s", service_id, exc)
            _append_deploy_log(session_factory, service_id, f"平台 FTP 设置读取失败({exc.__class__.__name__}),容器使用工程内置 FTP 默认值")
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
            "network": network or None,
            "env": env,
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
            if str(config.get("network") or "").strip():
                # 网络模式:接口地址 = 容器IP:容器端口(容器重建后 IP 可能变,以 agent 上报为准)
                container_ip = str((status_payload or {}).get("container_ip") or "").strip()
                if container_ip:
                    update(host=container_ip, port=int(config.get("container_port") or _DEFAULT_CONTAINER_PORT))
                _append_deploy_log(session_factory, service_id, (
                    f"部署完成,服务已运行:http://{container_ip or _node_host(node)}:{config.get('container_port')}"
                    f"(复用宿主机网络 {config.get('network')},不走宿主端口映射)"
                ))
            else:
                # 桥接模式:接口地址 = 节点IP:宿主端口。创建流程在建服务时就写好了
                # host,但直插/历史数据的 host 可能为空——部署成功后统一回写,
                # 否则任务快照的 {{host}} 解析不出来,调用直接 ConnectError
                update(host=_node_host(node), port=host_port)
                _append_deploy_log(session_factory, service_id, f"部署完成,服务已运行:http://{_node_host(node)}:{host_port}")
        else:
            _append_deploy_log(session_factory, service_id, f"部署失败:{error}")
    except Exception as exc:  # noqa: BLE001 - 失败必须落到状态
        logger.warning("算法服务 %s 部署失败:%s", service_id, exc)
        update(status="failed", last_health_error=str(exc)[:800])
        _append_deploy_log(session_factory, service_id, f"部署失败({last_stage or '准备'}阶段):{exc}")
        _append_deploy_log(session_factory, service_id, traceback.format_exc().strip()[-1500:])
    finally:
        # 工作副本保留(下次部署增量更新),部署包清掉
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
    # 网络模式(macvlan 等):容器有独立网段 IP,跟随 agent 上报刷新接口地址
    if str((service.deploy_config or {}).get("network") or "").strip() and service.status == "running":
        container_ip = str(payload.get("container_ip") or "").strip()
        if container_ip and container_ip != service.host:
            service.host = container_ip
            service.port = int(service.deploy_config.get("container_port") or service.port or 0) or service.port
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
