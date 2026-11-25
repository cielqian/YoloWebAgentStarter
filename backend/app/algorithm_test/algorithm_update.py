"""附录N 算法更新通道(3.3/3.4):向外部按国网规范实现的分析主机推送算法。

流程:模型组包(common_service_onnx 部署包)→ 上传 FTP → POST
{target}/algorithmUpdate(带回调地址与 algorithmPath)→ 等待
algorithmUpdateResult 回调(0 失败 / 1 成功)或超时。
与 compute-agent 的 /services 部署通道并行,用于对接国网生态分析主机。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.algorithm_deploy.templates import build_workspace, remove_workspace, sanitize_tag
from app.algorithm_test import callback_registry
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationError
from app.core.models import AlgorithmService, ClassLabel, ModelVersion
from app.core.storage import Storage
from app.ftp.service import FtpService, join_ftp_path

logger = logging.getLogger("ywa")

# requestId → 更新结果(内存态;更新是一次性即时操作,重启丢失可接受)
_update_results: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def receive_update_result(request_id: str, result: str) -> None:
    with _lock:
        _update_results[request_id] = {"result": result, "received_at": time.time()}
    callback_registry.resolve(request_id)


def push_update(
    session: Session,
    storage: Storage,
    settings: Settings,
    *,
    model_id: str,
    target_url: str,
    ftp_dir: str,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise NotFoundError("model_not_found", "Model was not found.")
    if model.format not in ("onnx", "om"):
        raise ValidationError("model_format_unsupported", "算法更新要求 ONNX 或 OM 格式;请先导出/转换。")
    if not settings.algorithm_deploy_source_dir or not (Path(settings.algorithm_deploy_source_dir) / "common_service_onnx").is_dir():
        raise ValidationError(
            "algorithm_serving_code_missing",
            "未配置算法服务源码目录(YWA_ALGO_DEPLOY_SOURCE_DIR,需包含 common_service_onnx/)。",
        )
    # 类别仅作 inferencer 模板默认映射;缺失时模板容错(输出 str(index)),
    # 端到端比对类别以测试数据集标注为准
    embedded = (model.metrics_json or {}).get("classes")
    if isinstance(embedded, list) and embedded:
        classes = [str(item) for item in embedded]
    else:
        classes = [item.name for item in session.scalars(
            select(ClassLabel).where(ClassLabel.dataset_id == model.dataset_id).order_by(ClassLabel.class_index)
        )] if model.dataset_id else []

    workspace_root = storage.data_dir / "algorithm-deploy" / f"update_{uuid.uuid4().hex[:8]}"
    workspace_root.mkdir(parents=True, exist_ok=True)
    tag = sanitize_tag(f"{model.name}-{uuid.uuid4().hex[:6]}")
    request_id = uuid.uuid4().hex
    try:
        build_workspace(
            workspace_root,
            Path(settings.algorithm_deploy_source_dir),
            tag,
            Path(model.model_path),
            model.format,
            classes,
            conf_threshold=0.25,
            iou_threshold=0.5,
            sessions=1,
            img_size=640,
        )
        archive = workspace_root / "package.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(workspace_root.rglob("*")):
                if path.is_file() and path != archive:
                    bundle.write(path, path.relative_to(workspace_root))
        # 上传 FTP(附录N algorithmPath 为 FTP 路径)
        ftp_dir = ftp_dir.rstrip("/") or "/ywa-algo-update"
        FtpService(settings).upload(ftp_dir, archive.name, archive.read_bytes())
        algorithm_path = join_ftp_path(ftp_dir, archive.name)

        # 回调地址(附录N requestHostIp/Port)
        from urllib.parse import urlparse

        base = str(settings.backend_base_url or "").strip() or "http://127.0.0.1:8000"
        parsed = urlparse(base if "://" in base else f"http://{base}")
        callback_host = parsed.hostname or "127.0.0.1"
        callback_port = str(parsed.port or 8000)

        body = {
            "requestHostIp": callback_host,
            "requestHostPort": callback_port,
            "requestId": request_id,
            "algorithmPath": algorithm_path,
        }
        event = callback_registry.register(request_id)
        url = target_url.rstrip("/") + "/algorithmUpdate"
        try:
            response = httpx.post(url, json=body, timeout=30.0)
        except httpx.HTTPError as exc:
            callback_registry.discard(request_id)
            raise ValidationError("algorithm_update_unreachable", f"更新请求发送失败: {exc.__class__.__name__}") from exc
        ack = None
        try:
            ack = int(response.json().get("code"))
        except (ValueError, AttributeError, TypeError):
            pass
        if response.status_code != 200 or (ack is not None and ack != 200):
            callback_registry.discard(request_id)
            raise ValidationError("algorithm_update_rejected", f"更新请求被拒绝(HTTP {response.status_code}{f', code={ack}' if ack is not None else ''})。")

        if not event.wait(timeout=timeout_seconds):
            callback_registry.discard(request_id)
            return {"request_id": request_id, "status": "timeout", "algorithm_path": algorithm_path, "message": f"等待更新结果回调超时({timeout_seconds:.0f}s);算法包已上传 {algorithm_path}。"}
        with _lock:
            outcome = _update_results.pop(request_id, {})
        success = str(outcome.get("result")) == "1"
        return {
            "request_id": request_id,
            "status": "success" if success else "failed",
            "algorithm_path": algorithm_path,
            "message": "分析主机报告更新成功。" if success else f"分析主机报告更新失败(result={outcome.get('result')})。",
        }
    finally:
        remove_workspace(workspace_root)
