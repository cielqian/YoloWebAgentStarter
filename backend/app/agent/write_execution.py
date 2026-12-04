from __future__ import annotations

"""受管写入工具的共享执行器。

Agent 审批流(MCP 之前唯一入口)与 MCP Server 都会把已确认的写入载荷派发到
领域 Service。这里抽出同一段派发逻辑,保证两条通道的执行语义(任务 ID 保留、
payload 归一化、错误码)完全一致;审批状态机仍留在 AgentService,MCP 侧直接
调用本模块。
"""

from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from app.agent.write_tools import WRITE_TOOL_NAMES, normalize_write_payload
from app.auto_annotation.schemas import AutoAnnotationCreateRequest
from app.auto_annotation.service import AutoAnnotationService
from app.core.errors import ValidationError
from app.core.storage import Storage
from app.models.evaluation import YoloEvaluationRunner
from app.models.service import ModelService
from app.training.schemas import TrainingTaskCreate
from app.training.service import TrainingService

if TYPE_CHECKING:
    from app.core.config import Settings


def _require(session_factory, storage) -> tuple:
    if storage is None or session_factory is None:
        raise ValidationError("write_executor_unavailable", "Storage and session factory are required to execute managed writes.")
    return session_factory, storage


def execute_write_payload(
    session: Session,
    *,
    tool_name: str,
    payload: dict[str, Any] | None,
    task_id: str | None = None,
    session_factory=None,
    storage: Storage | None = None,
    settings: "Settings | None" = None,
    training_service: TrainingService | None = None,
    model_service: ModelService | None = None,
    evaluation_runner: YoloEvaluationRunner | None = None,
    auto_annotation_service: AutoAnnotationService | None = None,
) -> tuple[str, str]:
    """执行一个已确认的受管写入,返回 (任务 ID, 确认摘要)。

    调用方负责确认语义(审批状态机或 MCP 客户端的人工确认);本函数只做
    payload 归一化与领域派发。task_id 由调用方预留,保证跨重试幂等。
    """
    if tool_name not in WRITE_TOOL_NAMES:
        raise ValidationError("unsupported_agent_write_tool", f"Unsupported write tool: {tool_name}")
    normalized = normalize_write_payload(tool_name, payload)
    if tool_name == "create_training_task":
        if training_service is None:
            factory, _ = _require(session_factory, storage)
            from app.training.runtime.queue import training_queue

            training_service = TrainingService(factory, storage, training_queue)
        create_payload = TrainingTaskCreate.model_validate(
            {key: value for key, value in normalized.items() if key not in {"action", "preview", "reserved_task_id"}}
        )
        task = training_service.create_task(session, create_payload, task_id=task_id, settings=settings)
        node_note = f"，已下发到远程节点 {task.node_id}" if task.node_id else ""
        summary = (
            f"已确认并创建训练任务 `{task.id}`（数据集 {task.dataset_id}{node_note}）。"
            f"可在训练页查看进度。本轮结束，不会自动等待训练完成。"
        )
        return task.id, summary
    if tool_name == "create_model_evaluation":
        if model_service is None or evaluation_runner is None:
            factory, _ = _require(session_factory, storage)
            model_service = model_service or ModelService(storage)
            evaluation_runner = evaluation_runner or YoloEvaluationRunner(factory, storage)
        model_id = str(normalized.get("model_id") or "")
        split = str(normalized.get("split") or "val")
        confidence = float(normalized.get("confidence", 0.25))
        iou = float(normalized.get("iou", 0.5))
        record = model_service.create_evaluation(
            session,
            model_id,
            split,
            confidence,
            iou,
            evaluation_id=task_id,
        )
        if record.status == "pending":
            evaluation_runner.start_task(record.id)
        summary = (
            f"已确认并创建模型评估任务 `{record.id}`（模型 {model_id}，split={split}）。"
            f"可在模型详情页查看结果。本轮结束，不会自动串联下一步。"
        )
        return record.id, summary
    if tool_name == "create_auto_annotation_task":
        if auto_annotation_service is None:
            factory, _ = _require(session_factory, storage)
            from app.auto_annotation.queue import auto_annotation_queue

            auto_annotation_service = AutoAnnotationService(factory, storage, auto_annotation_queue)
        dataset_id = str(normalized.get("dataset_id") or "")
        request = AutoAnnotationCreateRequest.model_validate(
            {
                key: value
                for key, value in normalized.items()
                if key not in {"action", "preview", "dataset_id", "reserved_task_id"}
            }
        )
        task = auto_annotation_service.create_task(session, dataset_id, request, task_id=task_id)
        summary = (
            f"已确认并创建自动标注任务 `{task.id}`（数据集 {dataset_id}，模型 {task.model_id}）。"
            f"结果须人工审核。本轮结束，不会自动串联下一步。"
        )
        return task.id, summary
    raise ValidationError("unsupported_agent_write_tool", f"Unsupported write tool: {tool_name}")
