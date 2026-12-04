from __future__ import annotations

"""MCP 工具目录:复用 Agent MVP 的工具注册表,不复制业务逻辑。

- 只读工具:直接透传 agent registry 的 handler(输出 bounding/脱敏随其自带);
- 受管写入工具:先跑 agent write handler(normalize + preflight,不落库),
  经 MCP 客户端人工确认(客户端侧审批)后由 execute_write_payload 创建受管任务。
"""

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.agent.tools import AgentToolRegistry, AgentToolSpec
from app.agent.write_execution import execute_write_payload
from app.agent.write_tools import reserved_id_prefix
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.storage import Storage
from app.models.evaluation import YoloEvaluationRunner
from app.models.service import ModelService
from app.auto_annotation.service import AutoAnnotationService
from app.training.runtime.queue import training_queue
from app.auto_annotation.queue import auto_annotation_queue
from app.training.service import TrainingService


@dataclass(frozen=True)
class McpCatalog:
    registry: AgentToolRegistry
    session_factory: sessionmaker[Session]
    storage: Storage
    settings: Settings
    training_service: TrainingService
    model_service: ModelService
    evaluation_runner: YoloEvaluationRunner
    auto_annotation_service: AutoAnnotationService

    def list_tools(self) -> list[AgentToolSpec]:
        """与 LLM 提供方一致:只暴露 expose_to_provider=True 的工具(排除 legacy 别名)。"""
        return [spec for spec in self.registry.list_tools() if spec.expose_to_provider]

    def get_tool(self, name: str) -> AgentToolSpec:
        spec = self.registry.get(name)
        if spec is None or not spec.expose_to_provider:
            raise NotFoundError("mcp_tool_not_found", f"MCP tool was not found: {name}")
        return spec

    def call_tool(self, session: Session, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """执行一次工具调用(同步、进程内;由传输层放入线程池)。"""
        spec = self.get_tool(name)
        if spec.handler is None:
            raise ValidationError("mcp_tool_unavailable", f"MCP tool has no handler: {name}")
        if spec.kind == "write":
            # agent write handler 只做 normalize + preflight,返回归一化载荷(不落库)
            normalized = spec.handler(session, dict(arguments or {}))
            task_id = new_id(reserved_id_prefix(spec.name))
            result_task_id, summary = execute_write_payload(
                session,
                tool_name=spec.name,
                payload=normalized,
                task_id=task_id,
                session_factory=self.session_factory,
                storage=self.storage,
                settings=self.settings,
                training_service=self.training_service,
                model_service=self.model_service,
                evaluation_runner=self.evaluation_runner,
                auto_annotation_service=self.auto_annotation_service,
            )
            return {"approved": True, "task_id": result_task_id, "summary": summary, "payload": normalized}
        result = spec.handler(session, dict(arguments or {}))
        if not isinstance(result, dict):
            raise ValidationError("mcp_tool_bad_result", f"MCP tool returned a non-object result: {name}")
        return result


def build_mcp_catalog(
    session_factory: sessionmaker[Session],
    storage: Storage,
    settings: Settings,
) -> McpCatalog:
    """与 api/dependencies.get_agent_service 相同的服务装配方式。"""
    training_service = TrainingService(session_factory, storage, training_queue)
    model_service = ModelService(storage)
    auto_annotation_service = AutoAnnotationService(session_factory, storage, auto_annotation_queue)
    evaluation_runner = YoloEvaluationRunner(session_factory, storage)
    from app.agent.read_tools import build_default_registry

    registry = build_default_registry(
        storage,
        training_service=training_service,
        model_service=model_service,
        session_factory=session_factory,
        settings=settings,
    )
    return McpCatalog(
        registry=registry,
        session_factory=session_factory,
        storage=storage,
        settings=settings,
        training_service=training_service,
        model_service=model_service,
        evaluation_runner=evaluation_runner,
        auto_annotation_service=auto_annotation_service,
    )
