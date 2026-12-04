from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.error_handlers import register_error_handlers
from app.api.routes import api_router
from app.core.config import Settings
from app.core.database import Database
from app.core.migrations import upgrade_database
from app.core.storage import Storage
from app.training.runtime.queue import training_queue
from app.training.runtime.remote_training import recover_interrupted_dispatches, remote_training_poller
from app.plugins.runtime import plugin_runtime
from app.training.webhooks import configure_webhooks
from app.models.evaluation import YoloEvaluationRunner
from app.logs.service import configure_runtime_logging
from app.auto_annotation.queue import auto_annotation_queue
from app.dataset.import_runner import recover_interrupted_imports
from app.algorithm_test.ftp_import import recover_interrupted_test_imports
from app.algorithm_test import task_runner as algorithm_test_task_runner
from app.video_import.queue import video_import_queue
from app.agent.service import AgentService
from app.agent.runtime import AgentRunExecutor
from app.mcp_server.transport import McpRootPathMiddleware, configure_mcp


def create_app(settings: Settings | None = None, *, run_migrations: bool = True) -> FastAPI:
    resolved = settings or Settings.from_env()
    resolved.ensure_directories()
    configure_runtime_logging(resolved)
    database = Database(resolved.database_url)
    storage = Storage(resolved.data_dir, resolved.import_root)
    # MCP Server 与 Web API 共享同一进程/数据库/训练队列;未启用时为 None
    mcp_runtime = configure_mcp(database.session_factory, storage, resolved)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if run_migrations:
            upgrade_database(resolved.project_root / "backend", resolved.database_url)
        # Alembic's fileConfig replaces the root handlers, so install the
        # Starter runtime handler again after migrations have completed.
        configure_runtime_logging(resolved)
        configure_webhooks(resolved)
        training_queue.configure(database.session_factory, storage)
        auto_annotation_queue.configure(database.session_factory, storage)
        video_import_queue.configure(database.session_factory, storage, resolved)
        YoloEvaluationRunner(database.session_factory, storage).recover_orphaned()
        training_queue.recover_orphaned()
        recover_interrupted_dispatches(database.session_factory)
        recover_interrupted_imports(database.session_factory)
        recover_interrupted_test_imports(database.session_factory)
        algorithm_test_task_runner.configure(database.session_factory, storage, resolved)
        algorithm_test_task_runner.recover_orphaned()
        auto_annotation_queue.recover_orphaned()
        video_import_queue.recover_orphaned()
        AgentService(database.session_factory, resolved).recover_orphaned()
        remote_training_poller.start(database.session_factory, storage, resolved)
        try:
            from app.plugins import service as plugin_service

            installed = plugin_service.scan_dropins(storage)
            if installed:
                import logging

                logging.getLogger("ywa").info("plugins auto-installed from dropins: %s", [item.id for item in installed])
        except Exception:  # noqa: BLE001 - 插件装载失败不阻塞主服务
            pass
        # 注意:绝不在 lifespan 启动序列里 spawn 插件子进程——uvicorn 事件循环线程
        # 里的 fork 会触发竞态,导致启动被静默中断(exit 3)。改为启动完成后后台加载。
        plugin_runtime.start_installed_in_background()
        app.state.agent_executor = AgentRunExecutor()
        import logging

        logging.getLogger("ywa").info("YoloWebAgentStarter runtime initialized")
        # MCP streamable HTTP 会话管理器须覆盖整个服务周期
        async with (mcp_runtime.session_manager.run() if mcp_runtime else nullcontext()):
            try:
                yield
            finally:
                remote_training_poller.stop()
                app.state.agent_executor.shutdown()
                database.dispose()

    app = FastAPI(title="YoloWebAgentStarter API", version="0.1.0-dev", lifespan=lifespan)
    app.state.settings = resolved
    app.state.database = database
    app.state.storage = storage
    app.state.mcp_runtime = mcp_runtime
    plugin_runtime.configure(app, storage, database)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(api_router)
    if mcp_runtime is not None:
        app.mount("/mcp", mcp_runtime.asgi_app)
        # /mcp(无尾斜杠)原地重写,避免 mount 的 307 重定向(MCP 客户端不跟随)
        app.add_middleware(McpRootPathMiddleware)
    # 附录N 回调的根路径别名:算法容器/分析主机按国网规约回固定路径(不带 /api 前缀),
    # 主调用方发的 requestHostIp/Port 指向主平台,路径必须与规约一致,否则回调 404
    from app.algorithm_test.router import algorithm_update_result, pic_analyse_ret_notify

    app.add_api_route("/picAnalyseRetNotify", pic_analyse_ret_notify, methods=["POST"])
    app.add_api_route("/algorithmUpdateResult", algorithm_update_result, methods=["POST"])
    return app


app = create_app()
