from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.algorithm_test import task_runner
from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        project_root=Path(__file__).resolve().parents[2],
        data_dir=tmp_path / "data",
        import_root=tmp_path / "imports",
        database_url=f"sqlite:///{tmp_path / 'starter.db'}",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client
    # 测试间隔离:清空执行器依赖,常驻调度线程不再拾起上一个测试库遗留的
    # queued 任务——它的 service_invoke.call_service 是模块属性查找,会把
    # 旧任务的调用混进下一个测试的打桩。下一个 configure() 重新注入依赖。
    task_runner._dependencies.clear()
