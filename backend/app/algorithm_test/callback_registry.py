"""附录N 异步回调的进程内等待注册表:request_id → Event。

调用线程发起 picAnalyse 后注册等待;回调路由到达时 resolve 置位。
平台重启会丢失 pending(调用线程自然超时落 call_failed),不需要持久化。
"""

from __future__ import annotations

import threading

_pending: dict[str, threading.Event] = {}
_lock = threading.Lock()


def register(request_id: str) -> threading.Event:
    with _lock:
        event = _pending.get(request_id)
        if event is None:
            event = threading.Event()
            _pending[request_id] = event
        return event


def resolve(request_id: str) -> bool:
    """回调到达:置位并移除等待;返回是否存在等待者。"""

    with _lock:
        event = _pending.pop(request_id, None)
    if event is None:
        return False
    event.set()
    return True


def discard(request_id: str) -> None:
    with _lock:
        _pending.pop(request_id, None)


def pending_count() -> int:
    with _lock:
        return len(_pending)
