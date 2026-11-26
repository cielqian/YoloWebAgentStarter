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


# --- 试跑校验(无任务记录)的回调等待:requestId → {event, parse_config, result} ---
# 任务流程走 AlgorithmTestImageResult 表登记;试跑校验一次即弃,进程内存放即可
_validate_pending: dict[str, dict] = {}


def register_validate(request_id: str, parse_config: dict) -> threading.Event:
    """发起附录N picAnalyse 前登记:回调线程会用登记的解析配置解析回调体。"""

    with _lock:
        entry = _validate_pending.get(request_id)
        if entry is None:
            entry = {"event": threading.Event(), "parse_config": parse_config or {}, "result": None}
            _validate_pending[request_id] = entry
        entry["parse_config"] = parse_config or {}
        return entry["event"]


def handle_validate(request_id: str, payload: dict, parse_fn) -> bool:
    """回调到达且存在试跑等待者:解析回调体、暂存结果并置位;返回是否已接管。

    解析失败也置位(错误随结果带给等待方,回调本身仍回 200)。
    """

    with _lock:
        entry = _validate_pending.get(request_id)
    if entry is None:
        return False
    try:
        detections = parse_fn(payload, entry["parse_config"])
        entry["result"] = {"detections": detections, "payload": payload, "error": None}
    except Exception as exc:  # noqa: BLE001 - 解析失败不阻塞回调应答
        entry["result"] = {"detections": [], "payload": payload, "error": str(getattr(exc, "message", exc))}
    entry["event"].set()
    return True


def wait_validate(request_id: str, timeout_seconds: float) -> dict | None:
    """等待回调结果;超时/未登记返回 None。无论成败都移除登记(一次性)。"""

    with _lock:
        entry = _validate_pending.get(request_id)
    if entry is None:
        return None
    entry["event"].wait(timeout=timeout_seconds)
    with _lock:
        entry = _validate_pending.pop(request_id, None)
    return (entry or {}).get("result")


def discard_validate(request_id: str) -> None:
    with _lock:
        _validate_pending.pop(request_id, None)
