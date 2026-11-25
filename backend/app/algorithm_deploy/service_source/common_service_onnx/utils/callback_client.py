"""同步回调客户端:在 HTTP 工作线程内发送回调 POST。

为什么不用 asyncio/aiohttp 发回调:
- 回调原先在事件循环(主线程)上执行。进程内有几十个工作线程竞争 GIL 时,
  主线程长时间抢不到 GIL,一次回调的多个 await 步骤会被拖到秒级
  (现场实测事件循环延迟 7.7s)。
- 改为在工作线程内用 requests 同步发送后,回调耗时 = 真实网络耗时,
  与事件循环完全解耦;事件循环只负责收请求/回 ack。

为什么用线程本地 Session:
- requests.Session 官方不保证线程安全;
- 线程本地化后,同一工作线程的多次回调复用 TCP 连接(keep-alive),
  替代原先"每次回调新建 ClientSession/新建连接"的开销。
"""
import threading
import time

import requests

from utils.logger_utils import LoggerUtils

logger = LoggerUtils.get_logger(__name__)

DEFAULT_TIMEOUT_SECONDS = 10

_tls = threading.local()


def _get_session() -> requests.Session:
    """获取当前线程的 Session(懒创建),用于 TCP 连接复用。"""
    session = getattr(_tls, "session", None)
    if session is None:
        session = requests.Session()
        _tls.session = session
    return session


def send_callback(callback_url, callback_body, request_id=None,
                  timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> bool:
    """在工作线程内同步发送回调 POST。

    失败只记日志不抛异常(与原异步实现一致),返回是否收到响应(不要求 2xx)。
    日志格式与原 aiohttp 版保持一致,便于现场按"回调成功/回调失败"检索。
    """
    rid = f"request_id {request_id}, " if request_id else ""
    t_callback = time.time()
    try:
        response = _get_session().post(callback_url, json=callback_body, timeout=timeout_seconds)
        callback_cost = time.time() - t_callback
        logger.info(
            f"{rid}回调成功, 耗时={callback_cost:.4f}s, url={callback_url}, "
            f"status={response.status_code}, 响应={response.text[:200]}")
        return True
    except Exception as e:
        callback_cost = time.time() - t_callback
        logger.error(f"{rid}回调失败, 耗时={callback_cost:.4f}s, url={callback_url}, error={str(e)}")
        return False
