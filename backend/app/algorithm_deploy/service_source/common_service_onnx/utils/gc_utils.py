"""GC 策略:请求路径零 GC,循环引用交给低频后台线程。

背景:进程常驻内存数 GB(千万级 Python 对象)时,一次全量 gc.collect()
会独占 GIL 数百毫秒。原先每个请求结束都调一次 gc.collect()(10 rps 下
每秒 10 次),是事件循环(主线程)被饿死的主要来源之一。

策略(在服务启动、常驻对象加载完成后调用 init_gc_policy 生效):
- 大块内存(图片 bytes / numpy 数组)没有循环引用,引用置空后由引用计数
  立即释放,不需要 GC 参与;
- gc.freeze():把已加载的常驻对象移入永久代,后续全量 GC 不再重复扫描它们;
- gc.disable():关闭请求路径上的自动分代 GC(gen2 级联收集同样会停顿所有线程);
- 后台线程每 interval_seconds 秒做一次全量 gc.collect(),兜底回收循环引用。
  interval_seconds <= 0 时只 freeze,完全保持 Python 默认 GC 行为。
"""
import gc
import threading
import time

from utils.logger_utils import LoggerUtils

logger = LoggerUtils.get_logger(__name__)

_started = False
_thread = None


def init_gc_policy(interval_seconds: int):
    """切换 GC 策略。在 on_startup(模型加载/warmup 完成)后调用一次,重复调用无副作用。"""
    global _started, _thread
    if _started:
        return
    _started = True

    gc.freeze()
    logger.info("gc.freeze() 完成,启动期常驻对象已移入永久代")

    if interval_seconds is None or interval_seconds <= 0:
        logger.info(f"后台 GC 未启用 (GC_INTERVAL_SECONDS={interval_seconds}),保持 Python 默认 GC 行为")
        return

    gc.disable()
    logger.info("已禁用请求路径上的自动分代 GC,循环引用由后台线程低频回收")

    def _gc_loop():
        while True:
            time.sleep(interval_seconds)
            t_gc = time.time()
            gc.collect()
            logger.info(f"后台全量 GC 完成, 耗时 {time.time() - t_gc:.3f}s")

    _thread = threading.Thread(target=_gc_loop, daemon=True, name="background_gc")
    _thread.start()
    logger.info(f"后台 GC 线程已启动, 间隔 {interval_seconds}s")
