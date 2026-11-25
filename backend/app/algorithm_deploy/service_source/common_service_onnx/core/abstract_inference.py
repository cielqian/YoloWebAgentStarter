import os
import time
import concurrent.futures
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dto.req_config_dto import ReqConfigDTO
from dto.model_config_dto import ModelConfigDTO
from dto.inference_context import InferenceContext
from core.inference_pool import inference_pool_manager
from utils.logger_utils import LoggerUtils

INFERENCE_EXEC_TIMEOUT_SECONDS = int(os.environ.get('INFERENCE_EXEC_TIMEOUT_SECONDS', 10))

logger = LoggerUtils.get_logger(__name__)

_timeout_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(os.environ.get('WORKER_POOL_SIZE', 8)), thread_name_prefix="infer_timeout_guard"
)


# ==================== [推理耗时埋点 2026-11-10] ====================
# 现象: GPU 引擎实测 19-88ms/次, 但生产 coreprocess 每次推理调用平均被吃 ~1s。
# 本埋点把每次调用拆成三段: 提交等待(超时守卫池调度/GIL) / 取session(信号量+锁)
# / 引擎执行, 慢调用(>1s)即时落日志, 每 60s 汇总一次, /debug/runtime 可实时查。
class InferenceTimingStats:
    """按模型累计推理调用耗时三段分解(线程安全)"""

    def __init__(self, flush_interval=60):
        self._lock = threading.Lock()
        # tag -> [n, sum_submit, sum_acquire, sum_run, sum_total, max_total, n_slow]
        self._data = {}
        self._flush_interval = flush_interval
        self._start_daemon()

    def record(self, tag, submit_delay, acquire_wait, run_time, total):
        try:
            slow = total > 1.0
            with self._lock:
                d = self._data.setdefault(tag, [0] * 7)
                d[0] += 1
                d[1] += submit_delay
                d[2] += acquire_wait
                d[3] += run_time
                d[4] += total
                if total > d[5]:
                    d[5] = total
                if slow:
                    d[6] += 1
            if slow:
                logger.info(
                    f"[推理慢调用] {tag}: 总{total * 1000:.0f}ms = "
                    f"提交等待{submit_delay * 1000:.0f} + 取session{acquire_wait * 1000:.0f} + "
                    f"引擎{run_time * 1000:.0f}")
        except Exception:
            pass  # 埋点自身绝不影响业务

    def snapshot(self) -> dict:
        with self._lock:
            return {t: v.copy() for t, v in self._data.items()}

    def flush_log(self):
        with self._lock:
            data, self._data = self._data, {}
        if not data:
            return
        lines = []
        for tag, d in sorted(data.items(), key=lambda x: -x[1][4]):
            n = d[0]
            if n == 0:
                continue
            lines.append(
                f"  {tag}: {n}次 平均{d[4] / n * 1000:.0f}ms "
                f"(提交{d[1] / n * 1000:.0f} 取session{d[2] / n * 1000:.0f} 引擎{d[3] / n * 1000:.0f}) "
                f"最大{d[5] * 1000:.0f}ms 慢调用(>1s){d[6]}次")
        logger.info("[推理耗时统计-近" + str(self._flush_interval) + "s]\n" + "\n".join(lines))

    def _start_daemon(self):
        def _loop():
            while True:
                time.sleep(self._flush_interval)
                try:
                    self.flush_log()
                except Exception as e:
                    logger.warning(f"推理耗时统计输出异常: {e}")

        threading.Thread(target=_loop, daemon=True, name="infer-timing").start()


_INFER_TIMING = InferenceTimingStats()


def _record_infer_timing(model_tag, t_call, holder):
    """从 result_holder 的时间戳计算三段耗时并记录(超时/异常路径尽力而为)"""
    now = time.time()
    t_submit = holder.get("t_submit") or now
    t_acq = holder.get("t_acquired") or now
    t_end = holder.get("t_run_end") or now
    total = now - t_call
    submit_delay = max(t_submit - t_call, 0.0)
    acquire_wait = max(t_acq - t_submit, 0.0)
    run_time = max(t_end - t_acq, 0.0)
    if total < submit_delay + acquire_wait + run_time:
        # 超时路径: _run 仍在跑, 三段和可能超过 now, 按比例压到 total
        s = submit_delay + acquire_wait + run_time
        if s > 0:
            k = total / s
            submit_delay *= k
            acquire_wait *= k
            run_time *= k
    _INFER_TIMING.record(model_tag, submit_delay, acquire_wait, run_time, total)


# ==================== 埋点结束 ====================


class AbstractModelInferencer (ABC):

    def __init__(self):
        pass

    @contextmanager
    def session_context(self, model_tag: str):
        """context manager: acquire session → yield → release"""
        with inference_pool_manager.session_context(model_tag) as session:
            yield session

    def inference_with_timeout(self, model_tag: str, fn, *args, **kwargs):
        """带超时的推理执行：在独立线程中运行 session acquire + inference + release。
        超时后不立即释放 slot，而是等推理线程真正结束再由其释放，避免：
        - 同一 session 实例（AclLiteModel 非线程安全）被并发复用导致数据竞争；
        - idle monitor 把仍在执行中的 session 误判为空闲而销毁。
        若曾超时，释放时顺带丢弃该 session，下次使用时惰性重建以隔离可能损坏的实例。

        [CANN 竞态修复 ③] 推理遇到 IndexError 时自动重试一次:
        ACL/CANN 并发竞态偶发损坏 session (input_buffer_sizes 为空),
        首次失败丢弃坏 session, 重试获取新 session, 用户无感恢复。"""
        result = self._inference_with_timeout_inner(model_tag, fn, *args, **kwargs)
        if result is not None:
            return result
        # 首次失败(可能 IndexError/超时), 判断是否值得重试
        # (由 _inner 设置标记)
        if getattr(self, '_retry_hint', None) == model_tag:
            self._retry_hint = None
            logger.info(f"[CANN 自愈] 模型 {model_tag} 首次推理失败, 重建 session 后重试一次")
            result = self._inference_with_timeout_inner(model_tag, fn, *args, **kwargs)
            if result is not None:
                logger.info(f"[CANN 自愈] 模型 {model_tag} 重试成功")
            return result
        return result

    def _inference_with_timeout_inner(self, model_tag: str, fn, *args, **kwargs):
        """实际的推理执行逻辑(可重入)"""
        result_holder = {"result": None, "error": None, "slot_index": None, "entry": None, "timeout": False, "replace": False,
                         # [埋点] 三段耗时: 提交等待(守卫池调度) / 取session / 引擎执行
                         "t_submit": None, "t_acquired": None, "t_run_end": None}
        # 使用 lock 防止超时分支和 _run 线程在 slot_index / timeout 上的竞态
        release_lock = threading.Lock()

        def _run():
            t_run_start = time.time()
            result_holder["t_submit"] = t_run_start  # 提交等待 = 守卫线程真正开跑 - 调用发起
            entry = inference_pool_manager.model_sessions.get(model_tag)
            if not entry:
                result_holder["error"] = ValueError(f"模型 {model_tag} 未注册")
                return
            result_holder["entry"] = entry
            slot_index, session = entry.acquire_session()
            result_holder["t_acquired"] = time.time()  # 取session 耗时到此为止
            with release_lock:
                result_holder["slot_index"] = slot_index
            try:
                result_holder["result"] = fn(session, *args, **kwargs)
            except IndexError as e:
                # [CANN 竞态] ACL 并发竞态导致 input_buffer_sizes 为空 → IndexError
                result_holder["error"] = e
                result_holder["replace"] = True
                # 标记值得重试
                self._retry_hint = model_tag
            except Exception as e:
                result_holder["error"] = e
                # 推理异常（如 IndexError/ACL 错误）通常意味着 session 已损坏，
                # 标记替换：释放时丢弃该 session，下次请求惰性重建自愈
                result_holder["replace"] = True
            finally:
                result_holder["t_run_end"] = time.time()
                with release_lock:
                    if result_holder["slot_index"] is not None:
                        # 推理已真正结束，此时释放安全；若曾超时或推理异常，替换为新建 session 隔离
                        entry.release_session(result_holder["slot_index"], replace=result_holder["replace"])
                        result_holder["slot_index"] = None

        t_call = time.time()
        future = _timeout_executor.submit(_run)
        try:
            future.result(timeout=INFERENCE_EXEC_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            logger.error(f"模型 {model_tag} 推理执行超时 ({INFERENCE_EXEC_TIMEOUT_SECONDS}s)")
            future.cancel()  # cancel 无法中断已运行的线程，仅作标记
            with release_lock:
                result_holder["timeout"] = True
                result_holder["replace"] = True
            _record_infer_timing(model_tag, t_call, result_holder)
            logger.warning(f"模型 {model_tag} 推理超时：等待推理线程结束后释放并重建 session，期间该 slot 保持占用")
            return None

        _record_infer_timing(model_tag, t_call, result_holder)
        error = result_holder["error"]
        if error is not None:
            raise error
        return result_holder["result"]

    @abstractmethod
    def getconfig(self, model_config: ModelConfigDTO, param=None):
        return ReqConfigDTO()

    @abstractmethod
    def preprocess(self, inference_ctx: InferenceContext, model_configs: dict, req_configs: dict, *args, **kwargs):
        pass

    @abstractmethod
    def coreprocess(self, inference_ctx: InferenceContext, model_configs: dict, req_configs: dict, *args, **kwargs):
        pass

    @abstractmethod
    def postprocess(self, inference_ctx: InferenceContext, model_configs: dict, req_configs: dict, *args, **kwargs):
        pass

    @abstractmethod
    def create_inference_session(self, model_config: ModelConfigDTO, device_type: str, device_id: str):
        pass