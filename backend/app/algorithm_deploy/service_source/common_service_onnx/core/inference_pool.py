import concurrent.futures
import gc
import os
import random
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Callable, Any, Optional
from utils.logger_utils import LoggerUtils
from dto.model_config_dto import ModelConfigDTO

logger = LoggerUtils.get_logger(__name__)

# 推理池独立于 main 的预处理/后处理池(未设置时向后兼容 WORKER_POOL_SIZE)
WORKER_POOL_SIZE = int(os.environ.get('INFERENCE_POOL_SIZE') or os.environ.get('WORKER_POOL_SIZE', 8))

IDLE_TIMEOUT_SECONDS = int(os.environ.get('IDLE_TIMEOUT_SECONDS', 300))
IDLE_CHECK_INTERVAL = int(os.environ.get('IDLE_CHECK_INTERVAL', 60))
SESSION_ACQUIRE_TIMEOUT_SECONDS = int(os.environ.get('SESSION_ACQUIRE_TIMEOUT_SECONDS', 15))
INFERENCE_TASK_TIMEOUT_SECONDS = int(os.environ.get('INFERENCE_TASK_TIMEOUT_SECONDS', 30))


def _release_session(session):
    """显式释放 session 占用的设备资源，不依赖 GC。
    - ACLLite AclLiteModel / RKNN：提供 destroy()/release()，直接调用；
    - onnxruntime InferenceSession：无公开 close，依赖 drop 引用 + gc 触发 C++ 析构释放 CUDA 权重。"""
    if session is None:
        return
    for method_name in ("destroy", "close", "release"):
        method = getattr(session, method_name, None)
        if callable(method):
            method()
            return


class ModelSessionEntry:
    """单个模型的 session 池管理"""

    def __init__(self, model_config: ModelConfigDTO, session_fac: Callable,
                 max_sessions: int, device_type: str, shared_pool: 'SharedInferencePool'):
        self.model_config = model_config
        self.model_tag = model_config.tag
        self.session_fac = session_fac
        self.max_sessions = max_sessions
        self.device_type = device_type
        self.shared_pool = shared_pool

        self._sessions: List[Optional[Any]] = [None] * max_sessions
        self._in_use: List[bool] = [False] * max_sessions
        self._gpu_ids: List[Optional[int]] = [None] * max_sessions
        self._semaphore = threading.Semaphore(max_sessions)
        self._entry_lock = threading.Lock()

        self.state = "idle"  # 注册时未创建 session，状态为 idle
        self.last_active_time = time.time()

    def status(self) -> dict:
        """只读状态快照(供 /debug 接口): session 创建/占用/设备与 ORT provider"""
        providers = None
        slots = []
        for i in range(self.max_sessions):
            sess = self._sessions[i]
            if providers is None and sess is not None and hasattr(sess, "get_providers"):
                try:
                    providers = list(sess.get_providers())
                except Exception:
                    providers = None
            slots.append({
                "slot": i,
                "created": sess is not None,
                "in_use": bool(self._in_use[i]),
                "device_id": self._gpu_ids[i],
            })
        return {
            "model_tag": self.model_tag,
            "max_sessions": self.max_sessions,
            "created_sessions": sum(1 for s in self._sessions if s is not None),
            "in_use_sessions": sum(1 for u in self._in_use if u),
            "state": self.state,
            "idle_seconds": round(time.time() - self.last_active_time, 1),
            "providers": providers,
            "slots": slots,
        }

    def acquire_session(self):
        """获取可用 session（Semaphore 控制 + 惰性创建），返回 (slot_index, session)。
        异常安全：session 创建失败时自动回滚 _in_use 标记和 Semaphore。"""
        acquired = self._semaphore.acquire(timeout=SESSION_ACQUIRE_TIMEOUT_SECONDS)
        if not acquired:
            raise RuntimeError(f"模型 {self.model_tag} 获取 session 超时 ({SESSION_ACQUIRE_TIMEOUT_SECONDS}s)，可能所有 slot 被占用且未释放")
        with self._entry_lock:
            self.last_active_time = time.time()
            # 找空闲槽位
            for i in range(self.max_sessions):
                if not self._in_use[i]:
                    self._in_use[i] = True
                    if self._sessions[i] is None:
                        try:
                            device_type_upper = self.shared_pool.device_type.upper()

                            # 1. NPU 分支
                            if device_type_upper in ("RKNPU", "NPU"):
                                # 优先复用原卡：释放时不清 _gpu_ids，重建时回到之前分配的核心
                                if self._gpu_ids[i] is None or self._gpu_ids[i] >= self.shared_pool.device_cores:
                                    core_id = self.shared_pool._pick_npu_core()
                                else:
                                    core_id = self._gpu_ids[i]
                                logger.info(f"创建模型 {self.model_tag} session (slot {i}, core {core_id})")
                                with self.shared_pool._acl_io_lock:
                                    session = self.session_fac(self.model_config, self.device_type, str(core_id))
                                self._sessions[i] = session
                                self._gpu_ids[i] = core_id

                            # 2. CPU 分支（不涉及 GPU 计数）
                            elif device_type_upper == "CPU":
                                logger.info(f"创建模型 {self.model_tag} session (slot {i}) on CPU")
                                with self.shared_pool._acl_io_lock:
                                    session = self.session_fac(self.model_config, self.device_type, "0")  # device_id 传 "0" 或空
                                self._sessions[i] = session
                                self._gpu_ids[i] = None  # 无 GPU ID

                            # 3. GPU/CUDA 分支
                            else:
                                # 优先复用原卡：释放时不清 _gpu_ids，重建时回到之前分配的卡
                                if self._gpu_ids[i] is None or self._gpu_ids[i] >= self.shared_pool.device_cores:
                                    gpu_id = self.shared_pool._pick_gpu()
                                else:
                                    gpu_id = self._gpu_ids[i]
                                logger.info(f"创建模型 {self.model_tag} session (slot {i}, GPU {gpu_id})")
                                with self.shared_pool._acl_io_lock:
                                    session = self.session_fac(self.model_config, self.device_type, str(gpu_id))
                                self._sessions[i] = session
                                self._gpu_ids[i] = gpu_id
                                self.shared_pool._gpu_session_counts[gpu_id] += 1
                            self.state = "active"
                        except Exception:
                            # session 创建失败：回滚 _in_use 和 Semaphore，避免 slot 永久泄漏
                            self._in_use[i] = False
                            self._semaphore.release()
                            logger.error(f"模型 {self.model_tag} slot {i} session 创建失败，已回滚")
                            raise
                    else:
                        # [CANN 竞态修复 ②] session 健康检查: ACL 竞态可能损坏已有 session
                        # (input_buffer_sizes 被清空), 使用前校验, 坏了就地重建而非报错
                        existing = self._sessions[i]
                        if (hasattr(existing, 'input_buffer_sizes')
                                and len(existing.input_buffer_sizes) == 0):
                            logger.warning(
                                f"模型 {self.model_tag} slot {i} session 健康检查失败"
                                f"(input_buffer_sizes 为空, CANN 竞态损坏), 就地重建")
                            try:
                                with self.shared_pool._acl_io_lock:
                                    _release_session(existing)
                            except Exception:
                                pass
                            self._sessions[i] = None
                            # 走下面的创建路径重建
                            try:
                                device_type_upper = self.shared_pool.device_type.upper()
                                if device_type_upper in ("RKNPU", "NPU"):
                                    core_id = self._gpu_ids[i] if (
                                        self._gpu_ids[i] is not None
                                        and self._gpu_ids[i] < self.shared_pool.device_cores
                                    ) else self.shared_pool._pick_npu_core()
                                    with self.shared_pool._acl_io_lock:
                                        session = self.session_fac(self.model_config, self.device_type, str(core_id))
                                    self._sessions[i] = session
                                    self._gpu_ids[i] = core_id
                                else:
                                    gpu_id = self._gpu_ids[i] if (
                                        self._gpu_ids[i] is not None
                                        and self._gpu_ids[i] < self.shared_pool.device_cores
                                    ) else self.shared_pool._pick_gpu()
                                    with self.shared_pool._acl_io_lock:
                                        session = self.session_fac(self.model_config, self.device_type, str(gpu_id))
                                    self._sessions[i] = session
                                    self._gpu_ids[i] = gpu_id
                            except Exception as rebuild_err:
                                self._in_use[i] = False
                                self._semaphore.release()
                                logger.error(
                                    f"模型 {self.model_tag} slot {i} session 重建失败: {rebuild_err}")
                                raise
                        else:
                            logger.debug(f"复用模型 {self.model_tag} session (slot {i})")
                    return i, self._sessions[i]
            # Semaphore 已控制上限，理论上不会走到这里
            self._semaphore.release()
            raise RuntimeError(f"模型 {self.model_tag} session 池已满但无空闲槽位")

    def release_session(self, slot_index: int, replace: bool = False):
        """归还 session，释放 Semaphore（幂等：重复释放同一 slot 会被忽略）。
        replace=True 时同时丢弃该 slot 的旧 session（仅在推理线程真正结束后调用），
        下次 acquire 时惰性重建，用于隔离因推理超时可能卡死/损坏的实例。
        销毁在 _entry_lock 内执行，与 acquire 的建模/复用互斥，避免同一 core 上
        边销毁旧 session 边创建新 session 触发 ACL 竞态（偶发空输入 buffer → IndexError）。"""
        with self._entry_lock:
            # 幂等保护：如果 slot 已经不是 in_use 状态，说明已经释放过，跳过
            if not self._in_use[slot_index]:
                logger.warning(f"模型 {self.model_tag} slot {slot_index} 重复释放，忽略（可能由超时分支和正常路径竞态导致）")
                return
            self._in_use[slot_index] = False
            self._semaphore.release()
            if not (replace and self._sessions[slot_index] is not None):
                return
            old_session = self._sessions[slot_index]
            self._sessions[slot_index] = None
            try:
                with self.shared_pool._acl_io_lock:
                    _release_session(old_session)
            except Exception as e:
                logger.error(f"模型 {self.model_tag} slot {slot_index} 释放旧 session 异常: {e}")
            gpu_id = self._gpu_ids[slot_index]
            if gpu_id is not None and gpu_id in self.shared_pool._gpu_session_counts:
                self.shared_pool._gpu_session_counts[gpu_id] -= 1
            logger.warning(f"模型 {self.model_tag} slot {slot_index} 因推理超时丢弃旧 session，下次使用时重建")

    def is_safe_to_release(self):
        """检查是否可安全释放（active + 所有 session 未占用 + 超时）"""
        with self._entry_lock:
            if self.state != "active":
                return False
            elapsed = time.time() - self.last_active_time
            if elapsed <= IDLE_TIMEOUT_SECONDS:
                return False
            for in_use in self._in_use:
                if in_use:
                    return False
            return True

    def release_all_sessions(self):
        """idle monitor 调用：标记 idle；NPU 模式下不真正卸载（CANN 竞态防护）。

        [2026-11-15 CANN 竞态修复] NPU/ACL 场景下 idle 释放改为仅标记不卸载:
        原实现 300s 空闲后调用 _release_session(卸载 .om 文件), 与其他模型的
        execute 并发时触发 ACL 设备级竞态, 导致 get_num_inputs 读到 0,
        后续 execute 报 IndexError: list index out of range (现场 254 次/2天)。
        现在只标记 state=idle, session 保留在 NPU 显存中, 下次请求直接复用
        (零加载延迟, 也消除了 load/unload 与 execute 的竞态窗口)。
        如需真正释放显存(非 NPU 或显存紧张): 设 IDLE_DESTROY_SESSIONS=1。
        """
        import os as _os
        with self._entry_lock:
            if self.state == "idle":
                return
            # 确认所有 session 未占用
            for in_use in self._in_use:
                if in_use:
                    logger.warning(f"模型 {self.model_tag} 有 session 仍被占用，跳过释放")
                    return

            device_type_upper = self.shared_pool.device_type.upper()
            keep_sessions = (
                device_type_upper in ("NPU", "RKNPU")
                and _os.environ.get("IDLE_DESTROY_SESSIONS", "0") != "1"
            )

            if keep_sessions:
                # [NPU 竞态防护] 仅标记 idle, 不卸载 session, 下次请求直接复用
                logger.info(
                    f"模型 {self.model_tag} 空闲超时, 标记 idle 并保留 {sum(1 for s in self._sessions if s is not None)} 个 session"
                    f" (NPU 竞态防护, IDLE_DESTROY_SESSIONS=1 可改为真正卸载)")
                self.state = "idle"
                return

            # 非 NPU 或显式要求卸载: 原有逻辑
            logger.info(f"模型 {self.model_tag} 空闲超时，释放所有 session (idle)")

            for i in range(self.max_sessions):
                if self._sessions[i] is not None:
                    gpu_id = self._gpu_ids[i]
                    logger.info(f"释放模型 {self.model_tag} session (slot {i}, GPU {gpu_id})")
                    session = self._sessions[i]
                    self._sessions[i] = None
                    self._in_use[i] = False
                    # 保留 _gpu_ids[i]：作为该 slot 的分配记忆，重建时复用原卡/核
                    try:
                        with self.shared_pool._acl_io_lock:
                            _release_session(session)
                    except Exception as e:
                        logger.error(f"模型 {self.model_tag} slot {i} session 显式释放异常: {e}")
                    del session
                    if gpu_id is not None and gpu_id in self.shared_pool._gpu_session_counts:
                        self.shared_pool._gpu_session_counts[gpu_id] -= 1

            self.state = "idle"

        gc.collect()
        time.sleep(0.5)

    def active_session_count(self):
        """返回当前存活（非 None）的 session 数"""
        with self._entry_lock:
            return sum(1 for s in self._sessions if s is not None)


class SharedInferencePool:
    """共享推理线程池 + 模型级 session 池管理"""

    def warmup_all_sessions(self) -> dict:
        """预建全部模型的全部 session（acquire→立即 release，复用既有锁语义）。

        背景: session 懒创建在 GPU 模式下单次 2~10s 且全局串行(_acl_io_lock),
        首批并发请求触发多模型同时创建 → 推理线程堵锁 → HTTP 线程耗尽 →
        http_request 立即排队(2026-11 现场 GPU 切换后实测)。预热后请求零创建成本。
        低频巡检模型仍由 idle monitor 按空闲超时照常回收, 回收语义不变。
        """
        t0 = time.time()
        created_slots = 0
        failed = []
        tags = list(self.model_sessions.keys())
        self._warming_up = True
        try:
            for i, tag in enumerate(tags, 1):
                entry = self.model_sessions[tag]
                ok_slots = 0
                # 同时持有全部槽位再统一释放: 逐次 acquire+release 会复用 slot0,
                # 其余槽位永远不会被创建(单测捕获)
                held = []
                try:
                    for _ in range(entry.max_sessions):
                        slot, _sess = entry.acquire_session()
                        held.append(slot)
                        ok_slots += 1
                except Exception as e:
                    logger.warning(f"预热模型 {tag} session 失败(该模型回退懒创建): {e}")
                finally:
                    for slot in held:
                        entry.release_session(slot)
                created_slots += ok_slots
                if ok_slots < entry.max_sessions:
                    failed.append(tag)
                if i % 10 == 0 or i == len(tags):
                    logger.info(f"session 预热进度: {i}/{len(tags)} 模型, 累计 {created_slots} 槽位")
        finally:
            self._warming_up = False
        return {"models": len(tags), "created_slots": created_slots,
                "failed_models": failed, "elapsed": round(time.time() - t0, 1)}

    def runtime_stats(self) -> dict:
        """只读运行时快照(供 /debug 接口): 设备/线程池/各模型 session 状态"""
        tp = self.thread_pool
        try:
            queue_backlog = tp._work_queue.qsize()
        except Exception:
            queue_backlog = None
        return {
            "device_type": self.device_type,
            "device_cores": self.device_cores,
            "thread_pool": {
                "max_workers": tp._max_workers,
                "threads_alive": len(getattr(tp, "_threads", [])),
                "queue_backlog": queue_backlog,
            },
            "models": {tag: entry.status() for tag, entry in self.model_sessions.items()},
        }

    def __init__(self, device_type: str = "CPU", device_cores: int = 1):
        self.model_sessions: Dict[str, ModelSessionEntry] = {}
        self.device_type: str = device_type
        self.device_cores: int = device_cores
        self._lock = threading.Lock()
        # ACL 模型加载/卸载串行锁：多个模型条目可能共用同一 NPU 设备，
        # 并发 load_from_file / unload 会触发 ACL 竞态，导致新 session 读到 0 个输入
        # （空 input buffer → execute 时 IndexError）。加载/卸载低频，全局串行成本可忽略
        self._acl_io_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._gpu_session_counts: Dict[int, int] = {}  # device_id -> 当前存活 session 数
        self._npu_core_idx = 0
        self._npu_core_lock = threading.Lock()
        self._idle_monitor_thread = None
        self._idle_monitor_started = False
        # [session 预热] 预热进行中 idle monitor 暂停释放, 避免 GPU 下预热耗时
        # 超过 IDLE_TIMEOUT 时"边预热边回收"空转
        self._warming_up = False
        self.depend_map = {}

        self.thread_pool = ThreadPoolExecutor(
            max_workers=WORKER_POOL_SIZE,
            thread_name_prefix="infer_shared"
        )

    def _init_gpu_counts(self):
        """初始化 GPU 卡计数表（仅 NVIDIA/AMD 多卡 GPU 使用）"""
        if self.device_type.lower() in ("cuda", "gpu"):
            for i in range(self.device_cores):
                self._gpu_session_counts[i] = 0

    def _pick_npu_core(self) -> int:
        """Round-robin 选 NPU core，均匀分散到 device_cores 个核心"""
        with self._npu_core_lock:
            core = self._npu_core_idx % self.device_cores
            self._npu_core_idx += 1
            return core

    def _pick_gpu(self) -> int:
        """动态选 session 数最少的 GPU 卡"""
        with self._gpu_lock:
            if not self._gpu_session_counts:
                return 0
            min_count = min(self._gpu_session_counts.values())
            candidates = [id for id, cnt in self._gpu_session_counts.items() if cnt == min_count]
            return random.choice(candidates)

    def set_depend_map(self, depend_map: Dict[str, List[str]]):
        self.depend_map = depend_map

    def _start_idle_monitor(self):
        if self._idle_monitor_started:
            return
        self._idle_monitor_started = True

        def _idle_monitor_loop():
            logger.info(f"空闲超时监控启动，超时: {IDLE_TIMEOUT_SECONDS}s，间隔: {IDLE_CHECK_INTERVAL}s")
            while True:
                time.sleep(IDLE_CHECK_INTERVAL)
                try:
                    if self._warming_up:
                        continue  # session 预热进行中, 暂停回收
                    with self._lock:
                        entries = list(self.model_sessions.values())

                    for entry in entries:
                        if not entry.is_safe_to_release():
                            continue

                        # 依赖感知：如果有依赖者仍 active，跳过
                        dependents_active = False
                        for other_entry in entries:
                            if other_entry.model_tag == entry.model_tag:
                                continue
                            with other_entry._entry_lock:
                                if other_entry.state != "active":
                                    continue
                            depends = self.depend_map.get(other_entry.model_tag, [])
                            if entry.model_tag in depends:
                                dependents_active = True
                                break

                        if dependents_active:
                            logger.info(f"模型 {entry.model_tag} 空闲超时，但有依赖者仍 active，跳过释放")
                            continue

                        entry.release_all_sessions()
                except Exception as e:
                    logger.error(f"空闲超时监控异常: {str(e)}")

        self._idle_monitor_thread = threading.Thread(
            target=_idle_monitor_loop, daemon=True, name="idle_monitor"
        )
        self._idle_monitor_thread.start()

    def register_model(self, model_config: ModelConfigDTO):
        with self._lock:
            if model_config.tag in self.model_sessions:
                logger.warning(f"模型 {model_config.tag} 已存在，将被覆盖")
                old_entry = self.model_sessions[model_config.tag]
                old_entry.release_all_sessions()

            session_fac = model_config.inferencer.inference_class_type().create_inference_session

            entry = ModelSessionEntry(
                model_config, session_fac, model_config.sessions,
                self.device_type, self
            )
            self.model_sessions[model_config.tag] = entry
            logger.info(f"注册模型 {model_config.tag}, sessions: {model_config.sessions}")

        self._start_idle_monitor()

    @contextmanager
    def session_context(self, model_tag: str):
        """context manager: acquire → yield session → release"""
        entry = self.model_sessions.get(model_tag)
        if not entry:
            raise ValueError(f"模型 {model_tag} 未注册")

        slot_index, session = entry.acquire_session()
        try:
            yield session
        finally:
            entry.release_session(slot_index)

    def submit_batch(self, fn: Callable, iterable: List[Any]):
        """提交所有 item 到共享线程池，等待结果（带超时保护）"""
        futures = [self.thread_pool.submit(fn, item) for item in iterable]
        results = []
        for f in futures:
            try:
                result = f.result(timeout=INFERENCE_TASK_TIMEOUT_SECONDS)
                results.append(result)
            except concurrent.futures.TimeoutError:
                logger.error(f"推理任务超时 ({INFERENCE_TASK_TIMEOUT_SECONDS}s)，取消并跳过")
                f.cancel()
                results.append(None)
        return results

    def shutdown_all(self, wait=True):
        logger.info("关闭共享推理线程池")
        with self._lock:
            for entry in self.model_sessions.values():
                entry.release_all_sessions()
            self.model_sessions.clear()
        self.thread_pool.shutdown(wait=wait)

    def shutdown_model(self, model_tag: str, wait=True):
        entry = self.model_sessions.get(model_tag)
        if entry:
            entry.release_all_sessions()
            with self._lock:
                del self.model_sessions[model_tag]
            logger.info(f"已移除模型 {model_tag}")


inference_pool_manager = SharedInferencePool()