import os
import time
from threading import RLock
from typing import Dict, Tuple

import cv2
import numpy as np

from utils.logger_utils import LoggerUtils

logger = LoggerUtils.get_logger(__name__)

# 帧差缓存上限：超过后强制清空，避免 object_id 不断增长导致进程内缓存无限膨胀
FRAME_DIFF_CACHE_MAX = int(os.environ.get("FRAME_DIFF_CACHE_MAX", "5000"))


class FrameDiffFilter:
    """
    帧差对比过滤器（进程内内存缓存）。

    """

    _frame_cache: Dict[str, Tuple[bytes, Tuple[int, int], float]] = {}
    _lock = RLock()

    @classmethod
    def check_and_update(
        cls,
        object_id: str,
        img_bgr: np.ndarray,
        threshold: int = 15,
        cache_ttl: int = 3600,
    ) -> bool:
        """
        对当前帧与内存缓存的上一帧进行帧差比较，并将当前帧写回缓存。

        Args:
            object_id: 业务对象 ID，用作内存缓存 Key 的唯一标识。
            img_bgr: 当前帧（BGR 格式的 numpy 数组）。
            threshold: 像素平均差值阈值，超过则认为画面有变化。
            cache_ttl: 内存缓存过期时间（秒）。

        Returns:
            True  — 画面未发生明显变化，建议跳过推理。
            False — 画面有变化（或首次处理），应正常推理。
        """
        now = time.time()
        gray_current = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        current_shape = (int(gray_current.shape[0]), int(gray_current.shape[1]))
        cache_key = str(object_id)

        try:
            with cls._lock:
                cls._clear_expired(now)
                prev_item = cls._frame_cache.get(cache_key)

                should_skip = False
                if prev_item is not None:
                    prev_gray_bytes, prev_shape, expire_at = prev_item
                    if expire_at > now and prev_shape == current_shape:
                        prev_gray = np.frombuffer(prev_gray_bytes, dtype=np.uint8).reshape(prev_shape)
                        diff = cv2.absdiff(prev_gray, gray_current)
                        mean_diff = np.sum(diff) / (diff.shape[0] * diff.shape[1])
                        has_change = mean_diff > threshold
                        if not has_change:
                            should_skip = True
                            logger.info(
                                f"[FrameDiffFilter] object_id={object_id} "
                                f"帧差均值={mean_diff:.4f} 未超过阈值({threshold})，跳过推理"
                            )
                    elif prev_shape != current_shape:
                        logger.info(
                            f"[FrameDiffFilter] object_id={object_id} "
                            f"缓存帧尺寸{prev_shape}与当前帧尺寸{current_shape}不一致，正常推理"
                        )

                cls._frame_cache[cache_key] = (
                    gray_current.tobytes(),
                    current_shape,
                    now + cache_ttl,
                )
                return should_skip
        except Exception as e:
            logger.warning(
                f"[FrameDiffFilter] 内存缓存操作失败，跳过帧差过滤，正常推理: {e}"
            )
            return False

    @classmethod
    def clear(cls):
        """清空所有内存帧缓存。"""
        with cls._lock:
            cls._frame_cache.clear()

    @classmethod
    def _clear_expired(cls, now: float):
        expired_keys = [key for key, item in cls._frame_cache.items() if item[2] <= now]
        for key in expired_keys:
            cls._frame_cache.pop(key, None)
        # 超上限强制清空，防止长跑后缓存无限累积（object_id 单调增长时 TTL 清不到）
        if len(cls._frame_cache) > FRAME_DIFF_CACHE_MAX:
            logger.warning(
                f"[FrameDiffFilter] 缓存条目 {len(cls._frame_cache)} 超过上限 "
                f"{FRAME_DIFF_CACHE_MAX}，强制清空"
            )
            cls._frame_cache.clear()
