from loguru import logger
import sys
import os


class LoggerUtils:
    _initialized = False

    @staticmethod
    def init_logger(log_dir=None):
        if LoggerUtils._initialized:
            return

        if log_dir is None:
            log_dir = os.environ.get('LOG_DIR', './logs')

        log_dir_abs = log_dir if os.path.isabs(log_dir) else os.path.join(os.getcwd(), log_dir)
        if not os.path.exists(log_dir_abs):
            os.makedirs(log_dir_abs, exist_ok=True)

        # [多进程] 按 Worker 分日志文件, 避免 loguru 多进程写同一文件交错/丢日志;
        # 单进程(WORKER_ID 未设置)不加后缀, 文件名与原来完全一致, 向后兼容
        worker_id = os.environ.get('WORKER_ID', '')
        suffix = f'_W{worker_id}' if worker_id else ''

        # 移除默认 handler
        logger.remove()

        # 控制台输出：使用 {name} + {line}
        logger.add(
            sys.stderr,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level="INFO",
        )

        # info 文件：排除 ERROR 及以上（enqueue=True 写盘转到后台线程，避免阻塞事件循环/调用线程）
        info_file = os.path.join(log_dir_abs, f"info_{{time:YYYY-MM-DD}}{suffix}.log")
        logger.add(
            info_file,
            rotation="100 MB",
            retention="10 days",
            encoding="utf-8",
            level="DEBUG",
            filter=lambda record: record["level"].no < 40,
            enqueue=True,
        )

        # error 文件：仅 ERROR 及以上
        error_file = os.path.join(log_dir_abs, f"error_{{time:YYYY-MM-DD}}{suffix}.log")
        logger.add(
            error_file,
            rotation="100 MB",
            retention="10 days",
            encoding="utf-8",
            level="ERROR",
            enqueue=True,
        )

        LoggerUtils._initialized = True

    @staticmethod
    def get_logger(name=None):
        if not LoggerUtils._initialized:
            LoggerUtils.init_logger()
        # 返回一个带 bind 的 logger，指定 module 名（不影响 {name} 字段）
        return logger.bind(module=name or "unknown")

    # 便捷方法（保持原样即可）
    @staticmethod
    def info(msg, **kwargs):
        LoggerUtils.get_logger().info(msg, **kwargs)

    @staticmethod
    def error(msg, **kwargs):
        LoggerUtils.get_logger().error(msg, **kwargs)

    @staticmethod
    def warning(msg, **kwargs):
        LoggerUtils.get_logger().warning(msg, **kwargs)

    @staticmethod
    def debug(msg, **kwargs):
        LoggerUtils.get_logger().debug(msg, **kwargs)