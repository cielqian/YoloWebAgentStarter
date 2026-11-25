import os
import redis
from utils.logger_utils import LoggerUtils

logger = LoggerUtils.get_logger(__name__)


class RedisUtils:
    """Redis 连接工具类（单例模式）"""
    _pool = None

    @classmethod
    def _get_pool(cls):
        if cls._pool is None:
            host = os.environ.get('REDIS_HOST', '127.0.0.1')
            port = int(os.environ.get('REDIS_PORT', 6379))
            db = int(os.environ.get('REDIS_DB', 0))
            password = os.environ.get('REDIS_PASSWORD', None)
            cls._pool = redis.ConnectionPool(
                host=host,
                port=port,
                db=db,
                password=password,
                max_connections=10,
                decode_responses=False
            )
            logger.info(f"Redis 连接池初始化: {host}:{port} db={db}")
        return cls._pool

    @classmethod
    def get_client(cls):
        """获取 Redis 客户端实例"""
        return redis.Redis(connection_pool=cls._get_pool())
