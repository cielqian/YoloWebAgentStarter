import os
import ssl
import threading
import time
from ftplib import FTP, FTP_TLS
from typing import Optional
from contextlib import contextmanager
from dataclasses import dataclass
from collections import deque
from utils.logger_utils import LoggerUtils
import certifi

logger = LoggerUtils.get_logger(__name__)


@dataclass
class FTPConnectionConfig:
    """FTP/FTPS 连接配置"""
    host: str
    port: int
    username: str
    password: str
    use_ftps: bool = True
    timeout: int = 4
    ssl_context: Optional[ssl.SSLContext] = None

    def __hash__(self):
        """用于字典 key（每个配置唯一）"""
        return hash((self.host, self.port, self.use_ftps, self.timeout))


class FTPConnection:
    """连接池中的连接（包装）"""
    def __init__(self, config: FTPConnectionConfig):
        self.config = config
        self._ftp = None
        self._last_used = time.time()
        self._created = time.time()
        self._in_use = False  # 标记是否正在使用（连接池管理）  

    def connect(self):
        """创建实际连接"""
        if self._ftp:
            return
        if self.config.use_ftps:
            self._ftp = FTP_TLS()
            self._ftp.connect(
                self.config.host,
                self.config.port,
                self.config.timeout,
                context=self.config.ssl_context
            )
            context = ssl.create_default_context(cafile=certifi.where())
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            self._ftp.context = context
            self._ftp.auth()
            self._ftp.login(self.config.username, self.config.password)
            self._ftp.prot_p()


        else:
            logger.info(
                f"ftp 连接信息 host:{self.config.host}, port:{self.config.port}, username:{self.config.username}")

            self._ftp = FTP()
            self._ftp.connect(
                self.config.host,
                self.config.port,
                self.config.timeout
            )
            self._ftp.login(
                self.config.username,
                self.config.password,
            )
        self._created = time.time()
        self._last_used = time.time()

    @property
    def ftp(self):
        """获取底层 FTP 对象"""
        return self._ftp

    def download(self, remote_path: str) -> bytes:
        """从 FTP 服务器下载文件并返回字节数据"""
        from io import BytesIO
        bio = BytesIO()
        self.ftp.retrbinary(f"RETR {remote_path}", bio.write)
        return bio.getvalue()

    @property
    def last_used(self):
        """最后使用时间"""
        return self._last_used

    def close(self):
        """关闭连接"""
        if self._ftp:
            try:
                self._ftp.quit()
            except Exception as e:
                logger.warning(f"Error closing FTP connection: {e}")
            self._ftp = None

    def is_alive(self):
        """检查连接是否存活"""
        if not self._ftp:
            return False
        try:
            # 发送空命令测试连通性（无副作用）
            self._ftp.voidcmd("NOOP")
            return True
        except Exception:
            return False

    def __enter__(self):
        """上下文管理器支持"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器支持（自动归还连接）"""
        self.close()


class FTPClient:
    """连接池式 FTP/FTPS 客户端（生产级）"""
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        use_ftps: bool = True,
        timeout: int = 4,
        max_connections: int = 10,
        min_connections: int = 0,  # 初始预建连接数（预热）
        pool_timeout: float = 10.0,  # 10 秒获取连接超时
        pool_idle_timeout: float = 600.0,  # 10 分钟无操作回收
        keep_alive: bool = False,  # TCP keepalive（探测连接是否存活）
        keep_alive_idle: int = 60,  # idle 时间
        keep_alive_interval: int = 10,  # 探测间隔
        keep_alive_count: int = 5,  # 失败次数
        health_check_interval: float = 5.0,  # 健康检查间隔（自动清理失效连接）
    ):
        """
        初始化连接池式 FTP/FTPS 客户端
        :param host: FTP 主机
        :param port: 端口
        :param username: 用户名
        :param password: 密码
        :param use_ftps: 是否 FTPS（加密）
        :param timeout: 连接超时（同时作用于下载时 socket 读写）
        :param max_connections: 最大连接数（池大小）
        :param min_connections: 初始预建连接数（启动时即登录，避免首次请求延迟）
        :param pool_timeout: 获取连接超时
        :param pool_idle_timeout: 连接空闲回收时间
        :param keep_alive: 是否启用 keepalive（TCP 探测）
        :param keep_alive_idle: keepalive idle 时间
        :param keep_alive_interval: keepalive 探测间隔
        :param keep_alive_count: keepalive 失败次数
        :param health_check_interval: 健康检查间隔（秒）
        """
        # 配置（从环境变量读取）
        self._config = FTPConnectionConfig(
            host=host or os.environ.get("FTP_HOST") or "10.120.15.33",
            port=port or int(os.environ.get("FTP_PORT", "10021")),
            username=username or os.environ.get("FTP_USERNAME", "ftp_user"),
            password=password or os.environ.get("FTP_PASSWORD", "G@ldwind@132"),
            use_ftps=use_ftps,
            timeout=timeout,
        )
        # 连接池（双端队列 + 线程安全）
        self._pool: deque = deque()
        self._pool_lock = threading.Lock()  # 保护池操作
        self._max_connections = max_connections
        self._total_connections = 0  # 追踪总连接数（池中 + 借出）
        self._pool_timeout = pool_timeout
        self._pool_idle_timeout = pool_idle_timeout
        self._keep_alive = keep_alive
        self._keep_alive_idle = keep_alive_idle
        self._keep_alive_interval = keep_alive_interval
        self._keep_alive_count = keep_alive_count
        self._health_check_interval = health_check_interval
        self._keepalive_timer = None  # 异步定时器（清理空闲连接）
        self._closed = False  # 优雅关闭标志

        # 启动后台清理线程（定期检查空闲连接）
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_idle_connections,
            daemon=True  # 守护线程（主进程退出时一起退出）
        )
        self._cleanup_thread.start()

        # 预热连接池：初始预建 min_connections 个已登录连接，避免首次请求延迟
        self._min_connections = min(min_connections, max_connections)
        if self._min_connections > 0:
            self._warmup_pool(self._min_connections)

        logger.info(
            f"Initialized FTPClient pool "
            f"(host={self._config.host}:{self._config.port}, "
            f"use_ftps={self._config.use_ftps}, "
            f"min_connections={self._min_connections}, "
            f"max_connections={self._max_connections})"
        )

    def _warmup_pool(self, count: int):
        """预热连接池：预先创建 count 个已登录连接
        :param count: 预建连接数
        """
        success = 0
        for i in range(count):
            try:
                conn = self._create_connection()
                with self._pool_lock:
                    self._pool.append(conn)
                    self._total_connections += 1
                success += 1
                logger.info(f"Warmed up FTP connection {i + 1}/{count}")
            except Exception as e:
                logger.warning(f"Failed to warm up FTP connection {i + 1}/{count}: {e}")
        logger.info(f"FTP pool warmup complete: {success}/{count} connections ready")

    def _create_connection(self) -> FTPConnection:
        """创建新连接
        :return: 新建的 FTPConnection
        """
        connection = FTPConnection(self._config)
        connection.connect()
        return connection

    def _get_connection(self, timeout: Optional[float] = None) -> FTPConnection:
        """获取连接（核心方法）
        :param timeout: 超时
        :return: 连接
        :raises: TimeoutError: 获取连接超时
        :raises: RuntimeError: 客户端已关闭
        """
        start_time = time.time()
        while True:
            with self._pool_lock:
                if self._closed:
                    raise RuntimeError("FTPClient is closed")
                # 1. 尝试从池中获取可用连接（先进先出）
                while self._pool:
                    conn = self._pool.popleft()
                    # 检查连接存活性（健康检查）
                    if conn and conn.is_alive():
                        conn._last_used = time.time()
                        return conn
                    else:
                        # 丢弃失效连接
                        self._total_connections -= 1
                        try:
                            conn.close()
                        except:
                            pass
            # 2. 如果池空且连接数未达上限，创建新连接
            with self._pool_lock:
                can_create = self._total_connections < self._max_connections
            if can_create:
                with self._pool_lock:
                    self._total_connections += 1
                try:
                    connection = self._create_connection()
                    logger.info(f"Created new FTP connection to {self._config.host}")
                    return connection
                except Exception:
                    with self._pool_lock:
                        self._total_connections -= 1
                    raise
            # 3. 池空且达上限 → 等待连接释放
            elapsed = time.time() - start_time
            remaining = (timeout or self._pool_timeout) - elapsed
            if remaining <= 0:
                raise TimeoutError(f"Failed to get FTP connection in {self._pool_timeout}s")
            # 等待连接释放（超时后重试）
            try:
                time.sleep(min(0.1, remaining))  # 短暂等待（避免忙等）
            except InterruptedError:
                raise TimeoutError(
                    f"Failed to get FTP connection in {self._pool_timeout}s"
                )

    def get_connection(self, timeout: Optional[float] = None) -> FTPConnection:
        """
        获取连接（线程安全包装）
        :param timeout: 超时
        :return: 连接
        """
        return self._get_connection(timeout=timeout)

    def download_file(self, remote_path: str) -> bytes:
        with self.connection_context() as conn:
            return conn.download(remote_path)

    def pool_stats(self) -> dict:
        """只读连接池快照(供 /debug 接口)"""
        with self._pool_lock:
            return {
                "idle_in_pool": len(self._pool),
                "total_connections": self._total_connections,
                "max_connections": self._max_connections,
                "min_connections": self._min_connections,
                "closed": self._closed,
            }

    def return_connection(self, connection: FTPConnection):
        """
        归还连接到池（非阻塞）
        :param connection: 连接
        """
        if self._closed:
            connection.close()
            with self._pool_lock:
                self._total_connections -= 1
            return
        with self._pool_lock:
            self._pool.append(connection)

    @contextmanager
    def connection_context(self, timeout: Optional[float] = None):
        """
        上下文管理器（自动归还连接）
        :param timeout: 超时
        :return: 连接
        """
        connection = self.get_connection(timeout=timeout)
        try:
            yield connection
        finally:
            self.return_connection(connection)

    def _cleanup_idle_connections(self):
        """后台线程：定期清理空闲连接（保留 min_connections 个预热连接）"""
        while not self._closed:
            try:
                with self._pool_lock:
                    idle_threshold = time.time() - self._pool_idle_timeout
                    to_keep = deque()
                    for conn in self._pool:
                        # 保留 min_connections 个连接（即使空闲也不回收，只检查存活性）
                        keep_alive_count = len(to_keep)
                        if keep_alive_count < self._min_connections:
                            if conn and conn.is_alive():
                                to_keep.append(conn)
                            else:
                                self._total_connections -= 1
                                try:
                                    conn.close()
                                except:
                                    pass
                        elif conn and conn.is_alive() and conn.last_used >= idle_threshold:
                            to_keep.append(conn)
                        else:
                            self._total_connections -= 1
                            try:
                                conn.close()
                            except:
                                pass
                    self._pool = to_keep
            except Exception as e:
                logger.warning(
                    f"Error cleaning FTP pool: {e}.")
            try:
                time.sleep(self._health_check_interval)
            except InterruptedError:
                return

    def close(self):
        """关闭所有连接（优雅）"""
        self._closed = True
        if self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=2)
        # 关闭池中所有连接
        with self._pool_lock:
            while self._pool:
                conn = self._pool.popleft()
                try:
                    conn.close()
                except Exception:
                    pass
            self._total_connections = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
