import os
import threading
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import QueuePool
from dotenv import load_dotenv
import logging


logger = logging.getLogger(__name__)


class _DBPool:
    _instance_lock = threading.Lock()
    _engine: Optional[Engine] = None

    def __init__(self) -> None:
        load_dotenv()

    def get_engine(self) -> Engine:
        if self._engine is not None:
            return self._engine
        with self._instance_lock:
            if self._engine is not None:
                return self._engine
            database_url = os.getenv("DATABASE_URL")
            if not database_url:
                raise RuntimeError("DATABASE_URL 未设置，请在环境变量或 .env 中配置")
            self._engine = create_engine(
                database_url,
                poolclass=QueuePool,
                pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
                max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
                pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
                pool_pre_ping=True,
                future=True,
                echo=os.getenv("SQLALCHEMY_ECHO", "0") == "1",
            )
            logger.info("SQLAlchemy Engine 已创建（带连接池）")
            return self._engine


_pool: Optional[_DBPool] = None
_pool_lock = threading.Lock()


def get_db_pool() -> _DBPool:
    global _pool
    if _pool is not None:
        return _pool
    with _pool_lock:
        if _pool is None:
            _pool = _DBPool()
        return _pool
