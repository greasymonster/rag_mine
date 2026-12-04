"""为一次流水线运行创建分类日志。"""

from datetime import datetime
import logging
from pathlib import Path
from uuid import uuid4

if __package__ and "." in __package__:
    from ..config import LOG_DIR
else:
    from config import LOG_DIR


class RunLogs:
    """同一实例可传给流水线的各个阶段；退出时关闭所有文件句柄。"""

    CATEGORIES = {
        "system": "system.log",
        "document": "document.log",
        "retrieval": "retrieval.log",
        "generation": "generation.log",
        "exception": "exception.log",
    }

    def __init__(self, root=None):
        now = datetime.now()
        self.path = Path(root if root is not None else LOG_DIR) / now.strftime("%Y-%m-%d")
        self.path.mkdir(parents=True, exist_ok=True)
        self.loggers = {}
        for category, filename in self.CATEGORIES.items():
            logger = logging.getLogger(f"rag_mine.{uuid4().hex}.{category}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            handler = logging.FileHandler(self.path / filename, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            self.loggers[category] = logger

    def __getitem__(self, category):
        return self.loggers[category]

    def close(self):
        for logger in self.loggers.values():
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
