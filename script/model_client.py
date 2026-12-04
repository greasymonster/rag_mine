"""按需调用配置中的 OpenAI 兼容生成和 embedding 服务。"""

from pathlib import Path
import socket
import sys
from urllib.parse import urlsplit, urlunsplit

if __package__ and "." in __package__:
    from .. import config
    from .run_logging import RunLogs
else:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    import config
    from script.run_logging import RunLogs

import httpx
from openai import OpenAI


class ModelClient:
    """分别按需创建客户端；配置在创建实例时从 config.py 读取。"""

    def __init__(self, *, logs=None):
        self._llm_config = (config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL)
        self._llm_trust_env = config.LLM_TRUST_ENV
        self._embedding_config = (config.EMBEDDING_BASE_URL, config.EMBEDDING_API_KEY, config.EMBEDDING_MODEL)
        self._rerank_config = (config.RERANK_BASE_URL, config.RERANK_API_KEY, config.RERANK_MODEL)
        self._rerank_client = None
        self._llm_client = None
        self._embedding_client = None
        self._logs = logs
        self._owns_logs = False

    def _log_client(self, name, settings):
        base_url, _, model = settings
        try:
            parsed = urlsplit(base_url)
            # 不记录 URL 中的用户信息、查询参数或片段。
            host = parsed.netloc.rsplit("@", 1)[-1]
            safe_url = urlunsplit((parsed.scheme, host, parsed.path, "", ""))
        except ValueError:
            safe_url = "<无效地址>"
        for secret in (self._llm_config[1], self._embedding_config[1], self._rerank_config[1]):
            if secret:
                safe_url = safe_url.replace(secret, "[已隐藏]")
                model = model.replace(secret, "[已隐藏]")
        if self._logs is None:
            self._logs = RunLogs()
            self._owns_logs = True
        self._logs["system"].info("模型客户端已初始化：类型=%s，模型=%s，URL=%s", name, model, safe_url)

    @staticmethod
    def _create_client(settings, name, *, trust_env=None):
        base_url, api_key, model = settings
        missing = [field for field, value in (("BASE_URL", base_url), ("API_KEY", api_key),
                                               ("MODEL", model)) if not value or not value.strip()]
        if missing:
            raise ValueError(f"{name} 配置不完整，请设置：" + ", ".join(f"{name}_{field}" for field in missing))
        if trust_env is None:
            return OpenAI(base_url=base_url, api_key=api_key)
        return OpenAI(base_url=base_url, api_key=api_key,
                      http_client=httpx.Client(trust_env=trust_env, timeout=httpx.Timeout(600.0, connect=5.0), follow_redirects=True))

    def get_llm_client(self):
        """返回生成模型的 OpenAI 客户端，不发起网络请求。"""
        if self._llm_client is None:
            self._llm_client = self._create_client(self._llm_config, "LLM", trust_env=self._llm_trust_env)
            self._log_client("LLM", self._llm_config)
        return self._llm_client

    def get_embedding_client(self):
        """返回 embedding 模型的 OpenAI 客户端，不发起网络请求。"""
        if self._embedding_client is None:
            self._embedding_client = self._create_client(self._embedding_config, "EMBEDDING")
            self._log_client("EMBEDDING", self._embedding_config)
        return self._embedding_client

    def get_rerank_client(self):
        """返回按需创建的 vLLM rerank HTTP 客户端。"""
        if self._rerank_client is None:
            base_url, api_key, model = self._rerank_config
            if not base_url or not base_url.strip() or not model or not model.strip():
                raise ValueError("请设置 RAG_RERANK_BASE_URL 和 RAG_RERANK_MODEL")
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            self._rerank_client = httpx.Client(base_url=base_url.rstrip("/") + "/", headers=headers, timeout=30.0)
            self._log_client("RERANK", self._rerank_config)
        return self._rerank_client

    def _check_service(self, name, settings):
        """检查服务地址的 TCP 连接，并记录结果；不改变后续调用的错误处理。"""
        try:
            parsed = urlsplit(settings[0])
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError("无效的服务地址")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            with socket.create_connection((parsed.hostname, port), timeout=5):
                status = "可连接"
        except (OSError, ValueError):
            status = "无法连接"
        message = f"模型服务连接检查：类型={name}，结果={status}（TCP）"
        print(message, flush=True)
        if self._logs is None:
            self._logs = RunLogs()
            self._owns_logs = True
        self._logs["system"].info(message)

    def rerank(self, query, documents, *, top_n):
        """调用 vLLM rerank API 并返回解析后的响应。"""
        client = self.get_rerank_client()
        self._check_service("RERANK", self._rerank_config)
        response = client.post("rerank", json={
            "model": self._rerank_config[2], "query": query, "documents": documents,
            "top_n": top_n, "return_documents": False,
        })
        response.raise_for_status()
        return response.json()

    def chat(self, messages, **kwargs):
        """调用生成模型并返回 SDK 的完整响应；messages 为标准聊天消息列表。"""
        client = self.get_llm_client()
        self._check_service("LLM", self._llm_config)
        return client.chat.completions.create(
            model=self._llm_config[2], messages=messages, **kwargs
        )

    def embed(self, texts, **kwargs):
        """对字符串或字符串列表生成向量，返回 SDK 的完整响应。"""
        client = self.get_embedding_client()
        self._check_service("EMBEDDING", self._embedding_config)
        return client.embeddings.create(
            model=self._embedding_config[2], input=texts, **kwargs
        )

    def close(self):
        """关闭已创建的连接；之后再次调用会重新创建客户端。"""
        for attr in ("_llm_client", "_embedding_client", "_rerank_client"):
            client = getattr(self, attr)
            if client is not None:
                client.close()
                setattr(self, attr, None)
        if self._owns_logs:
            self._logs.close()
            self._logs = None
            self._owns_logs = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
