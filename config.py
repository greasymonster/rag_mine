"""项目路径和模型服务配置。

路径均以本文件所在目录为基准，与运行命令时的工作目录无关。
模型服务可通过环境变量配置，避免将 API 密钥写入代码。
"""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
LOG_DIR = PROJECT_ROOT / "log"
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"

# MinerU：从输入目录读取 PDF，解析结果写入输出目录。
MINERU_INPUT_DIR = INPUT_DIR
MINERU_OUTPUT_DIR = OUTPUT_DIR / "mineru"
# MinerU 3.4.5 解析后端。
MINERU_BACKEND = "pipeline"

# 后续处理阶段的文件位置。
CHUNK_OUTPUT_PATH = OUTPUT_DIR / "chunks.json"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 90
DENSE_INDEX_DIR = OUTPUT_DIR / "dense_index"
BM25_INDEX_DIR = OUTPUT_DIR / "bm25_index"
MILVUS_URI = OUTPUT_DIR / "rag.db"
MILVUS_COLLECTION = "rag_documents"
MILVUS_BM25_STATS_COLLECTION = "rag_bm25_stats"

# 使用 OpenAI 兼容接口时填写服务地址、密钥及对应模型名。
LLM_BASE_URL = os.getenv("RAG_LLM_BASE_URL")
LLM_API_KEY = os.getenv("RAG_LLM_API_KEY")
LLM_MODEL = os.getenv("RAG_LLM_MODEL")
# 默认直连生成模型；需要使用系统代理时设置为 true。
LLM_TRUST_ENV = os.getenv("RAG_LLM_TRUST_ENV", "false").strip().lower() in ("1", "true", "yes", "on")

EMBEDDING_BASE_URL = os.getenv("RAG_EMBEDDING_BASE_URL")
EMBEDDING_API_KEY = os.getenv("RAG_EMBEDDING_API_KEY")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL")

RERANK_BASE_URL = os.getenv("RAG_RERANK_BASE_URL")
RERANK_API_KEY = os.getenv("RAG_RERANK_API_KEY")
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")

# 检索、融合与重排参数。
DENSE_TOP_K = 10
BM25_TOP_K = 10
RERANK_TOP_K = 5
RRF_K = 60

