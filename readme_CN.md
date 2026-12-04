# RAG Mine

中文 | [English](README.md)

RAG Mine 是一个基于 Python 的 PDF 文档检索增强问答项目。它使用 MinerU 解析 PDF，在本地 Milvus Lite 中建立索引，并结合稠密向量检索和 BM25 检索回答问题。

## 工作流程

1. **文档入库：**MinerU 解析 PDF，内容随后被切分为文本块，并编码为稠密向量和 BM25 向量；向量及 BM25 统计信息保存在 Milvus Lite 中。
2. **检索问答：**大语言模型改写问题；系统分别执行稠密检索和 BM25 检索，使用倒数排名融合（RRF）合并结果，可进一步重排，最后将结果交给模型生成带编号引用的回答。

重排失败时，系统会退回 RRF 排序；没有检索到资料时，会提示无法根据资料回答。

## 环境要求

- Python 3.12（`requirements.txt` 中记录的验证环境）。
- 安装 `requirements.txt` 中的依赖，包括 MinerU 3.4.5 和 Milvus Lite。当前环境需要能调用 `mineru` 命令；MinerU 的模型资源与系统要求取决于其安装方式。
- 支持 OpenAI 兼容接口的聊天模型服务和 embedding 服务。建库与检索应使用同一个 embedding 模型。
- 可选：提供相对于配置的基础地址为 `POST /rerank` 接口的 vLLM 兼容重排服务。

## 快速开始

在项目根目录执行以下命令。虚拟环境激活命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env_example .env
```

编辑 `.env`，填写服务地址、API 密钥和模型名称。聊天和 embedding 客户端要求 API 密钥非空；对于不验证密钥的本地服务，如果服务允许，可以填写占位值。不要提交真实密钥。

| 环境变量 | 用途 |
| --- | --- |
| `RAG_LLM_BASE_URL`、`RAG_LLM_API_KEY`、`RAG_LLM_MODEL` | 用于问题改写和回答生成的聊天服务 |
| `RAG_EMBEDDING_BASE_URL`、`RAG_EMBEDDING_API_KEY`、`RAG_EMBEDDING_MODEL` | 用于建库和检索的 embedding 服务 |
| `RAG_RERANK_BASE_URL`、`RAG_RERANK_MODEL` | 可选的重排服务地址和模型 |
| `RAG_RERANK_API_KEY` | 可选的重排服务 Bearer token |
| `RAG_LLM_TRUST_ENV` | 设为 `true` 时聊天客户端使用环境中的代理设置；默认 `false` |

未设置重排模型变量时，默认值为 `BAAI/bge-reranker-base`。由于 `.env_example` 中该变量为空，配置重排服务时请明确填写非空模型名。

如有必要，先创建 `data/input/`，再将 PDF 文件直接放入该目录。运行入库流程：

```powershell
python pipeline.py
```

**重新建库会替换现有 Milvus 集合**，索引内容以当前输入目录中的 PDF 为准。再次运行前，请将所有需要保留在索引中的 PDF 放在该目录中。MinerU 也会覆盖同名解析结果。

启动终端问答：

```powershell
python main.py
```

输入问题并回车，输入 `exit` 或 `quit` 退出。终端不会在问题之间保留对话历史。

## Python 接口

```python
from pipeline import run_pipeline
from main import ask_question

index_result = run_pipeline()
result = ask_question("文档主要介绍了什么？")
print(result["answer"])
print(result["retrieval"])
```

`run_pipeline()` 支持传入自定义路径，返回数量统计和输出位置。`ask_question()` 返回原始问题、改写结果、检索结果和回答；可通过 `history` 传入按时间顺序排列的 `{"role": "user" | "assistant", "content": "..."}` 消息列表，供问题改写使用。客户端和日志参数详见函数签名。

## 项目结构

```text
main.py                 终端问答与 ask_question()
pipeline.py             PDF 入库与索引重建
config.py               路径、模型配置和检索参数
script/                 解析、分块、建索引、检索和生成模块
data/input/             输入 PDF
data/output/mineru/     MinerU 解析结果
data/output/chunks.json 文档分块结果
data/output/rag.db/     本地 Milvus Lite 数据
log/                    按日期保存的运行日志
```

所有路径均相对于项目根目录。分块大小和检索数量等参数可在 `config.py` 中调整。日志、生成数据、输入文档和 `.env` 可能包含私人信息，分享前请检查。排错信息保存在按日期划分的 `log/` 目录中，包括 `exception.log` 和 `document.log`。
