# RAG Mine

[中文](readme_CN.md) | English

RAG Mine is a Python retrieval-augmented question answering project for PDF documents. It parses PDFs with MinerU, builds a local Milvus Lite index, and answers questions using dense and BM25 retrieval.

## How it works

1. **Ingest:** MinerU parses PDFs; the resulting content is split into chunks and encoded as dense and BM25 vectors. The vectors and BM25 statistics are stored in Milvus Lite.
2. **Answer:** An LLM rewrites the question. Dense and BM25 search results are combined using reciprocal rank fusion (RRF), optionally reranked, and supplied to the LLM to generate an answer with numbered references.

If reranking fails, retrieval falls back to the RRF ranking. If no passages are found, the application reports that it cannot answer from the documents.

## Requirements

- Python 3.12 (the environment noted in `requirements.txt`).
- Dependencies in `requirements.txt`, including MinerU 3.4.5 and Milvus Lite. MinerU's `mineru` command must be available in the active environment; its model resources and system requirements depend on the installation.
- An OpenAI-compatible chat completion service and an OpenAI-compatible embedding service. The same embedding model should be used to build and query an index.
- Optional: a vLLM-compatible rerank service exposing `POST /rerank` relative to its configured base URL.

## Quick start

Run the following from the project root. The activation command below is for PowerShell on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env_example .env
```

Edit `.env` with your service URLs, API keys, and model names. For local services that do not authenticate, the chat and embedding clients still require a nonempty API key value; use a placeholder if the service accepts one. Do not commit real credentials.

| Variables | Purpose |
| --- | --- |
| `RAG_LLM_BASE_URL`, `RAG_LLM_API_KEY`, `RAG_LLM_MODEL` | Chat service for query rewriting and answering |
| `RAG_EMBEDDING_BASE_URL`, `RAG_EMBEDDING_API_KEY`, `RAG_EMBEDDING_MODEL` | Embedding service for indexing and search |
| `RAG_RERANK_BASE_URL`, `RAG_RERANK_MODEL` | Optional rerank service and model |
| `RAG_RERANK_API_KEY` | Optional bearer token for reranking |
| `RAG_LLM_TRUST_ENV` | Set to `true` to let the chat client use environment proxy settings; defaults to `false` |

The rerank model defaults to `BAAI/bge-reranker-base` if the variable is absent. Set a nonempty model explicitly when configuring the rerank service, since `.env_example` contains an empty value.

Create `data/input/` if necessary and place PDF files directly in it. Then build the index:

```powershell
python pipeline.py
```

**Rebuilding replaces the existing Milvus collections** with the documents from the current input directory. Keep all PDFs you want indexed in that directory before running the pipeline again. MinerU also overwrites matching parsing results.

Start the question-answering terminal:

```powershell
python main.py
```

Enter a question and press Enter. Type `exit` or `quit` to leave. The terminal does not retain conversation history between questions.

## Python API

```python
from pipeline import run_pipeline
from main import ask_question

index_result = run_pipeline()
result = ask_question("What does the document describe?")
print(result["answer"])
print(result["retrieval"])
```

`run_pipeline()` accepts optional paths and returns counts and output locations. `ask_question()` returns the original query, rewritten query, retrieval results, and answer; its optional `history` argument accepts a chronological list of `{"role": "user" | "assistant", "content": "..."}` messages for query rewriting. See the function signatures for client and logging options.

## Project layout

```text
main.py                 Interactive Q&A and ask_question()
pipeline.py             PDF ingestion and index rebuilding
config.py               Paths, model settings, and retrieval parameters
script/                 Parsing, chunking, indexing, retrieval, and generation
data/input/             Input PDFs
data/output/mineru/     MinerU output
data/output/chunks.json Chunked documents
data/output/rag.db/     Local Milvus Lite data
log/                    Dated runtime logs
```

Paths are resolved relative to the project root. Chunk sizes and retrieval limits can be adjusted in `config.py`. Logs, generated data, input documents, and `.env` may contain private information; review them before sharing. Troubleshooting details are recorded in the dated `log/` directory, including `exception.log` and `document.log`.
