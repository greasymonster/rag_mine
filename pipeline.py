"""PDF 入库流水线，提供可在其他模块调用的 run_pipeline 接口。"""

from pathlib import Path
from time import perf_counter

import config
from script.chunk import chunk_documents
from script.embedding.build_index import rebuild_index
from script.mineru_parser import parse_pdfs
from script.run_logging import RunLogs

def run_pipeline(*, input_dir=None, mineru_output_dir=None, chunk_output_path=None,
                 milvus_uri=None, batch_size=32, model_client=None, logs=None):
    """解析输入目录的 PDF、分块并全量重建索引，返回各阶段结果。

    model_client 可传入已有 ModelClient，调用方负责其生命周期。
    本次只处理输入目录中的 PDF；成功后同名 Milvus 集合被全量替换。
    失败时抛出异常，调用方可根据日志排查。
    """
    if logs is None:
        with RunLogs() as owned_logs:
            return run_pipeline(input_dir=input_dir, mineru_output_dir=mineru_output_dir,
                                chunk_output_path=chunk_output_path, milvus_uri=milvus_uri,
                                batch_size=batch_size, model_client=model_client, logs=owned_logs)
    input_dir = Path(input_dir if input_dir is not None else config.MINERU_INPUT_DIR)
    mineru_output_dir = Path(mineru_output_dir if mineru_output_dir is not None else config.MINERU_OUTPUT_DIR)
    chunk_output_path = Path(chunk_output_path if chunk_output_path is not None else config.CHUNK_OUTPUT_PATH)
    milvus_uri = str(milvus_uri if milvus_uri is not None else config.MILVUS_URI)
    start = perf_counter()
    stage = "PDF 解析"
    logs["system"].info("流水线开始：输入=%s，Milvus=%s", input_dir, milvus_uri)
    try:
        parsed = parse_pdfs(input_dir, mineru_output_dir, logs=logs)
        # 只分块本次解析的 PDF，避免旧的 MinerU 结果混入本次重建。
        content_files = [path.with_name(path.stem + "_content_list.json") for path in map(Path, parsed)]
        missing = [str(path) for path in content_files if not path.is_file()]
        if missing:
            raise FileNotFoundError("MinerU 未生成 content_list：" + ", ".join(missing))
        stage = "文本分块"
        chunks = chunk_documents(mineru_output_dir, chunk_output_path, logs=logs, content_files=content_files)
        stage = "向量编码和 Milvus 入库"
        count = rebuild_index(chunks, uri=milvus_uri, client=model_client, batch_size=batch_size, logs=logs)
        result = {"pdf_count": len(parsed), "chunk_count": len(chunks), "inserted_count": count,
                  "chunk_path": str(chunk_output_path), "milvus_uri": milvus_uri,
                  "log_dir": str(logs.path)}
        logs["system"].info("流水线完成：PDF=%d，chunk=%d，入库=%d，耗时=%.2f 秒",
                            len(parsed), len(chunks), count, perf_counter() - start)
        return result
    except Exception:
        logs["exception"].exception("流水线失败：阶段=%s，耗时=%.2f 秒", stage, perf_counter() - start)
        raise

if __name__ == "__main__":
    run_pipeline()