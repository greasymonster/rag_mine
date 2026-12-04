"""稠密向量检索；python -m script.retriver.dense_retriver。"""

# 支持直接运行脚本及使用 python -m 运行。
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import config
from script.embedding.dense_emb import encode_texts
from script.retriver.common import open_db, search_vectors, validate
from script.run_logging import RunLogs


def dense_search(query, *, top_k=None, uri=None, client=None, logs=None):
    top_k = config.DENSE_TOP_K if top_k is None else top_k
    validate(query, top_k)
    if logs is None:
        with RunLogs() as owned:
            return dense_search(query, top_k=top_k, uri=uri, client=client, logs=owned)
    try:
        vector = encode_texts([query], client=client, logs=logs)[0]
        db = open_db(uri)
        try:
            result = search_vectors(db, 'dense_vector', vector, 'COSINE', top_k)
        finally:
            db.close()
        logs['retrieval'].info('dense 检索完成：请求=%d，返回=%d', top_k, len(result))
        return result
    except Exception:
        logs['exception'].exception('dense 检索失败')
        raise


if __name__ == '__main__':
    query = '请输入查询内容'
    print(json.dumps(dense_search(query), ensure_ascii=False, indent=2))
