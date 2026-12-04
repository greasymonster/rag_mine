"""BM25 稀疏检索；python -m script.retriver.bm25_retriver。"""

# 支持直接运行脚本及使用 python -m 运行。
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import config
from script.embedding.bm25_emb import BM25Encoder
from script.retriver.common import open_db, search_vectors, validate
from script.run_logging import RunLogs


def search_with_encoder(db, encoder, query, top_k):
    vector = encoder.encode_queries([query])[0]
    return search_vectors(db, 'sparse_vector', vector, 'IP', top_k) if vector else []


def bm25_search(query, *, top_k=None, uri=None, logs=None):
    top_k = config.BM25_TOP_K if top_k is None else top_k
    validate(query, top_k)
    if logs is None:
        with RunLogs() as owned:
            return bm25_search(query, top_k=top_k, uri=uri, logs=owned)
    try:
        db = open_db(uri)
        try:
            db.load_collection(collection_name=config.MILVUS_BM25_STATS_COLLECTION)
            rows = db.query(collection_name=config.MILVUS_BM25_STATS_COLLECTION,
                            filter='', output_fields=['payload'], limit=2)
            if len(rows) != 1:
                raise ValueError('BM25 统计集合必须包含一条记录')
            payload = rows[0]['payload']
            if payload.get('version') != 1:
                raise ValueError('不支持的 BM25 统计版本')
            encoder = BM25Encoder(payload['k1'], payload['b'], logger=logs['retrieval'])
            encoder.vocabulary, encoder.idf, encoder.avgdl = payload['vocabulary'], payload['idf'], payload['avgdl']
            result = search_with_encoder(db, encoder, query, top_k)
        finally:
            db.close()
        logs['retrieval'].info('BM25 检索完成：请求=%d，返回=%d', top_k, len(result))
        return result
    except Exception:
        logs['exception'].exception('BM25 检索失败')
        raise


if __name__ == '__main__':
    query = '请输入查询内容'
    print(json.dumps(bm25_search(query), ensure_ascii=False, indent=2))
