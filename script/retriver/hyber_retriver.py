"""RRF 融合及 vLLM 重排；python -m script.retriver.hyber_retriver。"""

# 支持直接运行脚本及使用 python -m 运行。
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import math
import config
from script.retriver.common import validate
from script.retriver.dense_retriver import dense_search
from script.retriver.bm25_retriver import bm25_search
from script.run_logging import RunLogs
from script.model_client import ModelClient



def rerank(query, documents, top_k, *, client=None, logs=None):
    if client is None:
        with ModelClient(logs=logs) as owned:
            return rerank(query, documents, top_k, client=owned, logs=logs)
    results = client.rerank(query, documents, top_n=min(top_k, len(documents)))['results']
    expected = min(top_k, len(documents))
    indices = [item['index'] for item in results]
    if (len(results) != expected or len(set(indices)) != expected
            or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(documents) for i in indices)
            or any(not isinstance(x['relevance_score'], (int, float)) or isinstance(x['relevance_score'], bool)
                   or not math.isfinite(x['relevance_score']) for x in results)):
        raise ValueError('rerank 响应格式无效')
    return results


def hybrid_search(query, *, dense_top_k=None, bm25_top_k=None, top_k=None, uri=None, client=None, logs=None):
    top_k = config.RERANK_TOP_K if top_k is None else top_k
    validate(query, top_k)
    if logs is None:
        with RunLogs() as owned:
            return hybrid_search(query, dense_top_k=dense_top_k, bm25_top_k=bm25_top_k,
                                 top_k=top_k, uri=uri, client=client, logs=owned)
    dense = dense_search(query, top_k=dense_top_k, uri=uri, client=client, logs=logs)
    sparse = bm25_search(query, top_k=bm25_top_k, uri=uri, logs=logs)
    fused = {}
    for name, hits in (('dense', dense), ('bm25', sparse)):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            key = hit.get('metadata', {}).get('chunk_id') or hit['id']
            if key in seen:
                continue
            seen.add(key)
            if key not in fused:
                fused[key] = {**hit, 'rrf_score': 0.0}
            item = fused[key]
            item['rrf_score'] += 1.0 / (config.RRF_K + rank)
            item[name + '_rank'], item[name + '_score'] = rank, hit['score']
    candidates = sorted(fused.values(), key=lambda item: item['rrf_score'], reverse=True)
    for rank, item in enumerate(candidates, 1):
        item['rrf_rank'] = rank
    if not candidates:
        logs['retrieval'].info('混合检索无结果')
        return {'method': 'rrf', 'results': []}
    try:
        ranked = rerank(query, [item['text'] for item in candidates], top_k, client=client, logs=logs)
        results = [{**candidates[item['index']], 'rerank_score': item['relevance_score']} for item in ranked]
        method = 'rerank'
        logs['retrieval'].info('混合检索重排完成：候选=%d，返回=%d', len(candidates), len(results))
    except Exception as exc:
        logs['retrieval'].warning('rerank 不可用，降级为 RRF：%s', type(exc).__name__)
        logs['exception'].exception('rerank 失败，已降级为 RRF')
        results, method = candidates[:top_k], 'rrf'
    return {'method': method, 'results': results}


if __name__ == '__main__':
    query = '城市环境（Urban Environment）由哪三个基本组成部分构成？'
    print(json.dumps(hybrid_search(query), ensure_ascii=False, indent=2))
