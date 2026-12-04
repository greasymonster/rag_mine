"""全量构建 Milvus 索引：python -m script.embedding.build_index。

需要配置 embedding 服务。每次重建会替换同名集合；BM25 统计与文档向量
必须配套使用。调用方可传入 chunks 和已有模型客户端。
"""
import json

from pymilvus import DataType, MilvusClient

import config
from script.embedding import bm25_emb, dense_emb
from script.run_logging import RunLogs


def rebuild_index(chunks=None, *, uri=None, client=None, batch_size=32, logs=None):
    """编码全部 chunk 并重建集合；返回写入数量。client 是模型客户端。"""
    if logs is None:
        with RunLogs() as owned_logs:
            return rebuild_index(chunks, uri=uri, client=client, batch_size=batch_size, logs=owned_logs)
    if chunks is None:
        with config.CHUNK_OUTPUT_PATH.open(encoding="utf-8") as f:
            chunks = json.load(f)
    chunks = list(chunks)
    if not chunks:
        raise ValueError("chunk 列表不能为空")

    # 在删除旧集合之前完成校验和编码，避免模型调用失败时破坏已有索引。
    texts = [dense_emb.format_chunk(chunk) for chunk in chunks]
    for chunk in chunks:
        metadata = chunk["metadata"]
        ids = metadata.get("section_ids", [])
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ValueError("section_ids 必须是字符串列表")
        if len(chunk["text"].encode("utf-8")) > 65535 or (ids and len(ids[-1].encode("utf-8")) > 128):
            raise ValueError("text 或 section_id 超过 Milvus 字段长度限制")
    vectors = dense_emb.encode_texts(texts, batch_size=batch_size, client=client, logs=logs)
    encoder = bm25_emb.BM25Encoder(logger=logs["document"]).fit(texts)
    sparse_vectors = encoder.encode_documents(texts)
    if any(not vector for vector in sparse_vectors):
        raise ValueError("存在没有可用词项的 chunk，无法写入稀疏向量")

    rows = []
    for chunk, dense, sparse in zip(chunks, vectors, sparse_vectors):
        metadata = dict(chunk["metadata"])
        if "chunk_id" in chunk:
            metadata["chunk_id"] = chunk["chunk_id"]
        ids = metadata.get("section_ids", [])
        rows.append({"text": chunk["text"], "dense_vector": dense,
                     "sparse_vector": sparse, "metadata": metadata,
                     "section_id": ids[-1] if ids else ""})

    target = str(uri or config.MILVUS_URI)
    if not target.startswith(("http://", "https://")):
        from pathlib import Path
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    db = MilvusClient(target)
    try:
        name, stats_name = config.MILVUS_COLLECTION, config.MILVUS_BM25_STATS_COLLECTION
        for collection in (name, stats_name):
            if db.has_collection(collection):
                db.drop_collection(collection)
        schema = db.create_schema(enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=len(vectors[0]))
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field("metadata", DataType.JSON)
        schema.add_field("section_id", DataType.VARCHAR, max_length=128)
        indexes = db.prepare_index_params()
        indexes.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
        indexes.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
        db.create_collection(collection_name=name, schema=schema, index_params=indexes)

        stats_schema = db.create_schema(enable_dynamic_field=False)
        stats_schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        stats_schema.add_field("payload", DataType.JSON)
        stats_schema.add_field("_dummy", DataType.FLOAT_VECTOR, dim=2)
        stats_index = db.prepare_index_params()
        stats_index.add_index(field_name="_dummy", index_type="AUTOINDEX", metric_type="COSINE")
        db.create_collection(collection_name=stats_name, schema=stats_schema, index_params=stats_index)
        payload = {"version": 1, "k1": encoder.k1, "b": encoder.b, "avgdl": encoder.avgdl,
                   "vocabulary": encoder.vocabulary, "idf": encoder.idf}
        db.insert(collection_name=stats_name, data=[{"payload": payload, "_dummy": [0.0, 0.0]}])
        for start in range(0, len(rows), batch_size):
            db.insert(collection_name=name, data=rows[start:start + batch_size])
        db.flush(collection_name=name)
        db.flush(collection_name=stats_name)
        db.load_collection(collection_name=name)
        db.load_collection(collection_name=stats_name)
        logs["system"].info("Milvus 索引构建完成：%s，%d 条，维度 %d", target, len(rows), len(vectors[0]))
        return len(rows)
    finally:
        db.close()


if __name__ == "__main__":
    print(f"索引构建完成：{rebuild_index()} 条")
