"""Milvus 检索通用工具。"""
import config
from pymilvus import MilvusClient


def validate(query, limit):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('查询必须是非空字符串')
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError('返回数量必须是正整数')


def search_vectors(db, field, vector, metric, limit):
    db.load_collection(collection_name=config.MILVUS_COLLECTION)
    hits = db.search(collection_name=config.MILVUS_COLLECTION, data=[vector],
                     anns_field=field, limit=limit, search_params={'metric_type': metric},
                     output_fields=['text', 'metadata', 'section_id'])
    return [{'id': hit['id'], 'score': hit['distance'], **hit['entity']} for hit in hits[0]]


def open_db(uri):
    return MilvusClient(str(uri or config.MILVUS_URI))
