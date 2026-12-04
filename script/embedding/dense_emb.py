"""使用项目模型客户端生成稠密向量，供索引构建和查询使用。"""

import math

from script.model_client import ModelClient
from script.run_logging import RunLogs


def format_chunk(chunk):
    """将章节路径和正文拼成一个模型输入，不修改原始 chunk。"""
    text = chunk["text"]
    path = chunk["metadata"]["chapter_path"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("chunk 的 text 必须是非空字符串")
    if not isinstance(path, list) or any(not isinstance(part, str) for part in path):
        raise ValueError("chapter_path 必须是字符串列表")
    return f"章节：{' / '.join(path)}\n\n{text}" if path else text


def encode_texts(texts, *, batch_size=32, client=None, logs=None):
    """批量编码字符串，返回与输入顺序一致的浮点向量列表。

    可传入已有 ModelClient 和 RunLogs；由调用方管理其生命周期。
    查询文本也可通过此接口编码。空输入返回空列表。
    """
    if logs is None:
        with RunLogs() as owned_logs:
            return encode_texts(texts, batch_size=batch_size, client=client, logs=owned_logs)
    if client is None:
        with ModelClient(logs=logs) as owned_client:
            return encode_texts(texts, batch_size=batch_size, client=owned_client, logs=logs)
    try:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size 必须是正整数")
        if isinstance(texts, str):
            raise TypeError("texts 必须是字符串序列，而不是单个字符串")
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("输入文本必须是非空字符串")
        logs["document"].info("开始稠密向量编码：数量=%d，批次大小=%d", len(texts), batch_size)
        vectors = []
        dimension = None
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = client.embed(batch)
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("embedding 响应数量或索引不正确")
            for item in items:
                vector = list(item.embedding)
                if not vector or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vector):
                    raise ValueError("embedding 响应含无效向量")
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    raise ValueError("embedding 响应的向量维度不一致")
                vectors.append(vector)
            logs["document"].info("稠密向量批次完成：%d/%d", len(vectors), len(texts))
        logs["system"].info("稠密向量编码完成：数量=%d，维度=%s", len(vectors), dimension)
        return vectors
    except Exception:
        logs["exception"].exception("稠密向量编码失败")
        raise


def encode_chunks(chunks, *, batch_size=32, client=None, logs=None):
    """将每个 chunk 的章节路径和正文一起编码，结果与输入顺序一致。"""
    if logs is None:
        with RunLogs() as owned_logs:
            return encode_chunks(chunks, batch_size=batch_size, client=client, logs=owned_logs)
    try:
        texts = [format_chunk(chunk) for chunk in chunks]
    except Exception:
        logs["exception"].exception("准备稠密向量输入失败")
        raise
    return encode_texts(texts, batch_size=batch_size, client=client, logs=logs)
