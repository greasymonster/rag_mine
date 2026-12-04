"""客户端 BM25 稀疏编码；向量可写入 Milvus SPARSE_FLOAT_VECTOR（IP）。

先用完整语料 fit，再分别调用 encode_documents 和 encode_queries。新增或删除
语料后应重新 fit 并重建所有文档向量；查询时必须加载同一次 fit 保存的模型。
"""

from collections import Counter
import json
import logging
import math
from pathlib import Path
import re

import jieba

from script.embedding.dense_emb import format_chunk

logger = logging.getLogger(__name__)


def tokenize(text):
    """中文使用 jieba 分词，英文和数字统一转小写；过滤空白和标点。"""
    if not isinstance(text, str):
        raise TypeError("文本必须是字符串")
    return [token for token in jieba.lcut(text.lower()) if re.search(r"\w", token)]


class BM25Encoder:
    """BM25 文档权重和查询 IDF 分解，内积等于 BM25 分数。"""

    def __init__(self, k1=1.5, b=0.75, logger=None):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("要求 k1 > 0 且 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.logger = logger or logging.getLogger(__name__)
        self.vocabulary = None
        self.idf = None
        self.avgdl = 0.0

    def fit(self, texts):
        texts = list(texts)
        if not texts:
            raise ValueError("BM25 语料不能为空")
        self.logger.info("开始拟合 BM25，文档数=%d", len(texts))
        counts = [Counter(tokenize(text)) for text in texts]
        total = sum(sum(c.values()) for c in counts)
        if not total:
            raise ValueError("BM25 语料没有可用词项")
        df = Counter()
        for count in counts:
            df.update(count.keys())
        self.vocabulary = {term: i for i, term in enumerate(sorted(df))}
        self.idf = {term: math.log1p((len(texts) - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self.avgdl = total / len(texts)
        self.logger.info("BM25 拟合完成，词项数=%d，平均文档长度=%.2f", len(df), self.avgdl)
        return self

    def _check(self):
        if self.vocabulary is None:
            raise RuntimeError("请先 fit 或 load BM25 模型")

    def encode_documents(self, texts):
        self._check()
        result = []
        for text in texts:
            counts = Counter(tokenize(text))
            length = sum(counts.values())
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
            result.append({self.vocabulary[t]: f * (self.k1 + 1) / (f + norm)
                           for t, f in counts.items() if t in self.vocabulary})
        self.logger.info("BM25 文档编码完成，数量=%d", len(result))
        return result

    def encode_queries(self, texts):
        self._check()
        result = [{self.vocabulary[t]: self.idf[t] for t in set(tokenize(text))
                   if t in self.vocabulary} for text in texts]
        self.logger.info("BM25 查询编码完成，数量=%d", len(result))
        return result

    def save(self, path):
        self._check()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"version": 1, "k1": self.k1, "b": self.b, "avgdl": self.avgdl,
                       "vocabulary": self.vocabulary, "idf": self.idf}, f, ensure_ascii=False)
        self.logger.info("BM25 模型已保存：%s", path)

    @classmethod
    def load(cls, path, logger=None):
        with Path(path).open(encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != 1:
            raise ValueError("不支持的 BM25 模型版本")
        model = cls(data["k1"], data["b"], logger)
        model.vocabulary, model.idf, model.avgdl = data["vocabulary"], data["idf"], data["avgdl"]
        if (not model.vocabulary or set(model.vocabulary) != set(model.idf)
                or sorted(model.vocabulary.values()) != list(range(len(model.vocabulary)))
                or not math.isfinite(model.avgdl) or model.avgdl <= 0
                or any(not math.isfinite(v) or v <= 0 for v in model.idf.values())):
            raise ValueError("BM25 模型数据无效")
        model.logger.info("BM25 模型已加载：%s", path)
        return model


def encode_chunks(chunks, logger=None):
    """用章节路径和正文拟合并编码，返回 encoder 和按输入顺序排列的稀疏向量。"""
    chunks = list(chunks)
    encoder = BM25Encoder(logger=logger)
    texts = [format_chunk(chunk) for chunk in chunks]
    encoder.fit(texts)
    return encoder, encoder.encode_documents(texts)
