"""将 MinerU content_list 按章节切分为带页码的文本块。"""

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid
from html.parser import HTMLParser

if __package__ and "." in __package__:
    from ..config import MINERU_OUTPUT_DIR, CHUNK_OUTPUT_PATH, CHUNK_SIZE, CHUNK_OVERLAP
    from .run_logging import RunLogs
else:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from config import MINERU_OUTPUT_DIR, CHUNK_OUTPUT_PATH, CHUNK_SIZE, CHUNK_OVERLAP
    from script.run_logging import RunLogs


class _TableText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"tr", "td", "th", "br"}:
            self.parts.append("\n" if tag in {"tr", "br"} else " ")

    def handle_data(self, data):
        self.parts.append(data)


def _block_text(block):
    kind = block.get("type")
    if kind in {"text", "equation", "code"}:
        return str(block.get("text") or block.get("code_body") or "").strip()
    if kind == "list":
        return "\n".join(str(item) for item in block.get("list_items", []) if item).strip()
    if kind in {"image", "table", "chart"}:
        parts = list(block.get(f"{kind}_caption") or [])
        if kind == "table" and block.get("table_body"):
            parser = _TableText()
            parser.feed(block["table_body"])
            parts.append("".join(parser.parts).strip())
        parts.extend(block.get(f"{kind}_footnote") or [])
        return "\n".join(str(part) for part in parts if part).strip()
    return ""


def _document_id(path):
    """以原始 PDF 的内容散列标识文档，路径和文件名变化不会改变 ID。"""
    stem = path.name[:-len("_content_list.json")]
    origin = path.with_name(stem + "_origin.pdf")
    if not origin.is_file():
        raise FileNotFoundError(f"缺少原始 PDF，无法生成稳定 document_id：{origin}")
    digest = hashlib.sha256()
    with origin.open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(data)
    return "doc_" + digest.hexdigest()


def _split_section(blocks, document_id, chapter_path, section_ids, size, overlap):
    if not blocks:
        return []
    text = ""
    spans = []
    for block_text, page in blocks:
        if text:
            text += "\n\n"
        start = len(text)
        text += block_text
        spans.append((start, len(text), page))
    chunks = []
    cursor = 0
    while cursor < len(text):
        remaining = len(text) - cursor
        if remaining <= 700:
            end = len(text)
        elif remaining < size + 500:
            end = cursor + min(700, max(500, remaining - 500))
        else:
            end = cursor + size
        if end < len(text):
            # 优先在后半段的段落或句子边界结束；不足 500 字时保持目标长度。
            minimum = cursor + min(500, size)
            candidates = [m.end() for m in re.finditer(r"\n\n|[。！？.!?](?:\s|$)", text[minimum:end])]
            if candidates and len(text) - (minimum + candidates[-1]) >= 500:
                end = minimum + candidates[-1]
        start = max(0, cursor - overlap) if cursor else 0
        value = text[start:end]
        pages = sorted({page for left, right, page in spans if left < end and right > start})
        identity = f"{document_id}|{'/'.join(section_ids)}|{cursor}|{end}"
        chunks.append({"chunk_id": "chunk_" + uuid.uuid5(uuid.NAMESPACE_URL, identity).hex,
                       "text": value,
                       "metadata": {"document_id": document_id, "chapter_path": list(chapter_path),
                                    "section_ids": list(section_ids), "pages": pages,
                                    "char_count": len(value)}})
        cursor = end
    return chunks


def _chunk_document(path, size, overlap):
    document_id = _document_id(path)
    blocks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blocks, list):
        raise ValueError(f"content_list 不是数组：{path}")
    chapters, ids, levels, pending, chunks = [], [], [], [], []
    section_number = 0
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError(f"content_list 含无效条目：{path}")
        value = _block_text(block)
        if not value:
            continue
        page_idx = block.get("page_idx")
        if not isinstance(page_idx, int) or isinstance(page_idx, bool) or page_idx < 0:
            raise ValueError(f"内容缺少有效的 page_idx：{path}")
        level = block.get("text_level") if block.get("type") == "text" else None
        if isinstance(level, int) and not isinstance(level, bool) and level > 0:
            chunks.extend(_split_section(pending, document_id, chapters, ids, size, overlap))
            pending = []
            while levels and levels[-1] >= level:
                levels.pop(); chapters.pop(); ids.pop()
            section_number += 1
            section_id = "section_" + uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}|section|{section_number}").hex
            levels.append(level); chapters.append(value); ids.append(section_id)
        pending.append((value, page_idx + 1))
    chunks.extend(_split_section(pending, document_id, chapters, ids, size, overlap))
    for chunk in chunks:
        chunk["metadata"]["pdf_filename"] = path.name[:-len("_content_list.json")] + ".pdf"
    return document_id, chunks


def chunk_documents(input_dir=MINERU_OUTPUT_DIR, output_path=CHUNK_OUTPUT_PATH, *,
                    chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, logs=None, content_files=None):
    """切分所有 MinerU 文档，原子写入 JSON 数组并返回 chunk 列表。

    页码为 PDF 的 1 基自然页码。重叠仅发生在同一章节；章节末尾允许不足目标长度。
    需要 MinerU 生成的 content_list 和同目录下的 origin.pdf。
    """
    if logs is None:
        with RunLogs() as owned_logs:
            return chunk_documents(input_dir, output_path, chunk_size=chunk_size, overlap=overlap, logs=owned_logs, content_files=content_files)
    try:
        if not (500 <= chunk_size <= 700 and 80 <= overlap <= 100):
            raise ValueError("chunk_size 必须为 500–700，overlap 必须为 80–100")
        root, output_path = Path(input_dir), Path(output_path)
        if not root.is_dir():
            raise FileNotFoundError(f"MinerU 输入目录不存在：{root}")
        files = sorted(root.rglob("*_content_list.json")) if content_files is None else [Path(p) for p in content_files]
        if not files:
            raise FileNotFoundError(f"未找到 MinerU content_list：{root}")
        logs["document"].info("开始文本分块：输入=%s，输出=%s", root, output_path)
        result, seen = [], set()
        for path in files:
            document_id, chunks = _chunk_document(path, chunk_size, overlap)
            if document_id in seen:
                raise ValueError(f"发现重复的原始 PDF：{path}")
            seen.add(document_id)
            result.extend(chunks)
            logs["document"].info("分块完成：%s，%d 块", path, len(chunks))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent,
                                             suffix=".tmp", delete=False) as target:
                temp_path = Path(target.name)
                json.dump(result, target, ensure_ascii=False, indent=2)
            os.replace(temp_path, output_path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
        logs["system"].info("文本分块完成：%d 个文档，%d 个块", len(files), len(result))
        return result
    except Exception:
        logs["exception"].exception("文本分块失败")
        raise


if __name__ == "__main__":
    chunk_documents()
