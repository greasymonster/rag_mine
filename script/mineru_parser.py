"""使用 MinerU 3.4.5 解析 PDF，供 pipeline 调用。"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

if __package__ and "." in __package__:
    from ..config import MINERU_INPUT_DIR, MINERU_OUTPUT_DIR, MINERU_BACKEND
    from .run_logging import RunLogs
else:
    # 直接执行脚本时，将项目根目录加入模块搜索路径。
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from config import MINERU_INPUT_DIR, MINERU_OUTPUT_DIR, MINERU_BACKEND
    from script.run_logging import RunLogs


def parse_pdfs(input_dir=MINERU_INPUT_DIR, output_dir=MINERU_OUTPUT_DIR, *, logs=None):
    """解析目录下的全部 PDF，返回生成的 Markdown 路径列表。

    需要在安装了 MinerU 3.4.5 的环境中运行。重复调用会重新解析并覆盖同名结果；
    如遇错误立即抛出异常，已完成的文件仍保留在输出目录。
    若传入 RunLogs 实例，可与流水线其他阶段共用同一个日志目录。
    """
    if logs is None:
        with RunLogs() as owned_logs:
            return parse_pdfs(input_dir, output_dir, logs=owned_logs)
    logger = logs["document"]
    try:
        logs["system"].info("开始文档解析")
        logger.info("开始解析 PDF：输入目录=%s，输出目录=%s，后端=%s", input_dir, output_dir, MINERU_BACKEND)
        result = _parse_pdfs(input_dir, output_dir, logger, logs.path / "document.log")
        logger.info("解析完成，共 %d 个文件", len(result))
        logs["system"].info("文档解析完成")
        return result
    except Exception:
        logs["exception"].exception("PDF 解析失败")
        raise


def _parse_pdfs(input_dir, output_dir, logger, log_path):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"PDF 输入目录不存在: {input_dir}")
    pdfs = sorted((p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"), key=lambda p: p.name)
    if not pdfs:
        raise FileNotFoundError(f"输入目录中没有 PDF 文件: {input_dir}")
    if len({p.stem.casefold() for p in pdfs}) != len(pdfs):
        raise ValueError("PDF 文件名存在同名冲突，无法分别保存解析结果")
    executable = shutil.which("mineru")
    if not executable:
        raise RuntimeError("找不到 mineru，请在已安装 MinerU 3.4.5 的环境中运行")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for pdf in pdfs:
        output = output_dir / pdf.stem / "auto" / f"{pdf.stem}.md"
        logger.info("开始解析：%s", pdf)
        # 逐行过滤进度条，保留 MinerU 的诊断信息和异常堆栈。
        command = [executable, "-p", str(pdf.resolve()), "-o", str(output_dir.resolve()), "-b", MINERU_BACKEND, "-m", "auto"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                if not _is_progress(line):
                    logger.info("MinerU: %s", line.rstrip())
            returncode = process.wait()
        if returncode:
            raise RuntimeError(f"MinerU 解析失败（退出码 {returncode}），详细原因请查看日志：{log_path.resolve()}")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"MinerU 未生成有效的 Markdown 文件: {output}")
        results.append(output)
        logger.info("解析结果：%s", output)
    return results


def _is_progress(line):
    """识别进度条及 MinerU 的分窗口进度消息。"""
    return bool(re.search(r"\d{1,3}%\|", line) or
                re.search(r"processing window (?:batch )?\d+\s*/\s*\d+", line, re.IGNORECASE))

if __name__ == "__main__":
    parse_pdfs(input_dir=MINERU_INPUT_DIR, output_dir=MINERU_OUTPUT_DIR)
