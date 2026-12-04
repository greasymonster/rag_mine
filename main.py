"""问答入口：改写问题、混合检索并生成回答。"""

from time import perf_counter

from script.generate import generate_answer
from script.query_rewrite import rewrite_query
from script.run_logging import RunLogs


def ask_question(query, *, history=None, client=None, logs=None):
    """执行一次问答，返回问题、改写结果、检索结果和回答。

    history 是按时间排列的 user/assistant 消息列表，供问题改写使用。
    client 和 logs 可由调用方共享，传入时由调用方负责关闭。
    失败时抛出异常，调用方可据此向前端返回错误信息。
    """
    if logs is None:
        with RunLogs() as owned_logs:
            return ask_question(query, history=history, client=client, logs=owned_logs)
    if client is None:
        from script.model_client import ModelClient

        with ModelClient(logs=logs) as owned_client:
            return ask_question(query, history=history, client=owned_client, logs=logs)

    start = perf_counter()
    stage = "问题改写"
    try:
        logs["system"].info("问答流程开始")
        rewritten_query = rewrite_query(query, history=history, client=client)
        stage = "混合检索"
        from script.retriver.hyber_retriver import hybrid_search

        retrieval = hybrid_search(rewritten_query, client=client, logs=logs)
        stage = "回答生成"
        answer = generate_answer(rewritten_query, retrieval, client=client, logs=logs)
        logs["system"].info("问答流程完成：耗时=%.2f 秒", perf_counter() - start)
        return {"query": query.strip(), "rewritten_query": rewritten_query,
                "retrieval": retrieval, "answer": answer}
    except Exception:
        logs["exception"].exception("问答流程失败：阶段=%s，耗时=%.2f 秒", stage, perf_counter() - start)
        raise


def main():
    """在终端循环接收问题；输入 exit 或 quit 退出。"""
    print("请输入问题（输入 exit 或 quit 退出）：")
    while True:
        try:
            query = input("\n问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            print("请输入非空问题。")
            continue
        try:
            result = ask_question(query)
        except Exception as exc:
            print(f"问答失败：{exc}")
            continue
        print(f"\n回答：{result['answer']}")


if __name__ == "__main__":
    main()
