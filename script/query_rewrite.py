"""将用户问题改写为适合检索的简洁、专业的独立问题。"""

_SYSTEM_PROMPT = """你是检索查询改写助手。根据用户当前问题和可用的对话历史，
将问题改写为简洁、专业、可独立理解的检索问题。
去除口头禅和冗余表达；只有在上下文明确时才消解“这个、那个、这些”等指代。
保留原意、实体、限定条件和语言；信息不足时不要猜测或编造事实、对象和条件。
不要回答问题，不要添加解释或引号，只输出改写后的问题。"""


def rewrite_query(query, *, history=None, client=None):
    """改写问题。history 为按时间排列的 user/assistant 消息列表。

    可注入已有 ModelClient；调用方负责关闭注入的客户端。模型调用错误向上传播。
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("用户问题不能为空")
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    if history is not None:
        if not isinstance(history, (list, tuple)):
            raise ValueError("history 必须是消息列表")
        for message in history:
            if (not isinstance(message, dict) or message.get("role") not in ("user", "assistant")
                    or not isinstance(message.get("content"), str)):
                raise ValueError("history 消息必须包含 user/assistant role 和文本 content")
            messages.append({"role": message["role"], "content": message["content"]})
    messages.append({"role": "user", "content": query.strip()})

    def run(model):
        response = model.chat(messages, temperature=0)
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError("模型未返回有效的改写结果") from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型未返回有效的改写结果")
        return content.strip()

    if client is not None:
        return run(client)
    from script.model_client import ModelClient

    with ModelClient() as owned_client:
        return run(owned_client)
