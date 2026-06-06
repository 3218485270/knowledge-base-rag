"""
多轮对话改写模块

灵感来源：RAGFlow 的 full_question() 函数（rag/prompts/generator.py 第 244-277 行）

解决的问题：
    用户第一轮问 "HAK 180 怎么用？"
    用户第二轮问 "那温度呢？"
    ↑ "那温度呢？" 单独拿去检索，根本搜不到任何结果
    ↑ 改写后 "HAK 180 烫金机的温度怎么调节？" 就能精准命中

为什么需要单独的改写模块，而不是靠 step_3_extrcat_info 里的 rewritten_query？

    step_3_extrcat_info 的主要任务是提取商品名，rewritten_query 是附带产物
    它的 prompt 是："请提取商品名 + 改写问题"，两件事混在一起
    LLM 的注意力被分散了，改写质量不够高

    本模块的 full_question() 只做一件事：把多轮对话改写为独立完整的问题
    专注一件事，效果更好

使用方式：
    from app.utils.query_rewriter import full_question

    new_query = await full_question(
        messages=[{"role": "user", "text": "HAK 180 怎么用？"},
                  {"role": "assistant", "text": "操作步骤..."},
                  {"role": "user", "text": "那温度呢？"}],
        llm_client=client,
    )
    # 结果: "HAK 180 烫金机的温度怎么调节？"
"""

import re
from app.core.logger import logger


def full_question_sync(
    messages: list[dict],
    llm_client,
    role_key: str = "role",
    text_key: str = "text",
) -> str:
    """
    同步版本 —— 用于 LangGraph 的同步 invoke 调用

    因为你的图用 query_app.invoke()（同步），节点函数必须是同步的。
    所以改写函数也需要是同步的。

    :param messages: 对话历史列表 [{"role": "user/assistant", "text": "..."}]
    :param llm_client: LangChain ChatOpenAI 实例
    :return: 改写后的独立完整问题；如果改写失败，返回最后一条用户消息原文
    """
    return _do_full_question(messages, llm_client, role_key, text_key)


async def full_question(
    messages: list[dict],
    llm_client,
    role_key: str = "role",
    text_key: str = "text",
) -> str:
    """
    异步版本 —— 用于异步调用场景

    :param messages: 对话历史列表 [{"role": "user/assistant", "text": "..."}]
    :param llm_client: LangChain ChatOpenAI 实例
    :return: 改写后的独立完整问题；如果改写失败，返回最后一条用户消息原文
    """
    return await _do_full_question_async(messages, llm_client, role_key, text_key)


def _do_full_question(
    messages: list[dict],
    llm_client,
    role_key: str,
    text_key: str,
) -> str:
    """
    同步版本的核心实现

    流程：
    1. 将历史消息格式化为对话文本
    2. 构造改写 Prompt
    3. 调用 LLM 生成独立完整的问题
    """
    if not messages:
        return ""

    # 如果只有 1 条用户消息，不需要改写
    user_messages = [m for m in messages if m.get(role_key) == "user"]
    if len(user_messages) <= 1:
        last_user = user_messages[-1] if user_messages else messages[-1]
        return last_user.get(text_key, "")

    # Step 1: 格式化对话历史
    conversation = _format_conversation(messages, role_key, text_key)

    # Step 2: 提取最后一条用户问题
    last_query = user_messages[-1].get(text_key, "")

    # Step 3: 构造改写 Prompt
    prompt = _build_rewrite_prompt(conversation, last_query)

    # Step 4: 调用 LLM（同步）
    try:
        response = llm_client.invoke(prompt)
        answer = (response.content or "").strip()
        # 去掉 qwen 可能输出的 <think> 标签
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

        # 校验结果
        if not answer or "**ERROR**" in answer:
            logger.warning(f"[full_question] LLM 改写失败，降级为原始问题: {answer}")
            return last_query

        logger.info(f"[full_question] 改写结果: '{last_query}' -> '{answer}'")
        return answer

    except Exception as e:
        logger.warning(f"[full_question] 改写出错，降级为原始问题: {e}")
        return last_query


async def _do_full_question_async(
    messages: list[dict],
    llm_client,
    role_key: str,
    text_key: str,
) -> str:
    """异步版本的核心实现"""
    if not messages:
        return ""

    user_messages = [m for m in messages if m.get(role_key) == "user"]
    if len(user_messages) <= 1:
        last_user = user_messages[-1] if user_messages else messages[-1]
        return last_user.get(text_key, "")

    conversation = _format_conversation(messages, role_key, text_key)
    last_query = user_messages[-1].get(text_key, "")
    prompt = _build_rewrite_prompt(conversation, last_query)

    try:
        response = await llm_client.ainvoke(prompt)
        answer = (response.content or "").strip()
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

        if not answer or "**ERROR**" in answer:
            logger.warning(f"[full_question] LLM 改写失败，降级为原始问题: {answer}")
            return last_query

        logger.info(f"[full_question] 改写结果: '{last_query}' -> '{answer}'")
        return answer

    except Exception as e:
        logger.warning(f"[full_question] 改写出错，降级为原始问题: {e}")
        return last_query


def _format_conversation(messages: list[dict], role_key: str, text_key: str) -> str:
    """
    将消息列表格式化为对话文本

    格式：
        用户: HAK 180 怎么用？
        助手: HAK 180 的操作步骤是...
        用户: 那温度呢？
    """
    lines = []
    for msg in messages:
        role = msg.get(role_key, "")
        text = msg.get(text_key, "")
        if not text:
            continue
        if role == "user":
            lines.append(f"用户: {text}")
        elif role == "assistant":
            lines.append(f"助手: {text}")
    return "\n".join(lines)


def _build_rewrite_prompt(conversation: str, last_query: str) -> str:
    """
    构造改写 Prompt

    对应 RAGFlow 的 FULL_QUESTION_PROMPT_TEMPLATE
    核心要求：
    1. 将代词（"它"、"这个"、"那"）替换为具体实体
    2. 将省略的上下文补全
    3. 输出一个独立完整的问题，不依赖对话历史就能理解
    """
    return f"""你是一个对话改写专家。你的任务是将多轮对话中的最新问题改写为一个独立完整的问题。

## 改写规则
1. 将代词（"它"、"这个"、"那个"、"那"、"其"）替换为对话历史中提到的具体实体名称
2. 将省略的上下文补全，让问题不依赖对话历史就能被理解
3. 保留用户问题的原意，不要改变用户想问的内容
4. 只输出改写后的问题，不要输出任何解释、分析或其他内容

## 示例

对话历史：
用户: HAK 180 怎么用？
助手: HAK 180 烫金机的操作步骤是：首先打开电源...
用户: 那温度呢？

改写结果：HAK 180 烫金机的温度怎么调节？

---

对话历史：
用户: 华为 P60 和 iPhone 15 哪个好？
助手: 两款手机各有优势...
用户: 它的价格是多少？

改写结果：华为 P60 的价格是多少？

---

对话历史：
用户: 你们有哪些烫金机型号？
助手: 我们有 HAK 180、HAK 200、HAK 300 等型号...
用户: 第二个怎么操作？

改写结果：HAK 200 烫金机怎么操作？

---

## 你的任务

对话历史：
{conversation}

最新问题：{last_query}

改写结果："""
