"""
上下文管理器 —— 借鉴 RAGFlow 的上下文管理策略

本模块实现了三个核心能力：
1. message_fit_in()  —— 分层截断消息列表，保证不超出模型上下文窗口
2. kb_prompt()       —— 知识库文档的独立 token 预算控制
3. history_compress() —— 历史对话的滑动窗口 + 摘要压缩

你原来的 node_answer_output.py 中 step_2_construct_prompt 的做法：
    MAX_CONTEXT_CHARS = 12000
    if used + len(doc) > MAX_CONTEXT_CHARS: break

问题：
- 字符数 ≠ token 数，截断不精确
- 文档和历史混在一起算，互相挤占
- 没有滑动窗口，长对话会丢失早期上下文

本模块的改进：
- 用 tiktoken 做精确 token 计算
- 文档和历史独立预算，互不干扰
- 分层截断策略：先删中间历史 → 再截断最长部分
- 支持历史摘要压缩（可选，需要 LLM）
"""

from app.utils.token_utils import num_tokens, truncate_to_tokens
from app.core.logger import logger
from typing import Optional


# ============================================================
# 第一部分：消息列表的分层截断（核心，对应 RAGFlow 的 message_fit_in）
# ============================================================

def message_fit_in(
    messages: list[dict],
    max_tokens: int,
    system_key: str = "role",
    system_value: str = "system",
    content_key: str = "content",
) -> tuple[int, list[dict]]:
    """
    将消息列表截断到 max_tokens 以内，采用 RAGFlow 的三层截断策略

    对应 RAGFlow: rag/prompts/generator.py 第 68-117 行的 message_fit_in()

    三层策略：
    第一层：总 token < max_tokens → 原样返回（不需要截断）
    第二层：只保留 system 消息 + 最后一条用户消息（删除中间对话历史）
    第三层：按比例截断最长的部分（system 占比 > 80% 截 system，否则截用户消息）

    :param messages: 消息列表 [{"role": "system/user/assistant", "content": "..."}]
    :param max_tokens: 最大 token 数（建议设为模型上下文窗口的 95-97%）
    :param system_key: 判断 system 消息的字段名
    :param system_value: system 消息的字段值
    :param content_key: 消息内容的字段名
    :return: (实际使用的 token 数, 截断后的消息列表)
    """
    if not messages:
        return 0, []

    def _count(msgs):
        return sum(num_tokens(m.get(content_key, "")) for m in msgs)

    # === 第一层：总量检查 ===
    total = _count(messages)
    if total <= max_tokens:
        return total, messages

    logger.info(
        f"[message_fit_in] 消息总 token({total}) 超出预算({max_tokens})，开始截断"
    )

    # === 第二层：只保留 system + 最后一条消息 ===
    system_msgs = [m for m in messages if m.get(system_key) == system_value]
    last_msg = messages[-1] if len(messages) > 1 else None

    preserved = system_msgs[:]
    if last_msg and last_msg not in preserved:
        preserved.append(last_msg)

    total = _count(preserved)
    if total <= max_tokens:
        logger.info(f"[message_fit_in] 截断中间历史后，token({total}) 在预算内")
        return total, preserved

    # === 第三层：按比例截断 ===
    if len(preserved) < 2:
        # 只有一条消息，直接截断内容
        only = preserved[0]
        only[content_key] = truncate_to_tokens(only[content_key], max_tokens)
        return _count(preserved), preserved

    system_token = num_tokens(preserved[0].get(content_key, ""))
    last_token = num_tokens(preserved[-1].get(content_key, ""))
    total_both = system_token + last_token

    if total_both <= 0:
        return 0, preserved

    if system_token / total_both > 0.8:
        # system 占比 > 80%，优先保留最后一条消息（用户问题）
        last_budget = min(last_token, max_tokens)
        preserved[-1][content_key] = truncate_to_tokens(
            preserved[-1][content_key], last_budget
        )
        system_budget = max(0, max_tokens - last_budget)
        preserved[0][content_key] = truncate_to_tokens(
            preserved[0][content_key], system_budget
        )
    else:
        # 否则优先保留 system（它包含知识库内容，更重要）
        system_budget = min(system_token, max_tokens)
        preserved[0][content_key] = truncate_to_tokens(
            preserved[0][content_key], system_budget
        )
        last_budget = max(0, max_tokens - system_budget)
        preserved[-1][content_key] = truncate_to_tokens(
            preserved[-1][content_key], last_budget
        )

    final = _count(preserved)
    logger.info(f"[message_fit_in] 第三层截断完成，最终 token: {final}")
    return final, preserved


# ============================================================
# 第二部分：知识库文档的 token 预算控制（对应 RAGFlow 的 kb_prompt）
# ============================================================

def select_docs_by_tokens(
    docs: list[dict],
    max_tokens: int,
    text_key: str = "text",
    threshold: float = 0.97,
) -> tuple[list[dict], int]:
    """
    从检索结果中选出 token 总量在预算内的文档

    对应 RAGFlow: rag/prompts/generator.py 第 127-161 行的 kb_prompt()

    策略：逐条累加 token，总和超过 max_tokens * threshold 就停止
    为什么用 0.97 而不是 1.0？留 3% 安全余量，避免边界情况超限

    :param docs: 检索结果列表 [{"text": "chunk内容", "source": "...", ...}]
    :param max_tokens: 最大 token 数
    :param text_key: 文档文本内容的字段名
    :param threshold: 阈值系数（0.97 表示用满 97% 就停）
    :return: (选中的文档列表, 实际使用的 token 数)
    """
    budget = int(max_tokens * threshold)
    selected = []
    used_tokens = 0

    for doc in docs:
        text = (doc.get(text_key, "") or "").strip()
        if not text:
            continue
        doc_tokens = num_tokens(text)
        if used_tokens + doc_tokens > budget:
            logger.info(
                f"[kb_prompt] 文档 token 预算已满，"
                f"已选 {len(selected)}/{len(docs)} 条，"
                f"已用 {used_tokens}/{budget} tokens"
            )
            break
        selected.append(doc)
        used_tokens += doc_tokens

    return selected, used_tokens


# ============================================================
# 第三部分：历史对话的滑动窗口（对应 RAGFlow 的 get_history）
# ============================================================

def select_history_by_window(
    history: list[dict],
    window_size: int = 5,
    max_tokens: Optional[int] = None,
    role_key: str = "role",
    text_key: str = "text",
) -> list[dict]:
    """
    从历史对话中选取最近 N 轮，并可选地做 token 预算截断

    对应 RAGFlow: agent/canvas.py 第 719-728 行的 get_history()

    什么是"轮"？一轮 = 用户问一次 + 助手答一次
    window_size=5 表示取最近 5 轮对话（最多 10 条消息）

    为什么要按"轮"而不是按"条"？
    因为一轮对话是完整的问答对，拆开会导致上下文不连贯

    :param history: 历史消息列表 [{"role": "user/assistant", "text": "..."}]
    :param window_size: 窗口大小（轮数）
    :param max_tokens: 可选的 token 预算，超出时从最早的消息开始丢弃
    :param role_key: 角色字段名
    :param text_key: 文本字段名
    :return: 选取后的历史消息列表
    """
    if not history:
        return []

    # 取最近 window_size * 2 条（每轮 2 条）
    max_messages = window_size * 2
    selected = history[-max_messages:]

    # 如果有 token 预算，进一步截断
    if max_tokens is not None:
        used = 0
        trimmed = []
        # 从最新往最旧遍历，保留最新的对话
        for msg in reversed(selected):
            text = msg.get(text_key, "")
            msg_tokens = num_tokens(text)
            if used + msg_tokens > max_tokens * 0.97:
                break
            trimmed.append(msg)
            used += msg_tokens
        trimmed.reverse()  # 恢复时间顺序
        selected = trimmed

    return selected


# ============================================================
# 第四部分：历史摘要压缩（可选，需要 LLM）
# ============================================================

def compress_history(
    history: list[dict],
    llm_client,
    keep_recent: int = 2,
    role_key: str = "role",
    text_key: str = "text",
) -> str:
    """
    将历史对话压缩为：摘要 + 最近 N 轮原文

    对应 RAGFlow 的 tool_call_summary() + memory 的设计思路

    原始历史（10轮）：
      用户: HAK 180 怎么用？
      助手: HAK 180 烫金机的操作步骤是...
      用户: 温度怎么调？
      助手: 温度调节面板在...
      ...（后续轮次）

    压缩后：
      [早期对话摘要] 用户咨询了 HAK 180 烫金机的使用方法，已讨论了操作步骤和温度调节。
      [最近对话原文]
      用户: 那压力呢？
      助手: 压力调节...

    为什么要压缩？
    - 历史对话可能很长（比如 20 轮），全部放入 prompt 会挤占知识库文档的 token 预算
    - 早期对话对当前问题的相关性通常较低，压缩为摘要可以大幅节省 token
    - 最近 2-3 轮保留原文，因为它们和当前问题最相关

    :param history: 历史消息列表
    :param llm_client: LangChain ChatOpenAI 实例（用于生成摘要）
    :param keep_recent: 保留最近几轮的原文（默认 2 轮 = 4 条消息）
    :param role_key: 角色字段名
    :param text_key: 文本字段名
    :return: 压缩后的历史文本（可直接注入 prompt）
    """
    if not history:
        return "无历史对话"

    if len(history) <= keep_recent * 2:
        # 历史很短，不需要压缩
        return _format_history_text(history, role_key, text_key)

    # 分割：早期对话（需要压缩） + 最近对话（保留原文）
    recent_start = -(keep_recent * 2)
    early_history = history[:recent_start]
    recent_history = history[recent_start:]

    # 用 LLM 生成早期对话的摘要
    summary = _summarize_history(early_history, llm_client, role_key, text_key)

    # 拼接结果
    result = ""
    if summary:
        result += f"[早期对话摘要] {summary}\n"

    result += "[最近对话]\n"
    result += _format_history_text(recent_history, role_key, text_key)

    return result


def _format_history_text(history: list[dict], role_key: str, text_key: str) -> str:
    """将历史消息格式化为文本"""
    lines = []
    for msg in history:
        role = msg.get(role_key, "")
        text = msg.get(text_key, "")
        if not text:
            continue
        if role == "user":
            lines.append(f"用户: {text}")
        elif role == "assistant":
            lines.append(f"助手: {text}")
    return "\n".join(lines) if lines else "无历史对话"


def _summarize_history(
    history: list[dict], llm_client, role_key: str, text_key: str
) -> str:
    """
    用 LLM 将历史对话压缩为 1-2 句摘要

    对应 RAGFlow 的 tool_call_summary() 的思路：
    - 把冗长的内容喂给 LLM，要求输出 1-2 句话的摘要
    - 摘要保留核心信息（讨论了什么、达成了什么结论），丢弃细节
    """
    history_text = _format_history_text(history, role_key, text_key)
    if not history_text or history_text == "无历史对话":
        return ""

    prompt = f"""请将以下对话历史压缩为 1-2 句话的摘要，保留核心信息（讨论了什么话题、有什么结论），丢弃细节。

对话历史：
{history_text}

摘要："""

    try:
        response = llm_client.invoke(prompt)
        summary = (response.content or "").strip()
        # 去掉 qwen 可能输出的 <think> 标签
        import re
        summary = re.sub(r"<think>.*?</think>", "", summary, flags=re.DOTALL).strip()
        return summary
    except Exception as e:
        logger.warning(f"历史摘要生成失败，降级为原文: {e}")
        return history_text[:500]  # 降级：截取前 500 字符


# ============================================================
# 第五部分：组装函数（对应你原来的 step_2_construct_prompt）
# ============================================================

def build_context_with_budget(
    reranked_docs: list[dict],
    history: list[dict],
    model_max_tokens: int = 32768,
    doc_ratio: float = 0.60,
    history_ratio: float = 0.25,
    compress: bool = False,
    llm_client=None,
) -> tuple[str, str, int]:
    """
    按 token 预算组装知识库上下文和历史上下文

    这是本模块的核心组装函数，替代你原来 step_2_construct_prompt 中的截断逻辑

    预算分配（参考 RAGFlow 的设计）：
    - 模型上下文窗口的 95% 用于输入
    - 输入部分再按比例分配给文档、历史、system prompt + 问题

    :param reranked_docs: 重排序后的检索文档
    :param history: 历史对话
    :param model_max_tokens: 模型的上下文窗口大小（qwen-flash 通常 32768 或 131072）
    :param doc_ratio: 文档 token 预算占比
    :param history_ratio: 历史 token 预算占比
    :param compress: 是否对历史做摘要压缩
    :param llm_client: LLM 客户端（compress=True 时需要）
    :return: (context_str, history_str, used_tokens)
    """
    # 计算各部分的 token 预算
    input_budget = int(model_max_tokens * 0.95)  # 95% 用于输入
    doc_budget = int(input_budget * doc_ratio)
    history_budget = int(input_budget * history_ratio)

    # --- 文档部分 ---
    selected_docs, doc_tokens = select_docs_by_tokens(
        reranked_docs, doc_budget, text_key="text"
    )
    context_str = _format_docs(selected_docs)

    # --- 历史部分 ---
    if compress and llm_client:
        # 摘要压缩模式
        history_str = compress_history(history, llm_client, keep_recent=2)
        hist_tokens = num_tokens(history_str)
        if hist_tokens > history_budget:
            # 压缩后仍然超预算，再做 token 截断
            history_str = truncate_to_tokens(history_str, history_budget)
    else:
        # 滑动窗口模式（默认，更简单）
        selected_history = select_history_by_window(
            history, window_size=5, max_tokens=history_budget
        )
        history_str = _format_history_text(selected_history, "role", "text")

    used_tokens = doc_tokens + num_tokens(history_str)

    return context_str, history_str, used_tokens


def _format_docs(docs: list[dict]) -> str:
    """格式化文档列表为注入 prompt 的文本（模仿 RAGFlow 的 kb_prompt 输出格式）"""
    parts = []
    for i, doc in enumerate(docs, start=1):
        text = (doc.get("text", "") or "").strip()
        if not text:
            continue
        source = doc.get("source", "")
        chunk_id = doc.get("chunk_id", "")
        url = (doc.get("url", "") or "").strip()
        title = doc.get("title", "").strip()
        score = doc.get("score")

        meta_parts = [f"[{i}]"]
        if source:
            meta_parts.append(f"[{source}]")
        if chunk_id:
            meta_parts.append(f"[chunk_id={chunk_id}]")
        if url:
            meta_parts.append(f"[url={url}]")
        if score is not None:
            meta_parts.append(f"[score={float(score):.4f}]")
        if title:
            meta_parts.append(f"[title={title}]")

        formatted = " ".join(meta_parts) + "\n" + text
        parts.append(formatted)

    return "\n\n".join(parts) if parts else "无参考内容"
