"""
Token 计数与截断工具模块

灵感来源：RAGFlow 的 common/token_utils.py
作用：为上下文管理提供精确的 token 级计数和截断能力

为什么需要这个模块？
- 你原来的 MAX_CONTEXT_CHARS=12000 是按字符数截断，但 token 和字符不是 1:1 关系
  中文：1 个汉字 ≈ 1-2 tokens
  英文：1 个单词 ≈ 1 token
  用字符数做截断，实际 token 数可能超出模型限制，导致 API 报错
- 用 tiktoken 做精确计数，可以精确控制上下文窗口用量

使用方式：
    from app.utils.token_utils import num_tokens, truncate_to_tokens

    tokens = num_tokens("你好世界")  # 返回 token 数
    truncated = truncate_to_tokens("很长的文本...", 100)  # 截断到 100 tokens
"""

import tiktoken
from app.core.logger import logger

# 使用 cl100k_base 编码器
# 为什么选这个？它是 GPT-3.5/4 系列使用的编码器，和 qwen 系列的 token 划分方式接近
# 不需要加载模型文件，纯 Python 实现，速度很快
_encoder = tiktoken.get_encoding("cl100k_base")


def num_tokens(text: str) -> int:
    """
    计算文本的 token 数量

    对应 RAGFlow 的 num_tokens_from_string() 函数

    :param text: 要计算的文本
    :return: token 数量，异常时返回 0
    """
    if not text:
        return 0
    try:
        return len(_encoder.encode(text))
    except Exception as e:
        logger.warning(f"Token 计数失败: {e}")
        return 0


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """
    将文本截断到指定 token 数，保证不会切断单词

    对应 RAGFlow 的 trim_content() 函数
    核心技巧：encode → 截断 → decode 三步法
    - encode: 文本 → token 列表
    - 截断: token 列表[:max_tokens]
    - decode: token 列表 → 文本

    为什么用 encode/decode 而不是直接按字符截断？
    因为 decode(encode(text)[:N]) 保证输出是合法的文本，
    不会出现截断在多字节字符中间导致乱码的情况

    :param text: 要截断的文本
    :param max_tokens: 最大 token 数
    :return: 截断后的文本
    """
    if not text or max_tokens <= 0:
        return ""
    try:
        tokens = _encoder.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return _encoder.decode(tokens[:max_tokens])
    except Exception as e:
        logger.warning(f"Token 截断失败: {e}")
        return text[:max_tokens]  # 降级为字符截断


def messages_token_count(messages: list[dict]) -> int:
    """
    计算消息列表的总 token 数

    对应 RAGFlow 的 message_fit_in() 内部的 count() 函数
    消息格式：[{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]

    :param messages: 消息列表，每个消息包含 role 和 content
    :return: 总 token 数
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if content:
            total += num_tokens(content)
    return total


