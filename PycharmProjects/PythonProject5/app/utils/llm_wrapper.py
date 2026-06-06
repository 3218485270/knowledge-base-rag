import json

import tenacity
import logging
from typing import Type, TypeVar, Any, Dict
from json_repair import repair_json
from pydantic import BaseModel, ValidationError

try:
    from langchain_core.messages import BaseMessage, HumanMessage
except ImportError:
    BaseMessage = Any
    HumanMessage = Any

logger = logging.getLogger(__name__)
T = TypeVar('T', bound=BaseModel)
FALLBACK_JSON_INSTRUCTION = """
[紧急降级模式] 结构化提取失败。
你必须且只能输出合法的JSON字符串。
禁止输出任何解释，禁止使用markdown代码块标记。
直接以大括号开头。
"""




def safe_invoke_llm(
    client: Any,
    messages: Any,
    output_schema: Type[T] = None,
    fallback_defaults: Dict[str, Any] = None,
    fallback_prompt=None,
    max_retries: int = 2,
    model: str = "",
    enable_logger: bool = False
) -> Dict[str, Any]:
    """
    LLM 结构化调用包装器，支持 Function Calling / JSON 降级 / 兜底默认值

    :param client: LLM 客户端 (推荐传入 LangChain 客户端)
    :param messages: 消息列表
    :param output_schema: 期望的 Pydantic 结构
    :param fallback_defaults: 兜底字典，key 必须是 schema 中的字段名。
                              如果不传，则完全依赖 Pydantic 字段的 default 值生成空壳字典。
    :param max_retries: 网络重试次数
     :param model: 仅当 client 不支持 .invoke() 方法（即原生 OpenAI 客户端）时生效。
              LangChain 客户端的模型名请在创建 client 时指定。
    :param enable_logger: 是否打印完整的 prompt 和响应 (排错时开启)
    :return: 绝对安全的字典，结构一定符合 output_schema 的定义
    """

    # ==========================================
    # 阶段 0：纯文本模式 (无需结构化)
    # ==========================================
    if output_schema is None:
        try:
            res = client.invoke(messages) if hasattr(client, 'invoke') else client.chat.completions.create(model=model, messages=messages)
            content = res.content if hasattr(res, 'content') else res.choices[0].message.content
            return {"content": content or ""}
        except Exception as e:
            logger.error(f"纯文本调用失败: {e}")
            return {"content": ""}

    # ==========================================
    # 阶段 1：output_schema
    # ==========================================

    def _is_retryable(exc: BaseException) -> bool:
        """精准判断：只有网络超时、上下文超限才重试，Pydantic报错绝对不重试"""
        err_msg = str(exc).lower()
        return any(err in err_msg for err in ["timeout", "connection", "rate limit", "context_length", "maximum context", "token limit"])

    @tenacity.retry(
        stop=tenacity.stop_after_attempt(max_retries + 1),
        wait=tenacity.wait_exponential(multiplier=1, min=1, max=4),
        retry=tenacity.retry_if_exception(_is_retryable),
        before_sleep=lambda s: logger.warning(f"LLM异常重试 {s.attempt_number} 次...")
    )
    def _try_fc():
        if hasattr(client, 'with_structured_output'):
            fc_client = client.with_structured_output(output_schema)
            res = fc_client.invoke(messages)
            return res.model_dump()
        raise NotImplementedError("仅支持 LangChain 客户端")

    try:
        if enable_logger:
            logger.debug(f"【FC 请求】:\n{json.dumps(messages, ensure_ascii=False, indent=2, default=str)}")
        result = _try_fc()
        if enable_logger:
            logger.debug(f"【FC 响应】:\n{json.dumps(result, ensure_ascii=False, indent=2)}")
        return result

    except tenacity.RetryError as e:
        logger.error(f"FC 彻底失败(上下文超限?): {e.outcome.exception()}")
        return _get_default_result(output_schema, fallback_defaults)

    except Exception as e:
        logger.warning(f"FC 异常 [{type(e).__name__}], 启动降级...")

        # ==========================================
        # 阶段 2：降级模式（内置 JSON 修复引擎）
        # ==========================================
        try:
            if fallback_prompt:

                final_fallback = f"{fallback_prompt}\n\n[系统报错原因]: {str(e)}"
            else:
                # 如果你没传，就用默认的兜底话术 + 错误原因
                final_fallback = f"{FALLBACK_JSON_INSTRUCTION}\n\n[系统报错原因]: {str(e)}"
            if isinstance(messages, list) and messages and isinstance(messages[-1], dict):
                fallback_messages = messages + [{"role": "user", "content": final_fallback}]
            else:
                fallback_messages = messages + [HumanMessage(content=final_fallback)]

            raw_res = client.invoke(fallback_messages) if hasattr(client, 'invoke') else client.chat.completions.create(model=model, messages=fallback_messages)
            content = (raw_res.content if hasattr(raw_res, 'content') else raw_res.choices[0].message.content) or ""
            content = content.strip()

            if not content:
                raise ValueError("大模型返回空内容")

            # ====== 使用 json_repair 一步完成 修复 + 解析 ======
            parsed = repair_json(content, return_objects=True, logging=enable_logger)

            if enable_logger:
                logger.debug(f"【降级解析成功】:\n{parsed}")
            return output_schema(**parsed).model_dump()

        except Exception as fb_e:
            # ==========================================
            # 阶段 3：终极兜底
            # ==========================================
            logger.error(f"降级彻底失败: {fb_e}")
            if enable_logger and 'content' in locals():
                logger.error(f"【失败原始文本】:\n{content}")
            return _get_default_result(output_schema, fallback_defaults)


def _get_default_result(schema: Type[T], custom_defaults: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    通用兜底：优先用 custom_defaults 覆盖，剩下用 Pydantic 字段自身的 default 值。
    使用 model_construct 跳过必填字段校验，确保任何 schema 都能生成兜底字典。
    """
    dummy_dict = schema.model_construct().model_dump()

    if custom_defaults:
        for key, value in custom_defaults.items():
            if key in dummy_dict:
                dummy_dict[key] = value

    return dummy_dict
