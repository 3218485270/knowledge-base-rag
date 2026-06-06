import os
import sys

from app.utils.context_manager import build_context_with_budget
from app.utils.task_utils import add_running_task, add_done_task, set_task_result
from app.utils.sse_utils import push_to_session, SSEEvent
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger
from app.core.load_prompt import load_prompt
from app.lm.lm_utils import get_llm_client
from app.clients.mongo_history_utils import save_chat_message
import re

_IMAGE_BLOCK_MARKER = "【图片】"



def step_1_check_answer(state):
    """
     阶段一：检查 state 中是否已有 answer。
     - 若已存在：按需推送流式 delta（用于 SSE），并返回 True
     - 若不存在：返回 False
     """
    answer = state.get("answer",None)
    is_stream = state.get("is_stream")
    if answer:
        if is_stream:
            push_to_session(state["session_id"], SSEEvent.DELTA, {"delta": answer})
        else:
            set_task_result(state["session_id"], "answer", answer)
        return True
    else:
        return False

def step_2_construct_prompt(state):
    original_query = state.get("original_query", "")
    rewritten_query = state.get("rewritten_query", "")
    question = rewritten_query if rewritten_query else original_query
    history = state.get("history", [])
    item_names = state.get("item_names", [])
    reranked_docs = state.get("reranked_docs") or []

    # ===== 新增：用 token 预算管理上下文 =====
    # 如果你知道模型的上下文窗口大小，传入；否则用默认值 32768
    # qwen-flash 一般是 131072，qwen-plus 一般是 131072
    # 你可以在 .env 中配置 LLM_MAX_TOKENS=131072
    model_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "32768"))

    context_str, history_str, used_tokens = build_context_with_budget(
        reranked_docs=reranked_docs,
        history=history,
        model_max_tokens=model_max_tokens,
        doc_ratio=0.60,       # 60% 给知识库文档
        history_ratio=0.25,   # 25% 给历史对话
        compress=False,       # 暂不用摘要压缩，先用滑动窗口
        llm_client=None,
    )
    # ===== 新增结束 =====

    item_names_str = ",".join(item_names) if item_names else "无指定商品"
    prompt = load_prompt("answer_out",
                         context=context_str,
                         history=history_str,
                         item_names=item_names_str,
                         question=question)

    logger.info(f"组装后的提示词为：{prompt}")
    logger.info(f"上下文 token 用量: {used_tokens}/{int(model_max_tokens * 0.95)}")
    return prompt




def step_3_generate_response(state, prompt):
    llm=get_llm_client()
    session_id = state["session_id"]
    is_stream = state.get("is_stream")

    if is_stream:
        final_text = ""
        try:
            for chunk in llm.stream(prompt):
                delta=getattr(chunk,"content","")or ""
                if delta:
                    final_text+=delta
                    push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
        except Exception as e:
            logger.error(f"流式生成出错: {e}", exc_info=True)
            # 发生错误时，尝试推送到前端
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
        state["answer"] = final_text
    else:
        try:
            response = llm.invoke(prompt)
            content = response.content
            state["answer"] = content
            set_task_result(session_id,"answer",content)
        except Exception as e:
            state["answer"] ="抱歉，生成回答时出现错误。"
    return state


def _extract_images_from_answer(answer: str):
    """
    从 LLM 回答中解析【图片】区块，提取经大模型筛选后的图片 URL。
    提示词要求 LLM 在答案末尾输出如下格式：
        【图片】
        http://xxx/1.jpg
        http://xxx/2.png

    兼容变体：【图片】、【 图片 】、[图片]、[ 图片 ]（与前端正则一致）

    :param answer: LLM 生成的完整回答文本
    :return: (clean_answer, image_urls)
             clean_answer: 去掉【图片】区块后的纯文本答案
             image_urls: 大模型筛选后的图片 URL 列表
    """
    if not answer:
        return answer, []

    # 正则匹配【图片】区块（兼容空格和方括号变体），取最后一个
    pattern = re.compile(r'【\s*图片\s*】|\[\s*图片\s*\]')
    matches = list(pattern.finditer(answer))
    if not matches:
        return answer, []

    last_match = matches[-1]
    clean_answer = answer[:last_match.start()].rstrip()
    image_block = answer[last_match.end():].strip()

    # 逐行提取 URL（http/https 开头的非空行）
    image_urls = []
    seen = set()
    for line in image_block.splitlines():
        url = line.strip()
        if url and url.startswith(("http://", "https://")):
            if url not in seen:
                seen.add(url)
                image_urls.append(url)

    logger.info(f"从 LLM 回答中解析到 {len(image_urls)} 张精选图片")
    return clean_answer, image_urls


def _extract_images_from_docs(docs: list, limit: int = 5):
    """
    兜底方案：从检索文档的正文中用正则提取图片 URL。
    当 LLM 未输出【图片】区块时使用。
    """
    if not docs:
        return []
    img_pattern = re.compile(r'!\[.*?\]\((https?://\S+?\.(?:jpg|jpeg|png|gif|webp|bmp))\)', re.IGNORECASE)
    urls = []
    seen = set()
    for doc in docs:
        text = doc.get("text", "") or ""
        for m in img_pattern.finditer(text):
            url = m.group(1)
            if url not in seen:
                seen.add(url)
                urls.append(url)
                if len(urls) >= limit:
                    return urls
    return urls


def step_4_write_history(state, image_urls):
    session_id=state.get("session_id","default")
    answer=(state.get("answer") or "").strip()
    item_names=state.get("item_names",[])
    rewritten_query=state.get("rewritten_query","")
    try:
        if answer:
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=answer,
                rewritten_query=rewritten_query,
                item_names=item_names,
                image_urls=image_urls,
                message_id=None,
            )
    except Exception as e:
        # 写历史失败不应影响主链路
        logger.error(f"写入Mongo历史记录失败: {e}")

    return state

def node_answer_output(state: QueryGraphState) -> QueryGraphState:
    """
    1 判断state 中的answer是否已经存在，如果存在直接输出answer中的答案，注意判断是否需要流式输出需要则流式输出
    2 根据state中的问题、重新问题、历史对话、提问商品（item_names）、 重排内容 组织prompt 并调用llm 生成答案
    3 阶段三：调用大模型输出答案 注意判断是否需要流式输出需要则流式输出
    4 把答案写入到mongodb的history中 利用utils/mongo_history_utils.py中的save_chat_message方法
    5 做最后一次push操作（主要是为了触发前端图片渲染)
       {
          "answer": "HAK 180 烫金机的操作面板位于...（大模型生成的纯文本）...",
          "status": "completed",
          "image_urls": [
              "http://local-server/images/panel_view.jpg",
              "http://local-server/images/button_detail.jpg"
          ]
        }
    """
    logger.info("---node_answer_output (答案生成) 节点开始处理---")
    add_running_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 阶段一：检查answer是否存在,如果存在直接输出answer中的答案
    answer_exists = step_1_check_answer(state)

    # 阶段二  如果没有answer则 构建 Prompt
    if not answer_exists:
        prompt = step_2_construct_prompt(state)
        state["prompt"] = prompt

        # 阶段三：  如果没有answer则 调用大模型输出答案
        step_3_generate_response(state, prompt)

    # 从 LLM 回答中解析【图片】区块，拿到精选图片 + 干净文本
    raw_answer = state.get("answer", "")
    clean_answer, image_urls = _extract_images_from_answer(raw_answer)
    if clean_answer != raw_answer:
        state["answer"] = clean_answer
        # 同步更新 task_utils 中的 answer（非流式模式）
        if not state.get("is_stream"):
            set_task_result(state['session_id'], "answer", clean_answer)

    # 兜底：LLM 未输出【图片】区块时，从检索文档中提取图片
    if not image_urls:
        reranked_docs = state.get("reranked_docs") or []
        image_urls = _extract_images_from_docs(reranked_docs)
        if image_urls:
            logger.info(f"兜底：从检索文档中提取到 {len(image_urls)} 张图片")

    # 阶段四：把答案写入到mongodb的history中
    if state.get("answer"):
        logger.info("---写入MongoDB历史记录---")
        step_4_write_history(state, image_urls=image_urls)

    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 将 image_urls 存入 task_utils，供非流式接口读取
    if image_urls:
        set_task_result(state['session_id'], "image_urls", image_urls)

    # 阶段五: 流式输出结束，发送 final 事件 [最后兜底，确保图片都能争取渲染和结束]
    logger.info(f"---发送 final 事件---图片为：{image_urls}")
    if state.get("is_stream"):
        push_to_session(
            state['session_id'],
            SSEEvent.FINAL,
            {
                "answer": state["answer"],
                "status": "completed",
                "image_urls": image_urls  # 发送图片URL给前端
            }
        )

    logger.info("---node_answer_output 节点处理结束---")
    return state
