
import os
import sys
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import interrupt

from app.core.load_prompt import load_prompt
from app.query_process.agent.schemas import ItemExtraction, ItemChoiceResolution
from app.query_process.agent.state import QueryGraphState
from app.utils.query_rewriter import full_question_sync
from app.utils.task_utils import add_running_task, add_done_task
from app.clients.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names
from app.lm.lm_utils import get_llm_client
from app.lm.embedding_utils import generate_embeddings
from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from dotenv import load_dotenv,find_dotenv
from app.core.logger import logger

load_dotenv(find_dotenv())

from app.utils.llm_wrapper import safe_invoke_llm

def _clean_history_for_state(raw_history: list) -> list:
    """
    清洗 MongoDB 历史记录，移除 ObjectId 等不可序列化的字段。
    确保 LangGraph 的 State 可以被 msgpack 正常序列化存入 Checkpoint。
    """
    clean_list = []
    for r in raw_history:
        clean_list.append({
            "_id": str(r.get("_id")) if r.get("_id") else "",
            "role": r.get("role", ""),
            "text": r.get("text", ""),
            "rewritten_query": r.get("rewritten_query", ""),
            "item_names": r.get("item_names", []),

        })
    return clean_list
def step_3_extrcat_info(original_query, history):
    client = get_llm_client()

    # 1. 拼装历史记录
    history_text = ""
    for msg in history:
        history_text += f"{msg['role']}:{msg['text']}\n"

    # 2. 构造正规军 Prompt
    prompt = load_prompt("rewritten_itemnames", history_text=history_text, query=original_query)
    messages = [
        SystemMessage(content="你是一个专业的客服助手,擅长理解用户意图和提取关键信息"),
        HumanMessage(content=prompt)
    ]
    fallback_text = """
    注意！你上一次的回答格式错误了，导致系统解析失败。
    请严格按照以下格式重新回答，不要输出任何其他字：
   {
    "item_names": ["商品A", "商品B"],
   
}
    """
    return safe_invoke_llm(
        client=client,
        messages=messages,
        output_schema=ItemExtraction,
        fallback_defaults={
            "item_names": [],
        },
        fallback_prompt=fallback_text,
        max_retries=2  #  attempt = retries + 1，写 2 就是试 3 次
        # enable_logger=True  # 排错时可以打开
    )


def step_4_vectorize_and_query(item_names):
    """
        把分析出的item_names逐个向量化（BGEM3模型），并在Milvus向量数据库(kb_item_names)中执行混合搜索，获取匹配评分
        :param item_names: 列表[字符串] - step3提取的商品名列表（如["苹果15", "华为P60"]）
        :return: 列表[字典] - 每个商品名的向量化+搜索结果，格式：
             [
                 {
                     "extracted_name": "提取的原始商品名",  # 如"苹果15"
                     "matches": [                          # 该商品名的TopN匹配结果，无则空列表
                         {
                             "item_name": "数据库中的商品名",  # Milvus中存储的标准化商品名
                             "score": 0.98                  # 混合搜索的相似度评分（0-1，越高越相似）
                         },
                         ...
                     ]
                 },
                 ...
             ]
     """
    logger.info(f"Step 4: Starting vectorization and query for items: {item_names}")
    # 初始化最终返回结果列表，存储每个商品名的向量化查询结果
    results = []
    # 获取Milvus向量数据库的客户端连接对象（已完成初始化和连接校验）
    client = get_milvus_client()
    if not client:
        logger.error("Failed to connect to Milvus")
        return results
    collection_name = os.environ.get("ITEM_NAME_COLLECTION")
    if not collection_name:
        logger.error("No collection name found in env")
        return results
    embeddings = generate_embeddings(item_names)
    for i in range(len(item_names)):
        try:
            logger.info(f"Step 4: 正在处理商品 {i + 1}/{len(item_names)}: {item_names[i]}")
            # 从批量生成的向量结果中，取出当前商品名对应的稠密向量（高维连续值，如[0.12, 0.35,...]）
            dense_vector = embeddings.get("dense")[i]
            # 从批量生成的向量结果中，取出当前商品名对应的稀疏向量（键值对，如{100:0.747, 205:0.664}）
            sparse_vector = embeddings.get("sparse")[i]
            reqs = create_hybrid_search_requests(
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                limit=5
            )
            logger.info(f"Step 4: 正在 Milvus 集合 '{collection_name}' 中执行混合搜索: '{item_names[i]}'")
            search_res = hybrid_search(
                client=client,
                collection_name=collection_name,
                reqs=reqs,
                ranker_weights=(0.8,0.2),
                limit=5,
                norm_score=True,
                output_fields=["item_name"]

            )
            logger.info(f"Step 4: '{item_names[i]}' 搜索完成。找到 {len(search_res[0]) if search_res else 0} 个匹配项。")
            matches=[]
            ##  # hit格式：{"id": 数据库ID, "distance": 相似度评分, "entity": {"item_name": "标准化商品名"}}
            if search_res and len(search_res)>0:
                for hit in search_res[0]:
                    matches.append(
                        {
                            "item_name": hit.get("entity", {}).get("item_name"),
                            "score": hit.get("distance")
                        }
                    )
            results.append({
                    "extracted_name":item_names[i],
                    "matches":matches,
                })
        except Exception as e:
            logger.error(f"Step 4: 查询商品名 '{item_names[i]}' 时出错: {e}")
    return results



def step_5_align_item_names(query_result):
    """
       5 根据Milvus搜索评分，逐个对齐step3提取的item_names，生成「确认商品名」和「候选商品名」
       对齐规则（优先级a>b>c>d）：
               a  如果只有一个匹配结果评分高于0.85 → 直接确认该商品名
               b  如果多条匹配结果评分超过0.85 → 优先取与原始提取名相同的，无则取分数最高的
               c  如果无0.85分以上结果 → 取分数≥0.6的最高前5个作为候选
               d  如果无0.6分及以上结果 → 不返回任何商品名（确认+候选均为空）
       :param query_results: 列表[字典] - step4的返回结果，每个商品名的搜索匹配数据（格式同step4返回值）
       :return: 字典 - 商品名对齐结果，包含确认列表和候选列表，格式：
                {
                    "confirmed_item_names": ["确认商品名1", "确认商品名2"],  # 去重后的确认商品名，无则空列表
                    "options": ["候选商品名1", "候选商品名2", ...]          # 去重后的候选商品名，无则空列表
                }
       """
    # 初始化确认商品名列表（符合高置信度规则的商品名）
    confirmed_item_names: List[str] = []
    # 初始化候选商品名列表（低置信度，需用户确认的商品名）
    options: List[str] = []
    for res in query_result:
        # 提取原始的数据，商品名和匹配结果
        extracted_name = (res.get("extracted_name", "")).strip()
        # 获取匹配的商品名，无就获取空列表
        matches = res.get("matches", []) or []
        if not matches:
            continue

        matches.sort(key=lambda x:x.get("score", 0), reverse=True)
        high=[ m for m in matches if m.get("score", 0) >= 0.85]
        mid=[m for m in matches if m.get("score", 0) >=0.6]

        # 添加日志，查看评分情况
        logger.info(f"Step 5: 商品 '{extracted_name}' 的匹配结果：")
        for m in matches:
            logger.info(f"  - {m.get('item_name')}: {m.get('score', 0):.4f}")
        logger.info(f"  高分匹配(>=0.85): {len(high)} 个，中分匹配(>=0.6): {len(mid)} 个")

        if len(high)==1:
            confirmed_item_names.append(high[0]["item_name"])
            continue
        if (len(high)>1):
            # 初始化选中结果为None，优先匹配原始提取名
            picked = None
            # 若原始提取名非空，优先取与原始名相同的匹配结果
            if extracted_name:
                for m in high:
                    item_name=m.get("item_name", "")
                    if item_name==extracted_name:
                        picked = m
                        break
            if picked is None:
                picked = high[0]
            confirmed_item_names.append(picked.get("item_name"))
            continue
        if len(mid) > 0:
            # 取中置信度结果的前5个，加入候选列表
            for m in mid[:5]:
                options.append(m.get("item_name"))

            # 规则d: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空
            # 返回最终对齐结果：确认列表和候选列表均做去重处理（list(set())）

    logger.info(f"Step 5: 最终结果 - 确认商品名: {confirmed_item_names}, 候选商品名: {options}")
    return {
            "confirmed_item_names": list(set(confirmed_item_names)),  # 去重，避免重复确认
            "options": list(set(options))  # 去重，避免重复候选
        }




def step_6_check_confirmation(state, align_result, session_id, history, rewritten_query):
    """
      6 检查step5对齐后的商品名状态，分3种分支更新会话状态（state），并同步更新历史消息的商品名关联
      :param state: 字典 - 原始会话状态，包含session_id/original_query等核心字段
      :param align_result: 字典 - step5的对齐结果（格式同step5返回值）
      :param session_id: 字符串 - 会话唯一标识
      :param history: 列表[字典] - 近期会话历史（格式同step3的history入参）
      :param rewritten_query: 字符串 - step3改写后的完整问题
      :return: 字典 - 更新后的会话状态，包含item_names/answer/rewritten_query等字段
      """
    # 从对齐结果中提取确认商品名列表，无则空列表
    confirmed = align_result.get("confirmed_item_names", [])
    # 从对齐结果中提取候选商品名列表，无则空列表
    options = align_result.get("options", [])
    if confirmed:
        ids_to_update = []
        for msg in history:
            item_name = msg.get("item_name", "")
            if not item_name:
                mid = msg.get("_id")  # 提取消息唯一ID
                if mid:
                    ids_to_update.append(str(mid))
        if ids_to_update:
            update_message_item_names(ids_to_update, confirmed)
        state["item_names"] = confirmed
        state["rewritten_query"] = rewritten_query
        # 若状态中存在旧答案，删除（避免干扰后续流程）
        if "answer" in state:
            del state["answer"]
        # 返回更新后的状态
        return state
    if options:
        options_str="、".join(options[:3])
        question = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"

        state["item_names"] = []
        state["pending_options"] = options  # 保存候选项到 State，等会恢复时用
        logger.info(session_id+"触发中断")
        #  发起中断！图执行在此暂停，返回给前端
        interrupt({"question": question, "options": options})
        logger.info("Step 6: 从中断恢复，开始解析用户选择...")
        user_reply = state.get("original_query", "")  # 前端传入的用户最新输入
        pending_opts = state.get("pending_options", [])
        client=get_llm_client()
        resolve_prompt=load_prompt("candidate_match", pending_opts=pending_opts, user_reply=user_reply)
        messages=[HumanMessage(content=resolve_prompt)]
        fallback_text = """
               格式错误！请严格按照以下 JSON 格式返回，不要输出任何其他字：
               {"chosen_item": "选中的产品名或空字符串"}
               """
        choice_res=safe_invoke_llm(
            client=client,
            messages=messages,
            output_schema=ItemChoiceResolution,
            fallback_prompt=fallback_text,
        )
        chosen = choice_res.get("chosen_item", "")
        if chosen and chosen in pending_opts:
            logger.info(f"Step 6: 用户选择匹配成功 -> {chosen}")
            state["item_names"] = [chosen]
            state["rewritten_query"] = f"关于{chosen}，" + rewritten_query
            if "answer" in state:
                del state["answer"]
            # 匹配成功后清理暂存区
            if "pending_options" in state:
                del state["pending_options"]
        else:
            logger.warning(f"Step 6: 用户选择匹配失败 (提取出: {chosen}，不在候选 {pending_opts} 中)，继续询问")

            # 保持 pending_options 不变，重新触发中断让用户再次选择
            interrupt({"question": "抱歉，没太明白您的意思，请从上述选项中选择具体型号。", "options": pending_opts})
        return state
    # 分支 C: 无匹配结果，设置空的 item_names，让后续节点处理
    state["item_names"] = []
    return state



def step_7_write_history(state, session_id, history, rewritten_query, message_id):
    """
       7 把本次处理的核心信息（用户问题、助手答案、商品名、改写查询）写入MongoDB的会话历史
       包含2个核心操作：1. 写入助手答案（若有）；2. 更新用户原始问题的关联信息
       :param state: 字典 - step6更新后的会话状态，包含answer/item_names等字段
       :param session_id: 字符串 - 会话唯一标识
       :param history: 列表[字典] - 近期会话历史（无实际业务逻辑，预留扩展）
       :param rewritten_query: 字符串 - step3改写后的完整问题
       :param message_id: 字符串 - 本次用户问题的消息唯一ID（step2生成）
       :return: 字典 - 最终的会话状态（无额外修改，直接返回入参state）
       """
    if state.get("answer"):
        save_chat_message(
            session_id=session_id,
            role="assistant",
            text=state["answer"],
            rewritten_query="",
            item_names=state.get("item_names", []),

        )
    save_chat_message(
        session_id=session_id,  # 会话ID，关联所属会话
        role="user",  # 消息角色：用户
        text=state["original_query"],  # 消息内容：用户原始查询
        rewritten_query=rewritten_query,  # 补充step3改写后的完整问题
        item_names=state.get("item_names", []),  # 补充关联的商品名列表
        message_id=message_id  # 消息ID，指定更新已存在的用户消息（而非新增）
    )

    # 返回最终会话状态，供下游节点使用
    return state


def resolve_user_choice(pending_opts: list, user_reply: str) -> str:
    """
    从候选列表中匹配用户选择。
    当 invoke(None) 恢复时不会重新执行节点，需要在 run_query_graph 中调用此函数。
    返回匹配到的商品名，未匹配返回空字符串。
    """
    if not pending_opts or not user_reply:
        return ""
    client = get_llm_client()
    resolve_prompt =load_prompt("candidate_match", pending_opts=pending_opts,
  user_reply=user_reply)
    messages = [HumanMessage(content=resolve_prompt)]
    fallback_text = """
           格式错误！请严格按照以下 JSON 格式返回，不要输出任何其他字：
           {"chosen_item": "选中的产品名或空字符串"}
           """
    choice_res = safe_invoke_llm(
        client=client,
        messages=messages,
        output_schema=ItemChoiceResolution,
        fallback_prompt=fallback_text,
    )
    chosen = choice_res.get("chosen_item", "")
    if chosen and chosen in pending_opts:
        logger.info(f"resolve_user_choice: 匹配成功 -> {chosen}")
        return chosen
    logger.warning(f"resolve_user_choice: 匹配失败 (提取出: {chosen}，不在候选 {pending_opts} 中)")
    return ""


def node_item_name_confirm(state:QueryGraphState):
    """
    节点功能：确认用户问题中的核心商品名称。
    输入：state['original_query']
    输出：更新 state['item_names']
    """
    print(f"---node_item_name_confirm---开始处理")
    # 记录任务开始
    session_id = state["session_id"]
    original_query = state.get("original_query", "")
    is_stream = state.get("is_stream", False)


    # 如果 item_names 已被外部设置（如 run_query_graph 通过 update_state 设置），
    # 说明用户选择已处理完毕，跳过所有步骤
    if state.get("item_names"):
        logger.info(f"Node: item_names 已被设置为 {state['item_names']}，跳过处理")
        return state

    ##获取历史信息
    is_resuming = "pending_options" in state and state["pending_options"]

    if is_resuming:
        logger.info("Node: 检测到 Checkpoint 恢复，跳过 Step 3/4/5，直接进入 Step 6 解析选择")
        history = state.get("history", [])
        rewritten_query = state.get("rewritten_query", original_query)
        align_result = {
            "confirmed_item_names": [],
            "options": state["pending_options"]
        }
    else:
        # 正常首次执行流程
        add_running_task(session_id, sys._getframe().f_code.co_name, is_stream)


        raw_history = get_recent_messages(session_id, limit=10)
        history = _clean_history_for_state(raw_history)

        # ===== 新增：多轮对话改写 =====
        # 先用 full_question 把省略/指代补全为完整问题
        if len(history) > 1:
            llm_client = get_llm_client()
            standalone_query = full_question_sync(history, llm_client)
        else:
            standalone_query = original_query


        # 用改写后的问题做商品名提取（效果更好）
        extract_res = step_3_extrcat_info(standalone_query, history)

        item_names=extract_res.get("item_names", [])
        rewritten_query=standalone_query
        state["rewritten_query"] = standalone_query
        state["history"] = history  # 保存历史，供后续节点或恢复时使用

        align_result = {}
        if len(item_names) > 0:
            query_result = step_4_vectorize_and_query(item_names)
            align_result = step_5_align_item_names(query_result)
        else:
            logger.info("Node: 未提取到商品名，跳过向量检索")

        add_done_task(session_id, "node_item_name_confirm", is_stream)

    # 6. 检查确认状态 (这里可能会触发 interrupt)
    state = step_6_check_confirmation(state, align_result, session_id, history, rewritten_query)
    # 如果 step_6 触发了 interrupt，下面的代码在本次请求中不会执行！
    # 只有当分支A直接通过，或者分支B/C恢复后通过，才会走到这里
    # 7. 写入历史记录 (只有图真正往下走时才写)
    if not is_resuming:
        save_chat_message(
            session_id=session_id,
            role="user",
            text=original_query,
            rewritten_query=rewritten_query or "",
            item_names=state.get("item_names", [])  # 如果是分支A/C，这里会有值；分支B此时为空
        )

        # 如果产生了助手回答（分支B反问，或者分支C无结果），必须在 interrupt 之前保存！
        # 历史记录里也有他问过的痕迹和系统的反问。
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=state["answer"],
                rewritten_query="",
                item_names=[]
            )

    else:
        # --- 恢复执行 (用户做出了选择，从断点继续) ---
        # 此时不需要再写用户的 original_query (即"我选HAK 180")，因为这句话只是用来恢复图的信号
        # 但如果恢复后，依然没有匹配成功（用户乱回），导致又生成了 answer，我们需要把这个新的反问写进去
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=state["answer"],
                rewritten_query="",
                item_names=[]
            )
    if "pending_options" in state:
        del state["pending_options"]
    # 将 history 存入 state，供后续节点（如 node_answer_output）使用
    state["history"] = history
    add_done_task(session_id, "node_item_name_confirm", is_stream)
    logger.info(f"Node: 本轮处理结束, Current Item Names: {state.get('item_names')}")
    return state


