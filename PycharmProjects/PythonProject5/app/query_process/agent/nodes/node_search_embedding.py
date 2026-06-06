import os
import sys

from app.clients.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from app.lm.embedding_utils import generate_embeddings
from app.utils.task_utils import  add_done_task,add_running_task
from app.core.logger import logger
def node_search_embedding(state):
    """
    核心节点函数：基于已确认商品名+改写后的用户问题，执行Milvus向量数据库混合检索
    流程：用户问题向量化 → 构造带商品名过滤的混合搜索请求 → 执行稠密+稀疏混合检索 → 返回检索结果
    :param state: Dict - 会话状态字典，包含上游传递的核心信息，关键字段：
                  {
                      "session_id": str,        # 会话唯一标识
                      "rewritten_query": str,   # step3改写后的完整用户问题（含商品名）
                      "item_names": list[str],  # step6已确认的标准化商品名列表
                      "is_stream": bool/None    # 是否为流式响应，可选
                  }
    :return: Dict - 检索结果字典，仅包含embedding_chunks字段，供下游节点使用：
             {
                 "embedding_chunks": List[Dict]  # Milvus检索结果列表，无结果则为空列表
                                                 # 每个元素为一条匹配的向量数据，含业务字段
             }
    """

    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    query = state.get("rewritten_query") or state.get("original_query") or ""  # 降级到原始查询，防止 None
    _item_names_raw = state.get("item_names",[])  # 提取已确认的标准化商品名列表（精准过滤用）
    if isinstance(_item_names_raw, str):
        # 字符串：先 strip，再按逗号/空格拆分
        item_names = [name.strip() for name in _item_names_raw.strip().split(",") if name.strip()]
    elif isinstance(_item_names_raw, list):
        # 列表：逐个元素 strip
        item_names = [str(name).strip() for name in _item_names_raw if name]
    else:
        # 其他类型（None、空值等）
        item_names = []
    logger.info(f"核心入参提取: query='{query}', item_names={item_names}")

    if not query:
        logger.warning("核心入参 query 为空，跳过向量检索")
        return {"embedding_chunks": []}

    # 2. 对改写后的用户问题执行向量化，生成BGEM3稠密+稀疏向量
    logger.info(f"开始为文本获取嵌入值: {query[:50]}..." if len(query) > 50 else f"开始为“{query}”文本获取嵌入值...")
    embeddings = generate_embeddings([query])
    dense_vec = embeddings.get("dense")[0]
    sparse_vec = embeddings.get("sparse")[0]
    collection_name=os.environ.get("CHUNKS_COLLECTION")
    if not item_names:
        return {"embedding_chunks":[]}
    quoted=",".join(f'"{item}"' for item in item_names)
    expr = f"item_name in [{quoted}]"
    reqs=create_hybrid_search_requests(
        dense_vector=dense_vec,
        sparse_vector=sparse_vec,
        expr=expr,
        limit=10,
    )
    try:
        client=get_milvus_client()
        res=hybrid_search(
            client=client,
            collection_name=collection_name,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),  # 稠/稀疏向量评分权重配比，各占50%（可按业务调优）
            norm_score=True,  # 开启评分归一化，将距离值转为0-1区间的相似度评分
            limit=5,  # 最终返回的TOP5相似度最高结果
            output_fields=["chunk_id", "content", "item_name"]  # 指定返回的业务字段
        )
    except Exception as e:
        logger.error(f"搜索向量失败,{str(e)}")
        return {"embedding_chunks": []}

    hit_count = len(res[0]) if res and len(res) > 0 else 0
    logger.info(f"节点 search_embedding 处理成功，检索到 {hit_count} 条相关片段")
    if hit_count > 0:
        logger.debug(f"Top1 检索结果示例: {res[0][0]}")

    # 标记当前任务完成，更新任务状态
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 6. 构造并返回结果：若检索结果非空，取res[0]（适配Milvus批量搜索格式），否则返回空列表
    # res[0]为当前单条查询的检索结果，包含TOP5匹配的向量数据及业务字段
    return {"embedding_chunks": res[0] if res else []}


if __name__ == "__main__":
    # 模拟测试数据
    test_state = {
        "session_id": "test_search_embedding_001",
        "rewritten_query": "万用表RS-12 烫金机使用说明",  # 模拟改写后的查询
        "item_names": ["万用表RS-12"],  # 模拟已确认的商品名
        "is_stream": False
    }

    print("\n>>> 开始测试 node_search_embedding 节点...")
    try:
        # 执行节点函数
        result = node_search_embedding(test_state)
        logger.info(f"检索结果汇总：{result}")
        # 验证结果
        chunks = result.get("embedding_chunks", [])
        print(f"\n>>> 测试完成！检索到 {len(chunks)} 条结果")

        if chunks:
            print("\n>>> Top 1 结果详情:")
            top1 = chunks[0]
            # 打印关键字段（注意：entity字段可能包含具体业务数据）
            print(f"ID: {top1.get('id')}")
            print(f"Distance: {top1.get('distance')}")
            entity = top1.get('entity', {})
            print(f"Item Name: {entity.get('item_name')}")
            print(f"Content Preview: {entity.get('content', '')[:100]}...")
        else:
            print("\n>>> 警告：未检索到任何结果，请检查 Milvus 数据或 item_names 是否匹配")

    except Exception as e:
        logger.error(f"测试运行失败: {e}", exc_info=True)