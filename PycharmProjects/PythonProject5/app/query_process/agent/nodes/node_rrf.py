import time
import sys
from typing import Any, Dict, List

from app.core.logger import logger
from app.utils.task_utils import add_running_task, add_done_task


def _as_entity_list(state_list)->list[Dict[str,Any]]:
    """
       将上游节点输出统一规整为 entity dict 列表。
       兼容：
       - dict: {"entity": {..属性名和对应的字.}, "distance": ...} 或直接就是 {...}
       - pymilvus Hit: 不是 dict，但通常支持 hit.get("entity") 或 hit.entity
       - 其他：当作 chunk_id
       """
    out:list[Dict[str,Any]] = []
    for doc in (state_list or []):
        if not doc:
            continue
        final_ent={}
        ##处理milvus
        if hasattr(doc,"entity") and hasattr(doc,"id"):
            entity_content = doc.entity
            if hasattr(entity_content,"to_dict"):
                final_ent=entity_content.to_dict()
            elif isinstance(entity_content,dict):
                final_ent=entity_content.copy()
            else :
                try:
                    final_ent=dict(entity_content)
                except:
                    pass
            if "id" not in final_ent and "chunk_id" not in final_ent:
                final_ent["id"]=doc.id
            if hasattr(doc,"distance"):
                final_ent["distance"]=doc.distance


        elif isinstance(doc,dict):
            if "entity" in doc:
                ent=doc["entity"]
                if isinstance(ent,dict):
                    final_ent=ent.copy()
                if "id" in doc and "id" not in final_ent:
                    final_ent["id"]=doc['id']
                if "distance" in doc :
                    final_ent["score"]=doc["distance"]
            else:
                final_ent=doc
        elif hasattr(doc,"get"):
            ent=doc.get("entity") or doc
            if isinstance(ent,dict):
                final_ent=ent
        if final_ent and isinstance(final_ent,dict):
            out.append(final_ent)
    return out
def reciprocal_rank_fusion(
        source_weights: list[tuple[Dict[str,Any],float]],
        k: int = 60,
        max_results: int = None,
) -> List[tuple]:
    """
        通用带权重的RRF算法实现
        :param source_weights:  列表，每个元素是(来源文档列表, 权重)的元组
                                例如: [([doc1, doc2], 1.0), ([doc2, doc3], 0.8)]
        :param k:     RRF 常数，默认 60。用于平滑排名影响，避免高排名文档占据过大优势。
        :param max_results: 只返回前 N 个，None 表示全部
        :return:      [(元素, RRF 得分), ...] 按得分降序排列
        """
    # 存储每个文档的总得分
    score_map = {}
    # 存储每个文档完整内容
    chunk_map = {}
    for docs, weights in source_weights:
        for rank, item in enumerate(docs, start=1):
            chunk_id = item.get("chunk_id") or item.get("id")
            if not chunk_id:
                logger.warning(
                    f"RRF Warning: item missing chunk_id/id: {list(item.keys()) if isinstance(item, dict) else item}")
                continue
            # RRF 公式核心
            # score += 权重 * (1 / (k + rank))
            score_map[chunk_id] = score_map.get(chunk_id, 0.0) + weights * (1.0 / (k + rank))
            chunk_map.setdefault(chunk_id, item)
    merged=[]
    for chunk_id,score in score_map.items():
        doc_item=chunk_map.get(chunk_id)
        merged.append((doc_item,score))
    merged.sort(key=lambda x:x[1],reverse=True)
    if max_results is not None:
        merged=merged[:max_results]
    return merged

def node_rrf(state):
    """
        RRF (Reciprocal Rank Fusion) 倒数排名融合节点

        功能：
        将来自不同检索源（如 Embedding 检索、HyDE 检索、知识图谱检索等）的结果进行融合排序。
        RRF 是一种无需训练的算法，仅根据文档在不同列表中的排名来计算最终得分。

        步骤：
        1. 提取各路检索结果：从 state 中获取 embedding_chunks 和 hyde_embedding_chunks。
        2. 结果标准化：将不同格式的检索结果统一转换为包含 chunk_id 的实体列表。
        3. 设置权重：为不同来源分配权重（当前配置：Embedding=1.0, HyDE=1.0）。
        4. 执行 RRF：计算融合分数并重新排序。
        5. 结果截断：保留 Top K 个结果。
        6. 更新状态：将融合后的结果存入 state["rrf_chunks"]。
        """
    print("---RRF---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    embedding_chunks=_as_entity_list(state.get("embedding_chunks"))
    hyde_embedding_chunks = _as_entity_list(state.get("hyde_embedding_chunks"))
    source_weights=[
        (embedding_chunks,1.0),
        (hyde_embedding_chunks,1.0)
    ]
    res=reciprocal_rank_fusion(source_weights,k=60,max_results=10)
    rrf_chunks=[doc for doc,_ in res]


    # ...
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"rrf_chunks": rrf_chunks}


# ================================
# 本地测试入口
# ================================
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_rrf 本地测试")
    print("=" * 50)

    mock_state = {
        "session_id": "test_rrf_session",
        "is_stream": False,
        "original_query": "万用表RS-12 使用说明？",
        "rewritten_query": "万用表RS-12 具体操作步骤是什么？",
        "item_names": ["万用表RS-12"]
    }

    try:
        from app.query_process.agent.nodes.node_search_embedding import node_search_embedding
        from app.query_process.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde

        emb_res = node_search_embedding(mock_state)
        hyde_res = node_search_embedding_hyde(mock_state)
        mock_state['embedding_chunks'] = emb_res.get("embedding_chunks") or []
        mock_state['hyde_embedding_chunks'] = hyde_res.get("hyde_embedding_chunks") or []

        result = node_rrf(mock_state)
        rrf_chunks = result.get("rrf_chunks", [])

        emb_cnt = len(mock_state.get("embedding_chunks") or [])
        hyde_cnt = len(mock_state.get("hyde_embedding_chunks") or [])

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        print(f"输入数量: Embedding={emb_cnt}, HyDE={hyde_cnt}")
        print(f"输出数量: {len(rrf_chunks)}")
        print("-" * 30)

        print("最终排名:")
        for i, doc in enumerate(rrf_chunks, 1):
            doc_id = doc.get("chunk_id") or doc.get("id")
            content = (doc.get("content") or "")[:20]
            print(f"Rank {i}: ID={doc_id}, Content={content}...")

        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")