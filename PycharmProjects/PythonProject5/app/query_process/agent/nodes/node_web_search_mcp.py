import json
import time
import sys

from agents.mcp import MCPServerSse, MCPServerStreamableHttp
import asyncio
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from app.conf.bailian_mcp_config import mcp_config
from app.utils.task_utils import add_done_task, add_running_task

DASHSCOPE_BASE_URL_SSE = mcp_config.mcp_base_url
DASHSCOPE_API_KEY = mcp_config.api_key
DASHSCOPE_BASE_URL_STREAMABLE = mcp_config.mcp_streamable_url


async def mcp_call(query: str):
    search_mcp = MCPServerSse(
        name="search_mcp",
        params={
            "url": DASHSCOPE_BASE_URL_SSE,
            "headers": {"Authorization": f"Bearer {DASHSCOPE_API_KEY}"},
            "timeout": 300,
            "sse_read_timeout": 300
        }
    )
    try:
        await search_mcp.connect()
        result = await search_mcp.call_tool(
            tool_name="bailian_web_search",
            arguments={"query": query, "count": 5},
        )
        return result
    finally:
        await search_mcp.cleanup()


async def mcp_call_streamable(query: str):
    search_mcp = MCPServerStreamableHttp(
        name="search_mcp",
        params={
            "url": DASHSCOPE_BASE_URL_STREAMABLE,
            "headers": {"Authorization": DASHSCOPE_API_KEY},
            "timeout": 300,
            "sse_read_timeout": 300,
            "terminate_on_close": True,
        },
        max_retry_attempts=2)
    try:
        await search_mcp.connect()
        result = await search_mcp.call_tool(
            tool_name="bailian_web_search",
            arguments={"query": query, "count": 5},

        )
        return result
    finally:
        await search_mcp.cleanup()


def node_web_search_mcp(state):
    """
    节点功能，调用外部搜索引擎补充信息
    :param state:
    :return:
    """
    add_running_task(state.get("session_id"), sys._getframe().f_code.co_name, state.get("is_stream"))
    query = state.get("rewritten_query", "")
    docs = []
    if query:
        result = asyncio.run(mcp_call_streamable(query))
        if result:
            pages = json.loads(result.content[0].text).get("pages") or []
            for item in pages:
                snippet = (item.get("snippet") or "").strip()
                url = (item.get("url") or "").strip()
                title = (item.get("title") or "").strip()
                if not snippet:
                    continue
                docs.append({"title": title, "url": url, "snippet": snippet})
            print("MCP 搜索结果:", docs)

    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state["is_stream"])
    print("---node-web-search-mcp处理结束---")
    if docs:
        return {"web_search_docs": docs}
    return {}


if __name__ == "__main__":
    out = asyncio.run(mcp_call_streamable("帮我搜索今天AI行业三条新闻并总结"))
    print(out)
