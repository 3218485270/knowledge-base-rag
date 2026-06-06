from pathlib import Path
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette import status
from starlette.middleware.cors import CORSMiddleware
from app.core.logger import logger
from typing import Optional

from app.utils.task_utils import *
from app.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app.clients.mongo_history_utils import *
from app.query_process.agent.main_graph import query_app
from app.query_process.agent.nodes.node_item_name_confirm import resolve_user_choice

# 导入微信适配器
from weixin_agent_adapter import weixin_adapter

class QueryRequest(BaseModel):
    query:str=Field(...,description="查询内容")
    session_id:str=Field(None,description="会话ID")
    is_stream:bool=Field(False,description="是否流式返回")

class CommandRequest(BaseModel):
    text: str = Field(..., description="命令文本")

class CommandResponse(BaseModel):
    is_command: bool = Field(..., description="是否是命令")
    response: Optional[str] = Field(None, description="命令响应")


app=FastAPI(title="query service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/health")
async def health():
        return {"ok": True}

##微信专用
@app.post("/command", response_model=CommandResponse)
async def handle_command(request: CommandRequest):
    """
    处理微信命令接口

    如果是命令，返回命令响应
    如果不是命令，返回 is_command=false
    """
    try:
        response = weixin_adapter.handle_command(request.text)
        if response:
            logger.info(f"命令处理: {request.text} -> {response[:50]}...")
            return CommandResponse(is_command=True, response=response)
        else:
            return CommandResponse(is_command=False, response=None)
    except Exception as e:
        logger.error(f"命令处理异常: {e}")
        return CommandResponse(is_command=False, response=None)
@app.get("/chat.html")
async def chat():
    current_dir_parent_path = Path(__file__).absolute().parent.parent
    chat_html_path = current_dir_parent_path / "page" / "chat.html"
    if not chat_html_path.exists():
        logger.error(f"页面不存在：{chat_html_path}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail=f"没有查询到该页面，地址为{chat_html_path}")
    return FileResponse(chat_html_path)


def run_query_graph(session_id: str, user_query: str, is_stream: bool):
    logger.info(f"[{session_id}] 开始执行查询流程，流式模式：{is_stream}")
    config = {"configurable": {"thread_id": session_id}}

    try:
        current_state = query_app.get_state(config)

        if current_state.next:
            logger.info(f"[{session_id}] 检测到未完成的 Checkpoint，准备从断点恢复...")
            pending_opts = current_state.values.get("pending_options", [])
            if pending_opts:

                # 有待处理选项：用 LLM 匹配用户选择
                if user_query.strip() not in pending_opts:
                    chosen = resolve_user_choice(pending_opts, user_query)
                    if chosen:
                        # 匹配成功：更新 item_names，清理 pending_options，图继续执行后续节点
                        # rewritten_query 必须显式传入，因为 interrupt 回滚了 step3 对 state 的修改
                        original_query = current_state.values.get("original_query", user_query)
                        query_app.update_state(config, {
                            "original_query": original_query,
                            "rewritten_query": f"关于{chosen}，{original_query}",
                            "item_names": [chosen],
                            "pending_options": [],
                        })
                        logger.info(f"[{session_id}] 用户选择匹配成功: {chosen}，继续执行后续流程")
                    else:
                        # 匹配失败：保留 pending_options，重新触发中断
                        question = f"抱歉，没太明白您的意思，请从以下选项中选择：{'、'.join(pending_opts[:3])}"
                        query_app.update_state(config, {"original_query": user_query})
                        set_task_result(session_id, "status", "interrupted")
                        set_task_result(session_id, "question", question)
                        set_task_result(session_id, "options", pending_opts)
                        set_task_result(session_id, "answer", question)
                        # 流式模式下推送中断事件给前端
                        if is_stream:
                            push_to_session(session_id, "interrupted", {
                                "status": "interrupted",
                                "question": question,
                                "options": pending_opts,
                                "answer": question,
                            })
                            push_to_session(session_id, SSEEvent.CLOSE, {})
                        return {
                            "status": "interrupted",
                            "message": "需要确认商品型号",
                            "session_id": session_id,
                            "question": question,
                            "options": pending_opts,
                            "answer": question,
                        }
                else:
                    original_query = current_state.values.get("original_query", user_query)
                    query_app.update_state(config, {
                        "original_query": original_query,
                        "rewritten_query": f"关于{user_query.strip()}，{original_query}",
                        "item_names": [user_query.strip()],
                        "pending_options": [],
                    })

            else:
                query_app.update_state(config, {"original_query": user_query}, as_node="node_item_name_confirm")
            #  核心：传入 None 让图从断点继续走
            query_app.invoke(None, config)
        else:
            # 全新对话
            default_state = {"original_query": user_query, "session_id": session_id, "is_stream": is_stream}
            query_app.invoke(default_state, config)

        #  核心修改：invoke 执行完毕后，重新拿一次最新状态！
        final_state = query_app.get_state(config)
        state_values = final_state.values

        # 判断是否被中断（final_state.next 非空说明有未完成的节点）
        if final_state.next:
            # 从 interrupt 的参数中获取 question 和 options
            question = ""
            options = []
            if final_state.tasks:
                for task in final_state.tasks:
                    if task.interrupts:
                        for interrupt_value in task.interrupts:
                            if hasattr(interrupt_value, 'value'):
                                question = interrupt_value.value.get("question", "")
                                options = interrupt_value.value.get("options", [])
                                break

            # interrupt() 调用时对 state 的修改不会被持久化到 checkpoint
            # 需要通过 update_state 显式保存 pending_options，否则恢复时检测不到
            if options:
                query_app.update_state(config, {"pending_options": options})
                logger.info(f"[{session_id}] 已通过 update_state 保存 pending_options: {options}")

            logger.info(f"[{session_id}] 图执行被中断，等待用户确认商品型号")

            result = {
                "status": "interrupted",
                "message": "需要确认商品型号",
                "session_id": session_id,
                "question": question,
                "options": options,
                "answer": question,
            }
            # 存储到任务结果中
            set_task_result(session_id, "status", "interrupted")
            set_task_result(session_id, "question", result["question"])
            set_task_result(session_id, "options", result["options"])
            set_task_result(session_id, "answer", result["answer"])
            # 流式模式下推送中断事件给前端
            if is_stream:
                push_to_session(session_id, "interrupted", {
                    "status": "interrupted",
                    "question": question,
                    "options": options,
                    "answer": question,
                })
                push_to_session(session_id, SSEEvent.CLOSE, {})
            return result
        else:
            #  没有 next 了，或者有 next 但没有 pending_options，说明图彻底走完，拿到了最终答案！
            logger.info(f"[{session_id}] 查询流程执行完成，返回最终结果")
            result = {
                "status": "done",
                "message": "处理完成！",
                "session_id": session_id,
                "answer": state_values.get("answer", ""),  # 最终答案
                "options": [],
                "done_list": get_done_task_list(task_id=session_id) or []
            }
            # 存储到任务结果中
            set_task_result(session_id, "status", "done")
            set_task_result(session_id, "answer", result["answer"])
            # image_urls 由 node_answer_output 通过 set_task_result 存入
            return result

    except Exception as e:
        logger.error(f"[{session_id}] 查询流程异常：{e}")
        set_task_result(session_id, "status", "failed")
        set_task_result(session_id, "error", str(e))
        return {
            "status": "failed",
            "message": f"查询流程异常：{str(e)}",
            "session_id": session_id,
        }


@app.post("/query")
async def query(background_tasks: BackgroundTasks, request: QueryRequest):
    user_query = request.query
    session_id = request.session_id if request.session_id else str(uuid.uuid4())
    is_stream = request.is_stream

    if is_stream:
        create_sse_queue(session_id)
        logger.info(f"[{session_id}] 已创建 SSE 消息队列")

    update_task_status(session_id, TASK_STATUS_PROCESSING, is_stream)
    logger.info(f"[{session_id}] 任务开始处理，查询内容：{user_query}")

    if is_stream:
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream)
        logger.info(f"[{session_id}] 流式任务已提交至后台执行")
        return {
            "message": "结果正在处理中...",
            "session_id": session_id,
        }
    else:
        #  非流式接口：区分正常完成和中断
        run_query_graph(session_id, user_query, is_stream)

        # 读取刚才存入的任务状态
        task_status = get_task_result(session_id, "status", "")

        if task_status == "interrupted":
            question = get_task_result(session_id, "question", "")
            options = get_task_result(session_id, "options", [])
            answer = get_task_result(session_id, "answer", question)  #  获取反问句作为 answer
            logger.info(f"[{session_id}] 返回中断确认请求")
            return {
                "message": "需要确认商品型号",
                "session_id": session_id,
                "status": "interrupted",
                "question": question,
                "options": options,
                "answer": answer  # 返回给前端渲染
            }
        else:
            # 情况2：正常跑完
            answer = get_task_result(session_id, "answer", "")
            image_urls = get_task_result(session_id, "image_urls", [])
            logger.info(f"[{session_id}] 非流式查询处理完成，图片数量：{len(image_urls) if image_urls else 0}")
            return {
                "message": "处理完成！",
                "session_id": session_id,
                "status": "done",
                "answer": answer,
                "image_urls": image_urls,
                "options": [],
                "done_list": []
            }
#sse接口
@app.get("/stream/{session_id}")
async def stream(session_id:str, request: Request):
    logger.info(f"[{session_id}] 客户端已建立 SSE 流式连接")
    return StreamingResponse(sse_generator(session_id,request),media_type='text/event-stream', headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        })

@app.get("/sessions")
async def get_sessions():
    try:
        sessions = list_sessions()
        return {"sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"sessions error: {e}")

@app.get("/history/{session_id}")
async def history(session_id:str, limit:int=50):
    """
       查询当前会话历史记录
       """

    try:
        records=get_recent_messages(session_id,limit)
        items=[]
        for r in records:
            items.append({
                "_id": str(r.get("_id")) if r.get("_id") is not None else "",
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "image_urls": r.get("image_urls", []),
                "ts": r.get("ts")
            })
        return {"session_id": session_id, "items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}")
@app.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    count =  clear_history(session_id)
    return {"message": "History cleared", "deleted_count": count}




if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)





