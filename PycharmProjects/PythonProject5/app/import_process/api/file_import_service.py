
import shutil
from pathlib import Path
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import HTMLResponse
from datetime import datetime

from app.core.logger import logger
from app.import_process.agent.main_graph import kb_import_app
from app.import_process.agent.state import get_default_state
from app.utils.path_util import PROJECT_ROOT
from typing import Dict
from app.utils.task_utils import *


def run_graph_task(task_id:str,local_dir:str,local_file_path:str):
    """
       LangGraph全流程执行后台任务
       核心流程：初始化状态 → 流式执行图节点 → 实时更新任务状态 → 异常捕获
       任务状态更新：pending → processing → completed/failed
       节点进度更新：每完成一个节点，将节点名加入done_list，供前端轮询查看

       :param task_id: 全局唯一任务ID，关联单个文件的全流程处理
       :param local_dir: 该任务的本地文件存储目录（含临时文件/解析结果）
       :param local_file_path: 上传文件的本地绝对路径
       """
    try:
        update_task_status(task_id,"processing")

        logger.info(f"[{task_id}] 开始执行LangGraph全流程，本地文件路径：{local_file_path}")
        init_state=get_default_state()
        init_state["task_id"]=task_id
        init_state["local_dir"]=local_dir
        init_state["local_file_path"]=local_file_path
        for event in kb_import_app.stream(init_state):
            for node_name,node_result in event.items():
                logger.info(f"[{task_id}] LangGraph节点执行完成：{node_name}")
                add_done_task(task_id, node_name)
        update_task_status(task_id,"completed")

    except Exception as e:
        update_task_status(task_id,"failed")
        logger.error(f"[{task_id}] LangGraph全流程执行失败，异常信息：{str(e)}", exc_info=True)




app = FastAPI(title="query service", description="掌柜智库查询服务！")

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/import",response_class=HTMLResponse)
async def get_import_page():
    html_abs_path=PROJECT_ROOT/"app"/"import_process"/"page"/"import.html"
    if not html_abs_path.exists():
        raise HTTPException(status_code=404,detail="import.html page not found")
    return FileResponse(
        path=html_abs_path,
        media_type="text/html",
    )
@app.post("/upload",summary="文件上传接口",description="支持多文件批量上传，自动触发知识库导入全流程")
async def upload_file(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)):
    """
    文件上传核心接口（不上传 MinIO）
    1. 接收前端上传的多文件（PDF/MD为主）
    2. 按「日期/任务ID」分层保存到本地输出目录，避免文件冲突
    3. 为每个文件生成唯一TaskID，启动独立的LangGraph后台处理任务
    4. 实时更新任务状态，供前端轮询监控进度

    :param background_tasks: FastAPI后台任务对象，用于异步执行LangGraph流程
    :param files: 前端上传的文件列表（form-data格式）
    :return: 包含上传结果和所有任务ID的JSON响应
    """

    today_str=datetime.now().strftime("%Y%m%d")
    date_based_root_dir:Path=PROJECT_ROOT/"output"/today_str
    task_ids=[]
    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)
        logger.info(f"[{task_id}] 开始处理上传文件，文件名：{file.filename}，文件类型：{file.content_type}")
        add_running_task(task_id, "upload_file")
        task_file_abs_path=date_based_root_dir/task_id
        task_file_abs_path.mkdir(parents=True, exist_ok=True)
        local_file_path=task_file_abs_path/file.filename
        with open(local_file_path,"wb") as file_buffer:
            shutil.copyfileobj(file.file, file_buffer)
        add_done_task(task_id, "upload_file")
        background_tasks.add_task(
            run_graph_task,
            task_id,
            str(task_file_abs_path),
            str(local_file_path),
        )
        logger.info(f"多文件上传处理完毕，共处理{len(files)}个文件，生成TaskID列表：{task_ids}")
    return {
            "code": 200,
            "message": f"Files uploaded successfully, total: {len(files)}",
            "task_ids": task_ids
        }

@app.get("/status/{task_id}",summary="任务状态查询",description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(task_id:str):
    """
        任务状态查询接口
        前端轮询此接口（如每秒1次），获取任务的实时处理进度
        返回数据均来自内存中的任务管理字典（task_utils.py），高性能无IO

        :param task_id: 全局唯一任务ID（由/upload接口返回）
        :return: 包含任务全局状态、已完成节点、运行中节点的JSON响应
    """
    task_status_info:Dict[str,Any]={
        "code":200,
        "task_id":task_id,
        "status":get_task_status(task_id),
        "done_list":get_done_task_list(task_id),
        "running_list":get_running_task_list(task_id),
    }

    return task_status_info


# --------------------------
# 服务启动入口
# 直接运行此脚本即可启动FastAPI服务，无需额外执行uvicorn命令
# --------------------------
if __name__ == "__main__":
    """服务启动入口：本地开发环境直接运行"""
    logger.info("File Import Service 服务启动中...")
    # 启动uvicorn服务，绑定本地IP和8000端口，关闭自动重载（生产环境建议用workers多进程）
    uvicorn.run(
        app=app,
        host="127.0.0.1",  # 仅本地访问，生产环境改为0.0.0.0（允许所有IP访问）
        port=8000  # 服务端口
    )


