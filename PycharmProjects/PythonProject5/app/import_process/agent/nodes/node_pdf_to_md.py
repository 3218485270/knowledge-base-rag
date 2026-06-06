from app.import_process.agent.state import ImportGraphState, create_default_state
import os
import sys
import time
import requests
import zipfile
import shutil
from pathlib import Path

# 项目内部库
from app.import_process.agent.state import ImportGraphState
from app.utils.format_utils import format_state
from app.utils.task_utils import add_running_task, add_done_task
from app.conf.mineru_config import mineru_config, MineruConfig
from app.core.logger import logger

# MinerU配置（缓存配置信息）
MINERU_BASE_URL = mineru_config.base_url
MINERU_API_TOKEN = mineru_config.api_key


# ✅ FIX: 创建一个带重试机制和浏览器 UA 的统一 session
def _create_http_session():
    """创建带自动重试 + 浏览器UA的 requests session，解决 CDN 防盗链拦截"""
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    })

    # 自动重试：对 500/502/503/504 及连接错误自动重试
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry_strategy = Retry(
        total=3,
        backoff_factor=2,          # 重试间隔：2s, 4s, 8s
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PUT"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


def step_1_validate_paths(state):
    log_prefix = "[step_1_validate_paths] "
    pdf_path = state.get("pdf_path", "").strip()
    local_dir = state.get("local_dir", "").strip()
    if not pdf_path:
        raise ValueError(f"{log_prefix}工作流状态缺失有效参数：pdf_path，当前值：{repr(pdf_path)}")
    if not local_dir:
        raise ValueError(f"{log_prefix}工作流状态缺失有效参数：local_dir，当前值：{repr(local_dir)}")
    pdf_path_obj = Path(pdf_path)
    output_dir_obj = Path(local_dir)
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"{log_prefix}PDF文件不存在，绝对路径：{pdf_path_obj.absolute()}")
    if not output_dir_obj.is_dir():
        raise FileNotFoundError(f"{log_prefix}指定路径非文件（是目录），绝对路径：{output_dir_obj.absolute()}")
    if not output_dir_obj.exists():
        logger.info(f"{log_prefix}输出目录不存在，自动创建：{output_dir_obj.absolute()}")
        output_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, output_dir_obj


def step_2_upload_and_poll(pdf_path_obj):
    token = MINERU_API_TOKEN
    url = MINERU_BASE_URL + "/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": f"{pdf_path_obj.name}"}
        ],
        "model_version": "vlm"
    }

    #  FIX: 用统一 session 替代裸 requests 调用
    session = _create_http_session()

    try:
        response = session.post(url, headers=header, json=data, timeout=30)
        if response.status_code == 200:
            result = response.json()
            logger.info('response success. result:{}'.format(result))
            if result["code"] == 0:
                batch_id = result["data"]["batch_id"]
                signed_url = result["data"]["file_urls"][0]
                logger.info('batch_id:{},urls:{}'.format(batch_id, signed_url))

                upload_session = requests.Session()
                upload_session.trust_env = False

                put_resp = upload_session.put(url=signed_url, data=open(pdf_path_obj, 'rb'), timeout=60)
                if put_resp.status_code != 200:
                    pdf_headers = {"Content-Type": "application/pdf"}
                    put_resp = upload_session.put(url=signed_url, data=open(pdf_path_obj, 'rb'),
                                                  headers=pdf_headers, timeout=60)
                    if put_resp.status_code != 200:
                        raise RuntimeError(
                            f"[文件上传] 重试后仍失败，状态码：{put_resp.status_code}，响应内容：{put_resp.text}")

            else:
                logger.info('apply upload url failed,reason:{}'.format(result["msg"]))
                raise RuntimeError(f"[文件上传] 获取上传链接失败，原因：{result['msg']}")

        else:
            logger.info('response not success. status:{} ,result:{}'.format(response.status_code, response))
            raise RuntimeError(
                f"[文件上传] 获取上传链接失败，HTTP状态码：{response.status_code}，响应：{response.text}"
            )

    except Exception as err:
        raise RuntimeError(f"[文件上传] 网络异常导致上传失败，错误信息：{str(err)}")
    finally:
        if 'upload_session' in locals():
            upload_session.close()

    # --- 轮询阶段 ---
    start_time = time.time()
    timeout_seconds = 600
    poll_interval = 3
    logger.info(f"[任务轮询] 开始监控任务状态，batch_id：{batch_id}，最大超时：{timeout_seconds}s")

    while True:
        elapsed_time = time.time() - start_time
        if elapsed_time > timeout_seconds:
            raise TimeoutError(f"[任务轮询] 超时！任务处理超{int(timeout_seconds)}秒，batch_id：{batch_id}")

        poll_url = f"{MINERU_BASE_URL}/extract-results/batch/{batch_id}"

        try:
            poll_resp = session.get(poll_url, headers=header, timeout=10)
        except Exception as e:
            logger.warning(f"[任务轮询] 网络请求异常，{poll_interval}秒后重试：{str(e)}")
            time.sleep(poll_interval)
            continue

        if poll_resp.status_code != 200:
            if 500 <= poll_resp.status_code < 600:
                logger.warning(f"[任务轮询] 服务端繁忙（状态码：{poll_resp.status_code}），{poll_interval}秒后重试")
                time.sleep(poll_interval)
                continue
            else:
                raise RuntimeError(
                    f"[任务轮询] HTTP请求失败，状态码：{poll_resp.status_code}，响应内容：{poll_resp.text}")

        poll_data = poll_resp.json()
        if poll_data["code"] != 0:
            raise RuntimeError(f"[任务轮询] API业务错误，返回数据：{poll_data}")

        extract_results = poll_data["data"]["extract_result"]
        if not extract_results:
            logger.debug(f"[任务轮询] 结果暂为空，已耗时{int(elapsed_time)}s，继续等待")
            time.sleep(poll_interval)
            continue

        result_item = extract_results[0]
        state_status = result_item["state"]

        if state_status == "done":
            logger.info(f"[任务轮询] 解析任务完成！总耗时：{int(elapsed_time)}s，batch_id：{batch_id}")
            full_zip_url = result_item.get("full_zip_url")
            if not full_zip_url:
                raise RuntimeError(f"[任务轮询] 任务完成但未返回ZIP包下载链接，batch_id：{batch_id}")
            logger.info(f"[任务轮询] 结果ZIP包下载链接：{full_zip_url}")
            return full_zip_url

        elif state_status == "failed":
            err_msg = result_item.get("err_msg", "未知错误，无具体信息")
            raise RuntimeError(f"[任务轮询] 解析任务失败，batch_id：{batch_id}，错误信息：{err_msg}")

        else:
            logger.debug(
                f"[任务轮询] 处理中（已耗时{int(elapsed_time)}s），状态：{state_status} | 刷新间隔{poll_interval}s"
            )
            time.sleep(poll_interval)


def step_3_download_and_extract(zip_url: str, output_dir_obj: Path, pdf_stem: str) -> str:
    session = _create_http_session()

    # ✅ FIX: 超时 120→600s，用统一 session（自带浏览器UA绕过防盗链）
    logger.info(f"[步骤1/4] 开始下载ZIP包，URL：{zip_url}")
    resp = session.get(zip_url, timeout=600, stream=True)

    if resp.status_code != 200:
        raise RuntimeError(f"[步骤1/4] ZIP包下载失败，HTTP状态码：{resp.status_code}，响应：{resp.text[:200]}")

    # ✅ FIX: 用流式写入，避免大文件一次性撑爆内存
    zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
    with open(zip_save_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    logger.info(f"[步骤1/4] ZIP包下载成功，保存路径：{zip_save_path}，文件大小：{zip_save_path.stat().st_size / 1024:.1f}KB")

    extract_target_dir = output_dir_obj / pdf_stem
    if extract_target_dir.exists():
        try:
            shutil.rmtree(extract_target_dir)
            logger.info(f"[步骤2/4] 已清理旧的解压目录：{extract_target_dir}")
        except Exception as e:
            logger.warning(f"[步骤2/4] 清理旧目录失败，可能不影响新文件解压：{str(e)}")

    extract_target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_save_path, 'r') as zip_obj:
        zip_obj.extractall(extract_target_dir)

    md_file_list = list(extract_target_dir.glob("*.md"))
    if not md_file_list:
        raise FileNotFoundError(f"[步骤3/4] 解压目录中未找到任何.md格式文件：{extract_target_dir}")

    target_md_file = None
    # 优先级1: 文件名与PDF同名
    for md_file in md_file_list:
        if md_file.stem == pdf_stem:
            target_md_file = md_file
            break
    # 优先级2: full.md
    if not target_md_file:
        for md_file in md_file_list:
            if md_file.name.lower() == "full.md":
                target_md_file = md_file
    # 优先级3: 第一个md文件
    if not target_md_file:
        target_md_file = md_file_list[0]

    # 重命名为PDF同名
    if target_md_file.stem != pdf_stem:
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")
        try:
            target_md_file.rename(new_md_path)
            target_md_file = new_md_path
        except OSError as e:
            logger.warning(f"[步骤4/4] 重命名失败，将使用原始文件名继续：{str(e)}")

    final_md_path = str(target_md_file.absolute())

    try:
        zip_save_path.unlink()
        logger.info(f"已删除ZIP包：{zip_save_path}")
    except Exception as e:
        logger.warning(f"删除ZIP包失败（不影响结果）：{str(e)}")

    logger.info(f"===== [{pdf_stem}]解析结果处理完成，最终MD文件路径：{final_md_path} =====")
    return final_md_path


def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    """
    logger.info(f">>> [Stub] 执行节点: {sys._getframe().f_code.co_name}")
    func_name = sys._getframe().f_code.co_name

    logger.debug(f"【{func_name}】节点启动，\n当前工作流状态：{format_state(state)}")
    add_running_task(state["task_id"], func_name)

    try:
        pdf_path_obj, output_dir_obj = step_1_validate_paths(state)
        zip_url = step_2_upload_and_poll(pdf_path_obj)
        md_path = step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)
        state["md_path"] = md_path
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                state["md_content"] = f.read()
                logger.debug(f"【{func_name}】MD文件内容读取成功，内容长度：{len(state['md_content'])}字符")
        except Exception as e:
            logger.error(f"【{func_name}】读取MD文件内容失败：{str(e)}")

    except Exception as e:
        logger.error(f"【{func_name}】PDF转MD流程执行失败：{str(e)}", exc_info=True)
        raise
    finally:
        # ✅ FIX: add_done_task 统一放 finally，无论成功失败都标记节点结束
        add_done_task(state["task_id"], func_name)

    return state


if __name__ == "__main__":
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hl3070使用说明书.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output")
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")
