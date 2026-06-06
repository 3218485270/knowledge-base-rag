import os
import re
import sys
import base64
from pathlib import Path
from typing import Dict, List, Tuple, Deque

from mistune import create_markdown
from PIL import Image
# MinIO相关依赖
from minio import Minio
from minio.deleteobjects import DeleteObject

# 【核心改造1：移除原生OpenAI，导入LangChain工具类和多模态消息模块】
from app.clients.minio_utils import get_minio_client
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task, add_done_task
# LLM客户端工具类（核心复用，替换原生OpenAI调用）
from app.lm.lm_utils import get_llm_client
# LangChain多模态依赖（消息构造+异常捕获）
from langchain.messages import HumanMessage
from langchain_core.exceptions import LangChainException
# 项目配置
from app.conf.minio_config import minio_config
from app.conf.lm_config import lm_config
# 项目日志工具（统一使用）
from app.core.logger import logger
# api访问限速工具
from app.utils.rate_limit_utils import apply_api_rate_limit
# 提示词加载工具
from app.core.load_prompt import load_prompt

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def is_supported_image(filename: str) -> bool:
    """
       判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
       :param filename: 文件名（含后缀）
       :return: 支持返回True，否则False
       """
    if not filename:
        return False

    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


def step_1_get_content(state) -> tuple[str, Path, Path]:
    md_path = state.get("md_path")
    if not md_path:
        raise ValueError("md文件为空")
    md_path_obj = Path(md_path)
    if not md_path_obj.exists():
        raise FileNotFoundError(f"{md_path}文件为空")
    if not state.get("md_content"):
        with open(md_path_obj, "r", encoding='utf-8') as f:
            state["md_content"] = f.read()
            md_content = state["md_content"]
    else:
        md_content = state["md_content"]
    images_dir = md_path_obj.parent / "images"
    return md_content, md_path_obj, images_dir


def _flatten_tokens(tokens):
    """
    递归展平 mistune 嵌套的 token 树
    返回: [(flat_index, token, depth, parent_index), ...]
    """
    flat = []

    def _walk(items, depth, parent_idx):
        for token in items:
            idx = len(flat)
            flat.append((idx, token, depth, parent_idx))
            if 'children' in token:
                _walk(token['children'], depth + 1, idx)

    _walk(tokens, 0, -1)
    return flat


def find_image_in_md(md_content: str, image_filename: str, max_content_len: int = 300) -> List[Tuple[str, str]]:
    """
    查找MD内容中指定图片的所有引用位置，并返回每个位置的语义完整上下文
    (基于 mistune 词法解析，递归展平嵌套 token，按段落/标题边界提取最大上下文)

    :param md_content: MD文件完整内容
    :param image_filename: 图片文件名（含后缀）
    :return: 上下文列表，每个元素为(上文, 下文)元组，无匹配则返回空列表
    """
    results = []

    # 初始化 mistune，renderer=None 表示只解析底层 Token，不生成 HTML
    md = create_markdown(renderer=None)
    tokens = md(md_content)
    flat = _flatten_tokens(tokens)

    for i, token, depth, parent_idx in flat:
        if token.get('type') != 'image':
            continue

        url = token.get('attrs', {}).get('url', '') or token.get('url', '')

        # 匹配文件名（支持带路径的 src 中提取文件名）
        if not url or not re.search(re.escape(image_filename) + r'$', url, re.IGNORECASE):
            continue

        pre_context_parts = []
        post_context_parts = []

        # ================= 1. 向前提取上文 =================
        for j in range(i - 1, -1, -1):
            _, t, d, _ = flat[j]
            t_type = t.get('type')

            # 遇到标题、分隔线、表格，说明进入了上一个独立区块，停止收集
            if t_type in ('heading', 'hr', 'table'):
                break

            # 收集有意义的文本内容
            if t_type in ('paragraph', 'text', 'inline', 'codespan', 'emphasis', 'strong'):
                raw_text = t.get('raw', '').strip()
                if raw_text:
                    # 倒序插入，保证最终拼接顺序是正序的
                    pre_context_parts.insert(0, raw_text)

            # 遇到空行（blank_line），通常意味着段落结束
            if t_type == 'blank_line' and pre_context_parts:
                break

        # ================= 2. 向后提取下文 =================
        for k in range(i + 1, len(flat)):
            _, t, d, _ = flat[k]
            t_type = t.get('type')

            if t_type in ('heading', 'hr', 'table'):
                break

            if t_type in ('paragraph', 'text', 'inline', 'codespan', 'emphasis', 'strong'):
                raw_text = t.get('raw', '').strip()
                if raw_text:
                    post_context_parts.append(raw_text)

            if t_type == 'blank_line' and post_context_parts:
                break

        pre_text = "\n".join(pre_context_parts)
        if len(pre_text) > max_content_len:
            pre_text = pre_text[:max_content_len] + "..."  # 简单粗暴截断，或实现按句号截断

        post_text = "\n".join(post_context_parts)
        if len(post_text) > max_content_len:
            post_text = post_text[:max_content_len] + "..."

        logger.debug(f"图片[{image_filename}]匹配到引用，上文：\n{pre_text}")
        logger.debug(f"图片[{image_filename}]匹配到引用，下文：\n{post_text}")
        results.append((pre_text, post_text))

    if not results:
        logger.debug(f"MD内容中未找到图片[{image_filename}]的引用")

    return results





def step_2_scan_images(md_content: str, images_dir: Path, min_pixels: int = 50) -> List[
    Tuple[str, str, Tuple[str, str]]]:
    """
    扫描图片文件夹，过滤出「支持格式 + 尺寸达标 + MD中实际引用」的图片，组装处理元数据

    :param md_content: MD文件完整内容
    :param images_dir: 图片文件夹路径对象
    :param min_pixels: 允许的最小宽/高像素值（默认50），低于此值视为无用小图标/水印
    :return: 待处理图片列表，每个元素为(图片文件名, 图片完整路径, 图片上下文)元组
    """
    targets = []
    # 遍历图片文件夹所有文件
    for image_file in os.listdir(images_dir):
        # 过滤非支持格式的图片
        if not is_supported_image(image_file):
            logger.debug(f"图片格式不支持，跳过：{image_file}")
            continue

        # 组装图片完整路径
        img_path = images_dir / image_file


        try:
            with Image.open(img_path) as img:
                width, height = img.size
                if width < min_pixels or height < min_pixels:
                    logger.info(f"[策略] 拦截无用小图片（{width}x{height}），跳过处理：{image_file}")
                    # 直接删除本地物理文件，防止后续被别的流程误读
                    img_path.unlink()
                    continue
        except Exception as e:
            logger.warning(f"读取图片尺寸失败，为防漏判保留该图片：{image_file}，错误: {str(e)}")

        context_list = find_image_in_md(md_content, image_file)
        # 过滤MD中未引用的图片
        if not context_list:
            img_path.unlink()
            logger.warning(f"图片未在MD中引用，跳过处理：{image_file}")
            continue

        # 组装待处理图片元数据，取第一个匹配的上下文
        targets.append((image_file, str(img_path), context_list[0]))

    logger.info(f"图片扫描完成，共筛选出待处理图片：{len(targets)} 张")
    return targets


def summarize_image(image_path: str, root_folder: str, image_content: Tuple[str, str]) -> str:
    """
    调用多模态大模型生成图片内容摘要（适配LangChain工具类，复用项目统一LLM客户端）
    生成的摘要用于Markdown图片标题，严格控制50字以内中文描述
    :param image_path: 图片本地完整路径
    :param root_folder: 文档所属文件夹/主名，为大模型提供上下文
    :param image_content: 图片在MD中的上下文元组，格式(上文文本, 下文文本)
    :return: 图片内容摘要（异常时返回默认值"图片描述"）
    """
    # 将图片编码为Base64，适配多模态大模型输入要求
    base64_image = encode_image_to_base64(image_path)
    try:
        lvm_client = get_llm_client(model=lm_config.lv_model)
        prompt_text = load_prompt(
            name="image_summary",
            root_folder=root_folder,
            image_content=image_content,
        )
        messages = [
            HumanMessage(content=[
                {"type": "text",
                 "text": prompt_text,
                 },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
            )
        ]
        response = lvm_client.invoke(input=messages)
        summary = response.content.strip().replace("\n", "")
        logger.info(f"图片摘要生成成功：{image_path}，摘要：{summary}")
        return summary
    except LangChainException as e:
        logger.error(f"图片摘要生成失败（LangChain框架异常）：{image_path}，错误信息：{str(e)}")
        return "图片描述"
    except Exception as e:
        logger.error(f"图片摘要生成失败：{image_path}，错误信息：{str(e)}")
        return "图片描述"


def encode_image_to_base64(image_path: str) -> str:
    if image_path:
        with open(image_path, 'rb') as f:
            base64_str = base64.b64encode(f.read()).decode("utf-8")
            return base64_str
    else:
        return None


def step_3_generate_summaries(doc_stem: str, targets: List[Tuple[str, str, Tuple[str, str]]],
                              requests_per_minute: int = 9) -> Dict[str, str]:
    summaries = {}
    results_deque = Deque()
    for image_file, image_path, context in targets:
        apply_api_rate_limit(results_deque, requests_per_minute, 60)
        summaries[image_file] = summarize_image(image_path=image_path, root_folder=doc_stem, image_content=context)
    logger.info(f"图片摘要批量生成完成，共处理{len(summaries)}张图片")
    return summaries


def step_4_upload_and_replace(minio_client: Minio, doc_stem: str, targets: List[Tuple[str, str, Tuple[str, str]]],
                              summaries: Dict[str, str], md_content: str) -> str:
    """
    步骤4：核心流程-图片上传MinIO + 合并摘要&URL + 替换MD图片引用
    完整流程：清理MinIO旧目录 → 批量上传新图片 → 合并摘要和URL → 替换MD内容
    :param minio_client: 初始化完成的MinIO客户端对象
    :param doc_stem: 文档文件名（不含后缀），作为MinIO上传子目录名（按文档隔离）
    :param targets: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
    :param summaries: 图片摘要字典，键：图片文件名，值：内容摘要
    :param md_content: 原始MD文件内容
    :return: 图片引用替换后的新MD内容
    """
    # 构造MinIO上传目录：配置根目录 + 文档主名（去除空格，避免路径问题）
    minio_dir = minio_config.minio_img_dir
    upload_dir = f"{minio_dir}/{doc_stem}".replace(" ", "")
    clean_minio_directory(minio_client, upload_dir)
    urls = upload_images_batch(minio_client, upload_dir, targets)
    image_info = merge_summary_and_url(summaries, urls)
    new_md_content = process_md_file(md_content, image_info)
    return new_md_content


def step_5_backup_new_md_file(origin_md_path: str, md_content: str) -> str:
    """
    步骤5：将处理后的MD内容保存为新文件（原文件不变，避免数据丢失）
    新文件命名规则：原文件名 + _new.md（如test.md → test_new.md）
    :param origin_md_path: 原始MD文件完整路径
    :param md_content: 处理后的新MD内容
    :return: 新MD文件的完整路径
    """
    # 构造新文件路径：替换原后缀为 _new.md
    new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"
    try:
        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)
            logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")
            return new_md_file_name
    except Exception as e:
        logger.error(f"保存新md文件失败，失败原因: {str(e)}")
    raise


def clean_minio_directory(minio_client: Minio, prefix: str) -> None:
    try:
        objects = minio_client.list_objects(
            bucket_name=minio_config.bucket_name,
            prefix=prefix,
            recursive=True,
        )
        deleete_object_list = [DeleteObject(obj.object_name) for obj in objects]
        if deleete_object_list:
            errors = minio_client.remove_objects(minio_config.bucket_name, deleete_object_list)
            for error in errors:
                logger.error(f"MinIO文件删除失败：{error}")
        else:
            logger.debug(f"MinIO目录无旧文件，无需清理：{prefix}")
    except Exception as e:
        logger.error(f"MinIO目录清理失败：{prefix}，错误信息：{str(e)}")


def upload_images_batch(minio_client: Minio, upload_dir: str, targets: List[Tuple[str, str, Tuple[str, str]]]) -> Dict[
    str, str]:
    urls = {}
    for image_file, image_path, _ in targets:
        object_name = f"{upload_dir}/{image_file}"
        if image_file:
            try:
                minio_client.fput_object(
                    bucket_name=minio_config.bucket_name,
                    object_name=object_name,
                    file_path=image_path,
                    content_type=f"image/{os.path.splitext(image_path)[1][1:]}"
                )
                object_name = object_name.replace("\\", "%5C")
                # 根据配置选择HTTP/HTTPS协议
                protocol = "https" if minio_config.minio_secure else "http"
                img_url = f"{protocol}://{minio_config.endpoint}/{minio_config.bucket_name}{object_name}"
                urls[image_file] = img_url
                logger.info(f"图片上传成功，访问URL：{img_url}")

            except Exception as e:
                logger.error(f"图片上传MinIO失败：{image_path}，错误信息：{str(e)}")
    logger.info(f"图片批量上传完成，成功上传{len(urls)}/{len(targets)}张图片")
    return urls


def merge_summary_and_url(summaries: Dict[str, str], urls: Dict[str, str]) -> Dict[str, Tuple[str, str]]:
    image_info = {}
    for img_file, summary in summaries.items():
        if url := urls.get(img_file):
            image_info[img_file] = (summary, url)
    logger.info(f"图片摘要与URL合并完成，有效图片信息{len(image_info)}条")
    return image_info


def process_md_file(md_content: str, image_info: Dict[str, Tuple[str, str]]) -> str:
    for img_filename, (summary, new_url) in image_info.items():
        # 正则匹配MD图片标签，忽略大小写，兼容不同路径写法
        # 正则规则：![任意]描述(任意路径+图片文件名+任意后缀)
        pattern = re.compile(
            r"!\[.*?\]\(.*?" + re.escape(img_filename) + r".*?\)",
            re.IGNORECASE
        )
        # 替换匹配内容：使用新摘要作为图片描述，新URL作为图片路径
        # - 如果你的 summary 和 new_url 是完全可控的纯文本（不含反斜杠） ：这两种写法确实 一模一样 。
        # - 如果你想写出“防御性代码”（Defensive Code），防止未来某天被特殊字符坑 ：请坚持使用 Lambda 写法 。它是最稳健、最安全的做法。
        md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)

        logger.debug(f"完成MD图片引用替换：{img_filename} → {new_url}")

    logger.info(f"MD文件图片引用替换完成，共替换{len(image_info)}处图片引用")
    logger.debug(f"替换后MD内容：{md_content[:500]}..." if len(md_content) > 500 else f"替换后MD内容：{md_content}")
    return md_content


def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """
    logger.info(f">>> [Stub] 执行节点: {sys._getframe().f_code.co_name}")
    add_running_task(state["task_id"], sys._getframe().f_code.co_name)

    # 步骤1：初始化数据，获取MD核心信息
    md_content, path_obj, images_dir = step_1_get_content(state)
    if not images_dir.exists():
        logger.info(f"图片文件夹不存在，跳过图片处理：{images_dir.absolute()}")
        return state

    # 初始化MinIO客户端，失败则终止流程
    minio_client = get_minio_client()
    if not minio_client:
        logger.warning("MinIO客户端初始化失败，已跳过图片处理全流程")
        return state

    # 步骤2：扫描并筛选MD中引用的支持格式图片
    # (image_file, img_path, context_list[0])
    targets = step_2_scan_images(md_content, images_dir)
    if not targets:
        logger.info("未检测到MD中引用的支持格式图片，跳过后续处理")
        return state
    summaries = step_3_generate_summaries(path_obj.stem, targets)

    # 步骤4：上传图片至MinIO，替换MD图片路径并填充摘要
    new_md_content = step_4_upload_and_replace(minio_client, path_obj.stem, targets, summaries, md_content)
    state["md_content"] = new_md_content

    # 步骤5：备份并保存新MD文件，更新状态中的文件路径
    new_md_file_name = step_5_backup_new_md_file(state['md_path'], new_md_content)
    state["md_path"] = new_md_file_name
    logger.info(f"MD图片处理完成，新文件已保存：{new_md_file_name}")
    add_done_task(state["task_id"], sys._getframe().f_code.co_name)

    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hl3070使用说明书", "hl3070使用说明书.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
