"""
微信 Agent 适配器
优化 Python Agent 以更好地支持微信消息
"""
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel

class WeixinMessage(BaseModel):
    """微信消息模型"""
    text: str
    session_id: str
    media_type: Optional[str] = None
    media_path: Optional[str] = None

class WeixinResponse(BaseModel):
    """微信响应模型"""
    text: str
    status: str = "done"
    image_urls: List[str] = []

#/time
def _get_current_time():
    return str(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))


class WeixinAgentAdapter:
    """微信 Agent 适配器"""

    def __init__(self):
        # 微信特定的配置
        self.max_message_length = 2048  # 微信消息长度限制
        self.welcome_message = "你好！我是 AI 助手，有什么可以帮您的吗？"

    def format_response(self, answer: str, status: str = "done", image_urls: List[str] = None) -> WeixinResponse:
        """格式化响应以适应微信，支持图片"""

        # 截断过长的消息
        if len(answer) > self.max_message_length:
            answer = answer[:self.max_message_length - 50] + "\n\n... (消息过长，已截断)"

        # 处理特殊状态
        if status == "interrupted":
            # 中断状态，需要用户确认
            return WeixinResponse(text=answer, status="interrupted", image_urls=[])

        # 移除可能的 markdown 格式（微信不支持）
        answer = self._clean_markdown(answer)

        return WeixinResponse(text=answer, status=status, image_urls=image_urls or [])

    def _clean_markdown(self, text: str) -> str:
        """清理 Markdown 格式"""
        import re

        # 移除标题标记
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

        # 移除加粗和斜体
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*', r'\1', text)
        text = re.sub(r'__(.+?)__', r'\1', text)
        text = re.sub(r'_(.+?)_', r'\1', text)

        # 移除代码块
        text = re.sub(r'```[\s\S]*?```', '', text)
        text = re.sub(r'`(.+?)`', r'\1', text)

        # 移除链接格式，保留文本
        text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)

        # 移除图片
        text = re.sub(r'!\[.*?\]\(.+?\)', '', text)

        # 清理多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def handle_command(self,text: str) -> Optional[str]:
        """
        处理微信特定命令

        在这里添加或修改命令：
        - key: 命令文本（支持 /xxx 格式或中文）
        - value: 回复内容

        返回 None 表示不是命令，会继续调用 AI 接口
        """

        # ============================================
        # 在这里添加你的命令
        # ============================================
        commands = {
            # 基础命令
            '/help': '可用命令：\n\n/help - 显示帮助\n/clear - 清除历史\n/status - 查看状态\n/uptime - 运行时间',
            '/clear': '会话已清除，让我们重新开始吧！',
            '/status': '✅ 服务运行正常',

            # 中文命令

            '帮助': '您可以直接发送问题，我会尽力解答。\n\n输入 /help 查看更多命令',
            '你好': '你好！我是 AI 助手，有什么可以帮您的吗？\n\n输入 /help 查看帮助',
            'hi': '你好！我是 AI 助手，有什么可以帮您的吗？',
            'hello': '你好！我是 AI 助手，有什么可以帮您的吗？',
            '/time': _get_current_time,
            # 你可以继续添加更多命令...
            # '/xxx': '回复内容',
            # '关键词': '回复内容',
        }

        # 检查是否是命令
        text_lower = text.strip().lower()
        for cmd, response in commands.items():
            if text_lower == cmd.lower():
                if callable(response):
                    return response()
                else:
                    return response

        # 不是命令，返回 None
        return None

    def get_session_id(self, weixin_conversation_id: str) -> str:
        """生成会话 ID"""
        return f"weixin_{weixin_conversation_id}"



# 创建全局实例
weixin_adapter = WeixinAgentAdapter()
