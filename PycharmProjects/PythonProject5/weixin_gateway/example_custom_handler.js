/**
 * 自定义消息处理示例
 * 展示如何在网关中添加自定义逻辑
 */

import { login, start, isLoggedIn } from 'weixin-agent-sdk';

// 配置
const PYTHON_AGENT_URL = 'http://127.0.0.1:8001/query';

// 自定义命令处理
const COMMANDS = {
  '/help': '可用命令：\n/help - 显示帮助\n/clear - 清除历史\n/status - 查看状态',
  '/status': '✅ Agent 服务运行正常',
};

class CustomAgent {
  constructor() {
    this.messageCount = 0;
    this.startTime = new Date();
  }

  async chat(request) {
    const { conversationId, text } = request;
    this.messageCount++;

    console.log(`[Custom] 消息 #${this.messageCount} [${conversationId}]: ${text}`);

    // 1. 处理自定义命令
    if (text.startsWith('/')) {
      const command = text.toLowerCase().split(' ')[0];
      if (COMMANDS[command]) {
        return { text: COMMANDS[command] };
      }
    }

    // 2. 处理特定关键词
    if (text.includes('清除') || text.includes('重置')) {
      return { text: '已清除会话历史，让我们重新开始吧！' };
    }

    // 3. 添加自定义前缀/后缀
    if (text.includes('你好') || text.includes('hi') || text.includes('hello')) {
      return {
        text: '你好！我是 AI 助手，有什么可以帮您的吗？\n\n💡 提示：输入 /help 查看可用命令'
      };
    }

    // 4. 转发到 Python Agent
    try {
      const response = await fetch(PYTHON_AGENT_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: text,
          session_id: `weixin_${conversationId}`,
          is_stream: false
        })
      });

      if (!response.ok) {
        throw new Error(`Agent 错误: ${response.status}`);
      }

      const result = await response.json();

      // 5. 自定义响应格式
      let reply = result.answer || result.message;

      // 添加统计信息（可选）
      if (text.includes('统计')) {
        const uptime = Math.floor((new Date() - this.startTime) / 1000 / 60);
        reply += `\n\n📊 统计：已处理 ${this.messageCount} 条消息，运行 ${uptime} 分钟`;
      }

      return { text: reply };

    } catch (error) {
      console.error('[Custom] Agent 调用失败:', error);
      return { text: '抱歉，处理消息时出现问题，请稍后再试。' };
    }
  }

  clearSession(conversationId) {
    console.log(`[Custom] 清除会话: ${conversationId}`);
  }
}

// 主函数
async function main() {
  if (!isLoggedIn()) {
    console.log('请先运行 npm run login 扫码登录微信');
    process.exit(1);
  }

  const agent = new CustomAgent();

  console.log('[Custom] 启动自定义网关...');
  const bot = start(agent, {
    log: (msg) => console.log(`[Weixin] ${msg}`)
  });

  console.log('[Custom] 网关已启动');
  console.log('[Custom] 支持的命令: /help, /clear, /status');

  await bot.wait();
}

main().catch(console.error);
