import { login, start, isLoggedIn } from 'weixin-agent-sdk';

// 配置
const PYTHON_AGENT_URL = 'http://127.0.0.1:8001/query';
const PYTHON_HEALTH_URL = 'http://127.0.0.1:8001/health';

// 会话管理
const sessionMap = new Map();

// 命令处理
const COMMANDS = {
  '/help': '可用命令：\n\n/help - 显示帮助\n/clear - 清除历史\n/status - 查看状态\n/uptime - 运行时间',
  '/status': 'Agent 服务运行正常',
  '/clear': null, // 动态处理
  '/uptime': null, // 动态生成
};

// 统计信息
const stats = {
  startTime: new Date(),
  messageCount: 0,
  errorCount: 0
};

// 实现 Agent 接口
class EnhancedAgent {
  constructor() {
    this.bot = null; // 启动后由外部注入，用于发送多张图片
  }

  async chat(request) {
    const { conversationId, text, media } = request;
    stats.messageCount++;

    console.log(`[Gateway] 消息 #${stats.messageCount} [${conversationId}]: ${text}`);

    // 1. 处理媒体消息
    if (media) {
      console.log(`[Gateway] 收到媒体: ${media.type} - ${media.filePath}`);
      return {
        text: `已收到${media.type === 'image' ? '图片' : media.type === 'audio' ? '语音' : media.type === 'video' ? '视频' : '文件'}。\n\n目前仅支持文本消息，请发送文字内容。`
      };
    }

    // 2. 处理命令
    const commandResponse = this.handleCommand(text);
    if (commandResponse) {
      return { text: commandResponse };
    }

    // 3. 获取会话 ID
    let sessionId = sessionMap.get(conversationId);
    if (!sessionId) {
      sessionId = `weixin_${conversationId}`;
      sessionMap.set(conversationId, sessionId);
      console.log(`[Gateway] 新会话: ${sessionId}`);
    }

    // 4. 调用 Python Agent
    try {
      const response = await fetch(PYTHON_AGENT_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: text,
          session_id: sessionId,
          is_stream: false
        })
      });

      if (!response.ok) {
        throw new Error(`Agent 错误: ${response.status}`);
      }

      const result = await response.json();
      console.log(`[Gateway] 状态: ${result.status}`);

      // 5. 处理不同状态
      if (result.status === 'interrupted') {
        let reply = result.answer || result.question;
        if (result.options && result.options.length > 0) {
          reply += '\n\n请选择：\n' + result.options.map((opt, i) => `${i + 1}. ${opt}`).join('\n');
        }
        return { text: reply };
      } else if (result.status === 'done') {
        return this._buildResponse(result.answer, result.image_urls);
      } else if (result.status === 'failed') {
        stats.errorCount++;
        return { text: `处理失败: ${result.message}` };
      } else {
        return { text: result.answer || result.message || '处理完成' };
      }

    } catch (error) {
      stats.errorCount++;
      console.error('[Gateway] Agent 调用失败:', error);
      return { text: '抱歉，AI 服务暂时不可用，请稍后再试。' };
    }
  }

  /**
   * 构建响应：文本 + 图片
   * ChatResponse.media 只支持单张图，多张图通过 bot.sendMessage 逐张发送
   */
  _buildResponse(answer, imageUrls) {
    const images = (imageUrls || []).filter(url => url && url.trim());
    if (images.length === 0) {
      return { text: answer };
    }

    // 第一张图随主响应返回
    const response = {
      text: answer,
      media: { type: 'image', url: images[0] }
    };

    // 剩余图片通过 bot.sendMessage 逐张异步发送
    if (images.length > 1 && this.bot) {
      const extraImages = images.slice(1);
      console.log(`[Gateway] 共 ${images.length} 张图片，主响应携带 1 张，异步发送 ${extraImages.length} 张`);
      setTimeout(async () => {
        for (const url of extraImages) {
          try {
            await this.bot.sendMessage({ media: { type: 'image', url } });
            console.log(`[Gateway] 图片发送成功: ${url}`);
          } catch (err) {
            console.error(`[Gateway] 图片发送失败: ${url}`, err.message);
          }
        }
      }, 500);
    }

    return response;
  }

  handleCommand(text) {
    const cmd = text.trim().toLowerCase();

    // 只处理 / 开头的命令，其他全部交给 Agent
    if (!cmd.startsWith('/')) {
      return null;
    }

    if (cmd === '/uptime') {
      const uptime = Math.floor((new Date() - stats.startTime) / 1000 / 60);
      return `运行时间: ${uptime} 分钟\n处理消息: ${stats.messageCount} 条\n错误次数: ${stats.errorCount} 次`;
    }

    if (cmd === '/clear') {
      return null; // 交给 Agent 处理
    }

    if (COMMANDS[cmd]) {
      return COMMANDS[cmd];
    }

    // 未知命令也交给 Agent 处理
    return null;
  }

  clearSession(conversationId) {
    console.log(`[Gateway] 清除会话: ${conversationId}`);
    sessionMap.delete(conversationId);
  }
}

// 检查 Python Agent 状态
async function checkPythonAgent() {
  try {
    const response = await fetch(PYTHON_HEALTH_URL, { timeout: 3000 });
    if (response.ok) {
      console.log('[Gateway] Python Agent 服务正常');
      return true;
    }
  } catch (error) {
    console.error('[Gateway] Python Agent 服务不可用');
    console.error('[Gateway] 请先启动 Python Agent: python start_agent.py');
    return false;
  }
}

// 主函数
async function main() {
  console.log('='.repeat(50));
  console.log('微信 Agent 网关');
  console.log('='.repeat(50));

  // 1. 检查登录状态
  if (!isLoggedIn()) {
    console.log('\n微信未登录');
    console.log('请先运行: npm run login');
    process.exit(1);
  }

  console.log('\n微信已登录');

  // 2. 检查 Python Agent
  console.log('\n检查 Python Agent 服务...');
  const agentReady = await checkPythonAgent();
  if (!agentReady) {
    process.exit(1);
  }

  // 3. 创建 Agent
  const agent = new EnhancedAgent();

  // 4. 启动 Bot
  console.log('\n启动微信消息网关...');
  console.log(`Python Agent: ${PYTHON_AGENT_URL}`);

  const bot = start(agent, {
    log: (msg) => console.log(`[Weixin] ${msg}`)
  });

  // 注入 bot 实例，用于发送多张图片
  agent.bot = bot;

  console.log('\n' + '='.repeat(50));
  console.log('网关已启动，等待消息...');
  console.log('='.repeat(50));
  console.log('\n支持的命令:');
  console.log('  /help   - 显示帮助');
  console.log('  /clear  - 清除历史');
  console.log('  /status - 查看状态');
  console.log('  /uptime - 运行时间');
  console.log('\n按 Ctrl+C 停止\n');

  // 5. 保持运行
  await bot.wait();
}

// 优雅退出
process.on('SIGINT', () => {
  console.log('\n\n[Gateway] 正在停止...');
  console.log(`[Gateway] 统计: 处理 ${stats.messageCount} 条消息，${stats.errorCount} 次错误`);
  process.exit(0);
});

main().catch(error => {
  console.error('[Gateway] 启动失败:', error);
  process.exit(1);
});
