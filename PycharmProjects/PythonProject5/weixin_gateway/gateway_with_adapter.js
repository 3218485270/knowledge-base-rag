import { login, start, isLoggedIn } from 'weixin-agent-sdk';

// 配置
const PYTHON_AGENT_URL = 'http://127.0.0.1:8001/query';
const PYTHON_COMMAND_URL = 'http://127.0.0.1:8001/command';
const PYTHON_HISTORY_URL = 'http://127.0.0.1:8001/history';

// 会话ID映射 (微信conversationId -> Python session_id)
const sessionMap = new Map();

// 统计信息
const stats = {
  startTime: new Date(),
  messageCount: 0,
  errorCount: 0
};

// 实现 Agent 接口 - 转发到 Python 后端
class PythonBridgeAgent {
  constructor() {
    this.bot = null; // 启动后由外部注入，用于发送多张图片
  }

  async chat(request) {
    const { conversationId, text, media } = request;
    stats.messageCount++;
    console.log(`[Gateway] 消息 #${stats.messageCount} [${conversationId}]: ${text}`);

    try {
      // 1. 处理媒体消息
      if (media) {
        console.log(`[Gateway] 收到媒体文件: ${media.filePath}`);
        return {
          text: `已收到${media.type === 'image' ? '图片' : media.type === 'audio' ? '语音' : media.type === 'video' ? '视频' : '文件'}，目前仅支持文本消息。`
        };
      }

      // 2. 先检查是否是命令
      const commandResult = await this.checkCommand(text);
      if (commandResult.is_command) {
        console.log(`[Gateway] 命令响应: ${text}`);
        return { text: commandResult.response };
      }

      // 3. 获取或创建session_id
      let sessionId = sessionMap.get(conversationId);
      if (!sessionId) {
        sessionId = `weixin_${conversationId}`;
        sessionMap.set(conversationId, sessionId);
      }

      // 4. 不是命令，转发到 Python Agent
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
        throw new Error(`Python Agent 错误: ${response.status}`);
      }

      const result = await response.json();
      console.log(`[Gateway] 收到回复，状态: ${result.status}`);

      // 处理不同的返回状态
      if (result.status === 'interrupted') {
        // 需要用户确认商品型号
        let reply = result.answer || result.question;
        if (result.options && result.options.length > 0) {
          reply += '\n\n请选择：\n' + result.options.map((opt, i) => `${i + 1}. ${opt}`).join('\n');
        }
        return { text: reply };
      } else if (result.status === 'done') {
        return this._buildResponse(result.answer, result.image_urls);
      } else if (result.status === 'failed') {
        return { text: `处理失败: ${result.message}` };
      } else {
        return { text: result.answer || result.message || '处理完成' };
      }

    } catch (error) {
      stats.errorCount++;
      console.error('[Gateway] 调用 Python Agent 失败:', error);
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

  // 检查是否是命令
  async checkCommand(text) {
    try {
      const response = await fetch(PYTHON_COMMAND_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text })
      });

      if (!response.ok) {
        // 命令接口失败，返回不是命令
        return { is_command: false, response: null };
      }

      return await response.json();
    } catch (error) {
      // 命令接口失败，返回不是命令
      console.log('[Gateway] 命令检查失败，继续处理消息');
      return { is_command: false, response: null };
    }
  }

  clearSession(conversationId) {
    console.log(`[Gateway] 清除会话: ${conversationId}`);
    const sessionId = sessionMap.get(conversationId);
    if (sessionId) {
      // 通知 Python 端清除历史
      fetch(`${PYTHON_HISTORY_URL}/${sessionId}`, {
        method: 'DELETE'
      }).catch(err => console.error('[Gateway] 清除会话失败:', err));
      sessionMap.delete(conversationId);
    }
  }
}

// 主函数
async function main() {
  // 1. 检查登录状态
  if (!isLoggedIn()) {
    console.log('请先运行 npm run login 扫码登录微信');
    process.exit(1);
  }

  // 2. 创建 Agent
  const agent = new PythonBridgeAgent();

  // 3. 启动 Bot
  console.log('[Gateway] 启动微信消息网关...');
  console.log(`[Gateway] Python Agent 地址: ${PYTHON_AGENT_URL}`);
  console.log(`[Gateway] 命令接口地址: ${PYTHON_COMMAND_URL}`);

  const bot = start(agent, {
    log: (msg) => console.log(`[Weixin] ${msg}`)
  });

  // 注入 bot 实例，用于发送多张图片
  agent.bot = bot;

  console.log('[Gateway] 网关已启动，等待消息...');
  console.log('[Gateway] 命令处理已移至 Python 端');
  console.log('[Gateway] 按 Ctrl+C 停止');

  // 4. 保持运行
  await bot.wait();
}

// 优雅退出
process.on('SIGINT', () => {
  console.log('\n[Gateway] 正在停止...');
  console.log(`[Gateway] 统计: 处理 ${stats.messageCount} 条消息，${stats.errorCount} 次错误`);
  process.exit(0);
});

main().catch(console.error);
