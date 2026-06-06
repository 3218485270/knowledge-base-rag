import { login, isLoggedIn } from 'weixin-agent-sdk';
import { writeFileSync, mkdirSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';
import { exec } from 'child_process';

const __dirname = dirname(fileURLToPath(import.meta.url));

async function main() {
  if (isLoggedIn()) {
    console.log('✅ 已经登录，无需重复登录');
    return;
  }

  console.log('=' .repeat(50));
  console.log('微信扫码登录（浏览器模式）');
  console.log('=' .repeat(50));
  console.log('');
  console.log('正在启动登录流程...');
  console.log('');

  try {
    const accountId = await login({
      log: (msg) => {
        console.log(msg);

        // 检测二维码链接
        const urlMatch = msg.match(/https?:\/\/[^\s]+/);
        if (urlMatch) {
          const qrUrl = urlMatch[0];

          // 生成 HTML 文件
          const htmlContent = `
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>微信扫码登录</title>
  <style>
    * {
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .container {
      background: white;
      border-radius: 20px;
      padding: 40px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.3);
      text-align: center;
      max-width: 500px;
      width: 90%;
    }
    h1 {
      color: #333;
      margin-bottom: 10px;
      font-size: 24px;
    }
    .subtitle {
      color: #666;
      margin-bottom: 30px;
      font-size: 14px;
    }
    .qr-container {
      background: #f5f5f5;
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .qr-link {
      word-break: break-all;
      color: #667eea;
      font-size: 12px;
      text-decoration: none;
      display: block;
      margin-top: 10px;
    }
    .qr-link:hover {
      text-decoration: underline;
    }
    .steps {
      text-align: left;
      margin-top: 20px;
      padding: 20px;
      background: #f9f9f9;
      border-radius: 10px;
    }
    .steps h3 {
      color: #333;
      margin-bottom: 10px;
    }
    .steps ol {
      color: #666;
      padding-left: 20px;
    }
    .steps li {
      margin-bottom: 8px;
    }
    .tip {
      margin-top: 20px;
      padding: 15px;
      background: #fff3cd;
      border-radius: 10px;
      color: #856404;
      font-size: 13px;
    }
    .refresh-btn {
      margin-top: 20px;
      padding: 12px 30px;
      background: #667eea;
      color: white;
      border: none;
      border-radius: 25px;
      font-size: 16px;
      cursor: pointer;
      transition: background 0.3s;
    }
    .refresh-btn:hover {
      background: #5a6fd6;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>🔗 微信扫码登录</h1>
    <p class="subtitle">使用微信扫描下方二维码连接 AI Agent</p>

    <div class="qr-container">
      <p>请使用微信扫描二维码：</p>
      <a href="${qrUrl}" target="_blank" class="qr-link">${qrUrl}</a>
    </div>

    <div class="steps">
      <h3>📱 扫码步骤：</h3>
      <ol>
        <li>打开微信 APP</li>
        <li>点击右上角 "+" 图标</li>
        <li>选择 "扫一扫"</li>
        <li>扫描上方二维码或点击链接</li>
        <li>在手机上确认登录</li>
      </ol>
    </div>

    <div class="tip">
      ⏰ 二维码有效期约 2 分钟，请尽快完成扫码
    </div>

    <button class="refresh-btn" onclick="location.reload()">🔄 刷新二维码</button>
  </div>
</body>
</html>`;

          // 保存 HTML 文件
          const htmlPath = join(__dirname, 'qrcode.html');
          writeFileSync(htmlPath, htmlContent, 'utf-8');

          console.log('');
          console.log('=' .repeat(50));
          console.log('📱 请扫描二维码登录');
          console.log('=' .repeat(50));
          console.log('');
          console.log('已生成二维码页面: ' + htmlPath);
          console.log('');

          // 尝试用浏览器打开
          const openCmd = process.platform === 'win32' ? 'start' : 'open';
          exec(`${openCmd} "${htmlPath}"`, (err) => {
            if (err) {
              console.log('无法自动打开浏览器，请手动打开上述文件');
            } else {
              console.log('✅ 已在浏览器中打开二维码页面');
            }
          });

          console.log('');
          console.log('或直接访问链接: ' + qrUrl);
          console.log('');
        }
      }
    });

    console.log('');
    console.log('=' .repeat(50));
    console.log('✅ 登录成功！');
    console.log('=' .repeat(50));
    console.log(`账号ID: ${accountId}`);
    console.log('');
    console.log('下一步：');
    console.log('  npm start    # 启动网关');
    console.log('');

  } catch (error) {
    console.error('');
    console.error('❌ 登录失败:', error.message);
    console.error('');
    console.error('解决方案：');
    console.error('1. 删除 ~/.openclaw 目录后重试');
    console.error('2. 确保网络连接正常');
    console.error('3. 使用最新版微信');
  }
}

main();
