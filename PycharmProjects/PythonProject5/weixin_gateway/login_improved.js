import { login, isLoggedIn } from 'weixin-agent-sdk';
import { exec } from 'child_process';
import { promisify } from 'util';

const execAsync = promisify(exec);

async function main() {
  if (isLoggedIn()) {
    console.log('✅ 已经登录，无需重复登录');
    console.log('如果需要重新登录，请先运行: node logout.js');
    return;
  }

  console.log('=' .repeat(50));
  console.log('微信扫码登录');
  console.log('=' .repeat(50));
  console.log('');
  console.log('正在启动登录流程...');
  console.log('');
  console.log('如果终端二维码无法扫描，请尝试：');
  console.log('1. 使用 Windows Terminal 或 PowerShell');
  console.log('2. 放大终端窗口');
  console.log('3. 使用下方的二维码链接');
  console.log('');

  try {
    const accountId = await login({
      log: (msg) => {
        // 自定义日志处理
        if (msg.includes('二维码链接')) {
          console.log('\n' + '=' .repeat(50));
          console.log('📱 请使用微信扫描二维码');
          console.log('=' .repeat(50));
        }
        console.log(msg);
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
    console.error('可能的原因：');
    console.error('1. 网络连接问题');
    console.error('2. 扫码超时（请在2分钟内完成扫码）');
    console.error('3. 微信版本不支持');
    console.error('');
    console.error('解决方案：');
    console.error('1. 检查网络连接');
    console.error('2. 删除 ~/.openclaw 目录后重试');
    console.error('3. 使用最新版微信');
    console.error('');
    console.error('详细步骤：');
    console.error('  # Windows');
    console.error('  rmdir /s /q %USERPROFILE%\\.openclaw');
    console.error('');
    console.error('  # 然后重新运行');
    console.error('  node login_improved.js');
  }
}

main();
