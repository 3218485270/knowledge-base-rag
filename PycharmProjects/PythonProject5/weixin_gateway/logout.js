import { logout, isLoggedIn } from 'weixin-agent-sdk';

async function main() {
  console.log('=' .repeat(50));
  console.log('微信登出');
  console.log('=' .repeat(50));
  console.log('');

  if (!isLoggedIn()) {
    console.log('当前没有登录的账号');
    return;
  }

  console.log('正在登出...');

  try {
    logout({
      log: (msg) => console.log(msg)
    });

    console.log('');
    console.log('✅ 已成功登出');
    console.log('');
    console.log('如需重新登录，请运行:');
    console.log('  node login_improved.js');
    console.log('');

  } catch (error) {
    console.error('');
    console.error('❌ 登出失败:', error.message);
    console.error('');
    console.error('请手动删除配置目录:');
    console.error('  Windows: %USERPROFILE%\\.openclaw');
    console.error('  macOS/Linux: ~/.openclaw');
  }
}

main();
