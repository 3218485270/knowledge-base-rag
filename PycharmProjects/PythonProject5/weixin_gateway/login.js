import { login, isLoggedIn } from 'weixin-agent-sdk';

async function main() {
  if (isLoggedIn()) {
    console.log('✅ 已经登录，无需重复登录');
    return;
  }

  console.log('正在启动微信扫码登录...');
  const accountId = await login();
  console.log(`✅ 登录成功！账号ID: ${accountId}`);
  console.log('现在可以运行 npm start 启动网关了');
}

main().catch(console.error);
