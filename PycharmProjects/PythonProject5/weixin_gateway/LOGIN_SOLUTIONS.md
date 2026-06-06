# 微信登录解决方案

## 快速解决方案

### 方案 1：浏览器模式（最推荐）

```bash
cd weixin_gateway
npm run login:browser
```

**优点**：
- 自动打开浏览器
- 显示大尺寸二维码
- 清晰的扫码步骤
- 最容易扫描

### 方案 2：改进版登录

```bash
npm run login:improved
```

**优点**：
- 更详细的提示
- 更好的错误处理
- 显示解决方案

### 方案 3：重新登录

```bash
# 先登出
npm run logout

# 再登录
npm run login:browser
```

## 详细步骤

### 步骤 1：检查环境

```bash
# 检查 Node.js 版本
node --version
# 应该显示 v22.x.x 或更高

# 检查 npm 包
cd weixin_gateway
npm list weixin-agent-sdk
```

### 步骤 2：清除旧配置

```bash
# Windows CMD
rmdir /s /q %USERPROFILE%\.openclaw

# Windows PowerShell
Remove-Item -Recurse -Force $env:USERPROFILE\.openclaw

# 或使用 logout 命令
npm run logout
```

### 步骤 3：使用浏览器登录

```bash
cd weixin_gateway
npm run login:browser
```

这会：
1. 生成 HTML 文件
2. 自动用浏览器打开
3. 显示大二维码
4. 提供扫码步骤

### 步骤 4：扫码登录

1. 在浏览器中查看二维码
2. 打开微信 APP
3. 点击右上角 "+"
4. 选择 "扫一扫"
5. 扫描浏览器中的二维码
6. 在手机上确认登录

## 其他登录方式

### 使用标准登录

```bash
npm run login
```

**注意**：如果终端二维码无法扫描，请使用浏览器模式。

### 使用改进版登录

```bash
npm run login:improved
```

提供更详细的日志和错误提示。

## 故障排查

### 问题 1：二维码显示乱码

**原因**：终端编码问题

**解决**：
1. 使用浏览器模式：`npm run login:browser`
2. 或切换终端编码：`chcp 65001`
3. 使用 Windows Terminal

### 问题 2：扫码超时

**原因**：超过 2 分钟未完成扫码

**解决**：
1. 重新运行登录命令
2. 尽快完成扫码
3. 使用浏览器模式（更快）

### 问题 3：登录失败

**原因**：网络问题或微信版本不支持

**解决**：
1. 检查网络连接
2. 更新微信到最新版本
3. 尝试使用手机网络

### 问题 4：找不到二维码

**原因**：日志输出被截断

**解决**：
1. 使用浏览器模式
2. 放大终端窗口
3. 向上滚动查看

## 终端推荐

### Windows Terminal（推荐）

1. 从 Microsoft Store 安装
2. 支持 UTF-8 编码
3. 支持大字体
4. 支持多标签

### PowerShell

1. 内置 Windows
2. 支持 UTF-8
3. 可自定义字体

### Git Bash

1. 随 Git 安装
2. 类 Unix 环境
3. 支持 UTF-8

### VS Code 终端

1. 集成开发环境
2. 支持 UTF-8
3. 可自定义设置

## 终端设置

### Windows Terminal 设置

1. 打开设置（Ctrl + ,）
2. 选择配置文件
3. 外观 → 字体大小：16
4. 外观 → 窗口大小：120x40

### PowerShell 设置

1. 右键标题栏
2. 选择 "属性"
3. 字体 → 大小：16
4. 布局 → 窗口大小：120x40

### CMD 设置

1. 右键标题栏
2. 选择 "属性"
3. 字体 → 大小：16
4. 布局 → 窗口大小：120x40
5. 选项 → 当前代码页：65001 (UTF-8)

## 高级技巧

### 技巧 1：截图扫码

如果浏览器二维码太大：
1. 截图二维码区域
2. 保存为图片
3. 用微信 "从相册选取二维码"

### 技巧 2：使用手机浏览器

1. 复制终端中的链接
2. 发送到手机
3. 在手机浏览器中打开
4. 使用微信 "从相册选取二维码"

### 技巧 3：使用微信 PC 版

1. 登录微信 PC 版
2. 使用 "文件传输助手"
3. 发送二维码链接
4. 在手机上点击链接

## 验证登录成功

登录成功后会显示：

```
✅ 登录成功！
账号ID: xxxxxxxx
```

然后可以启动网关：

```bash
npm start
```

## 获取帮助

如果以上方案都无法解决：

1. 查看详细文档：[二维码问题排查](TROUBLESHOOT_QRCODE.md)
2. 检查 GitHub Issues
3. 提交新 Issue

## 联系支持

提供以下信息：
1. `node --version` 输出
2. `npm run login` 完整输出
3. 使用的终端类型
4. 操作系统版本
5. 错误截图
