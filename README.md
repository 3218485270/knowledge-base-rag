# 掌柜智库 - RAG 知识库问答系统

基于 LangGraph + RAG 技术栈的产品手册智能问答系统。支持 PDF 文档导入、向量检索、混合搜索、重排序，并可通过微信进行交互。

## 功能特性

- **PDF 文档解析**：基于 MinerU (magic-pdf) 的高精度 PDF 解析，支持 OCR
- **智能分片**：自动将文档按语义切片，提取商品型号
- **混合检索**：Milvus 向量数据库，支持稠密 + 稀疏双路召回
- **重排序**：BGE-Reranker 对召回结果精排
- **LLM 问答**：基于阿里云 DashScope (Qwen) 大模型生成回答
- **Web 搜索**：集成百炼 MCP WebSearch 扩展知识来源
- **微信集成**：通过 weixin-agent-sdk 实现微信消息收发
- **会话管理**：MongoDB 存储聊天历史，支持多轮对话

## 技术栈

| 组件 | 技术 | 用途 |
|------|------|------|
| 后端框架 | FastAPI + Uvicorn | REST API 服务 |
| Agent 编排 | LangGraph + LangChain | RAG 流程状态机 |
| LLM | 阿里云 DashScope (Qwen-Flash) | 问答生成 |
| 向量模型 | BGE-M3 (FlagEmbedding) | 文档/查询向量化 |
| 重排序 | BGE-Reranker-Large | 召回结果精排 |
| 向量数据库 | Milvus | 稠密+稀疏混合检索 |
| 对象存储 | MinIO | 文档图片存储 |
| 文档解析 | MinerU (magic-pdf) | PDF 转 Markdown + OCR |
| 聊天存储 | MongoDB | 会话历史持久化 |
| 微信网关 | weixin-agent-sdk (Node.js) | 微信消息收发 |
| 包管理 | UV (Python) / npm (Node.js) | 依赖管理 |

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户交互层                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  Web 前端     │  │  微信消息     │  │  API 调用         │   │
│  │  (HTML/JS)   │  │  (Node.js)   │  │  (curl/Postman)  │   │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘   │
└─────────┼─────────────────┼───────────────────┼─────────────┘
          │                 │                   │
          ▼                 ▼                   ▼
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI 服务层                          │
│  ┌─────────────────────┐  ┌─────────────────────────────┐   │
│  │  导入服务 :8000       │  │  查询服务 :8001              │   │
│  │  POST /upload        │  │  POST /query                │   │
│  │  GET  /status/{id}   │  │  GET  /stream/{session_id}  │   │
│  │  GET  /import        │  │  POST /command              │   │
│  └──────────┬──────────┘  └──────────┬──────────────────┘   │
└─────────────┼─────────────────────────┼─────────────────────┘
              │                         │
              ▼                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    LangGraph Agent 层                        │
│  ┌─────────────────────┐  ┌─────────────────────────────┐   │
│  │  导入流程 (StateGraph) │  │  查询流程 (StateGraph)       │   │
│  │                     │  │                             │   │
│  │  PDF→MD→图片提取     │  │  型号确认→向量检索→重排序      │   │
│  │  →文档分片→型号识别   │  │  →Web搜索→RRF融合→答案生成   │   │
│  │  →向量化→导入Milvus  │  │                             │   │
│  └──────────┬──────────┘  └──────────┬──────────────────┘   │
└─────────────┼─────────────────────────┼─────────────────────┘
              │                         │
              ▼                         ▼
┌─────────────────────────────────────────────────────────────┐
│                       数据存储层                             │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐   │
│  │  Milvus  │ │  MinIO   │ │ MongoDB  │ │  LLM API     │   │
│  │  向量库   │ │  对象存储 │ │  聊天记录 │ │  (DashScope) │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## 项目结构

```
PythonProject5/
├── app/                          # 主应用代码
│   ├── conf/                     # 配置模块（从 .env 读取）
│   ├── clients/                  # 数据库客户端（Milvus/MinIO/MongoDB）
│   ├── core/                     # 核心工具（日志、Prompt 加载）
│   ├── lm/                       # LLM 工具（Embedding/Reranker）
│   ├── utils/                    # 通用工具（上下文管理、Token 计数等）
│   ├── import_process/           # 知识库导入流程
│   │   ├── agent/                # LangGraph 导入工作流
│   │   ├── api/                  # 导入 FastAPI 服务 (端口 8000)
│   │   └── page/                 # 导入前端页面
│   └── query_process/            # 知识库查询流程
│       ├── agent/                # LangGraph 查询工作流
│       ├── api/                  # 查询 FastAPI 服务 (端口 8001)
│       └── page/                 # 查询前端页面
├── doc/                          # PDF 文档示例
├── prompts/                      # Prompt 模板文件
├── weixin_gateway/               # 微信消息网关 (Node.js)
├── start_agent.py                # 查询服务启动入口
├── weixin_agent_adapter.py       # 微信消息适配器
├── pyproject.toml                # Python 依赖配置
├── .env.example                  # 环境变量模板
└── README.md                     # 本文件
```

## 环境要求

| 依赖 | 最低版本 | 说明 |
|------|---------|------|
| Python | 3.11+ | 必须 |
| Node.js | 22+ | 微信网关需要 |
| GPU (可选) | CUDA 12.x | 加速 Embedding/Reranker |
| RAM | 16GB+ | 模型加载需要 |

## 外部服务依赖

以下服务需要提前安装并运行：

| 服务 | 默认地址 | 安装方式 |
|------|---------|---------|
| Milvus | http://localhost:19530 | [Docker 安装](https://milvus.io/docs/install_standalone-docker.md) |
| MinIO | localhost:9004 | [Docker 安装](https://min.io/docs/minio/linux/index.html) |
| MongoDB | mongodb://localhost:27017 | [Docker 安装](https://www.mongodb.com/docs/manual/installation/) |

### Docker 快速启动外部服务

```bash
# Milvus (standalone)
docker run -d --name milvus \
  -p 19530:19530 -p 9091:9091 \
  -v ~/milvus:/var/lib/milvus \
  milvusdb/milvus:latest \
  milvus run standalone

# MinIO
docker run -d --name minio \
  -p 9000:9000 -p 9004:9004 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  minio/minio server /data --console-address ":9004"

# MongoDB
docker run -d --name mongodb \
  -p 27017:27017 \
  mongo:latest
```

## 安装步骤

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd PythonProject5
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入以下必要配置：

| 变量 | 必填 | 说明 | 获取方式 |
|------|------|------|---------|
| `OPENAI_API_KEY` | 是 | DashScope API Key | [阿里云控制台](https://dashscope.console.aliyun.com/) |
| `MINERU_API_TOKEN` | 是 | MinerU PDF 解析 Token | [MinerU 官网](https://mineru.net) |
| `BGE_M3_PATH` | 是 | BGE-M3 模型本地路径 | 从 ModelScope 下载 |
| `BGE_RERANKER_LARGE` | 是 | Reranker 模型本地路径 | 从 ModelScope 下载 |
| `MILVUS_URL` | 否 | Milvus 地址 | 默认 localhost:19530 |
| `MINIO_*` | 否 | MinIO 配置 | 默认 localhost:9004 |
| `MONGO_URL` | 否 | MongoDB 地址 | 默认 localhost:27017 |

### 3. 安装 Python 依赖

本项目使用 [UV](https://docs.astral.sh/uv/) 管理依赖：

```bash
# 安装 UV（如果没有）
pip install uv

# 同步依赖（会自动创建虚拟环境）
uv sync
```

> 如果不使用 UV，也可以用 pip：
> ```bash
> python -m venv .venv
> .venv\Scripts\activate   # Windows
> pip install -r requirements.txt  # 需要先手动导出
> ```

### 4. 下载模型

需要下载两个本地模型：

**BGE-M3 向量模型**（用于文档和查询的向量化）：
```bash
# 使用 modelscope 下载
python -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-m3', cache_dir='G:/ai_models/modelscope_cache/models')
"
```

**BGE-Reranker-Large 重排序模型**（用于召回结果精排）：
```bash
python -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-reranker-large', cache_dir='G:/ai_models/modelscope_cache/models/rerank')
"
```

下载完成后，在 `.env` 中设置对应的本地路径：
```
BGE_M3_PATH=G:\ai_models\modelscope_cache\models\BAAI\bge-m3
BGE_RERANKER_LARGE=G:\ai_models\modelscope_cache\models\rerank\BAAI\bge-reranker-large
```

> 模型较大（BGE-M3 约 2.2GB，Reranker 约 1.3GB），请确保磁盘空间充足。
> 如无 GPU，将 `BGE_DEVICE` 和 `BGE_RERANKER_DEVICE` 设为 `cpu`，`BGE_FP16` 和 `BGE_RERANKER_FP16` 设为 `0`。

### 5. 安装微信网关依赖（可选）

如需使用微信功能：

```bash
cd weixin_gateway
npm install
cd ..
```

## 启动服务

需要启动多个服务，**请使用不同的终端窗口**分别运行：

### 终端 1：启动导入服务（知识库文档上传）

```bash
python -m app.import_process.api.file_import_service
```

启动后访问：
- 导入页面：http://127.0.0.1:8000/import

### 终端 2：启动查询服务（问答 API）

```bash
python start_agent.py
```

启动后访问：
- 健康检查：http://127.0.0.1:8001/health
- 聊天页面：http://127.0.0.1:8001/chat.html

### 终端 3：启动微信网关（可选）

```bash
# 第一步：微信扫码登录
cd weixin_gateway
npm run login

# 第二步：启动网关
npm start
```

看到 `网关已启动，等待消息...` 表示成功。

### 启动顺序总结

```
1. 启动外部服务 (Milvus / MinIO / MongoDB)
2. 启动导入服务  (端口 8000)
3. 启动查询服务  (端口 8001)
4. 启动微信网关  (可选)
```

## 使用指南

### 导入文档

1. 访问 http://127.0.0.1:8000/import
2. 上传 PDF 文件（支持批量上传）
3. 系统自动执行：PDF 解析 → Markdown 转换 → 图片提取 → 文档分片 → 型号识别 → 向量化 → 导入 Milvus
4. 通过 `/status/{task_id}` 接口查看处理进度

### 查询问答

**Web 页面方式：**
访问 http://127.0.0.1:8001/chat.html，直接输入问题。

**API 方式：**

```bash
# 非流式查询
curl -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "H3C路由器怎么恢复出厂设置?", "session_id": "test-001"}'

# 流式查询
curl -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "打印机卡纸怎么办?", "is_stream": true}'
```

**微信方式：**
直接在微信中发送消息给已登录的账号。

### 微信命令

在微信中可发送以下命令：

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助信息 |
| `/clear` | 清除当前会话历史 |
| `/status` | 查看服务状态 |
| `/time` | 查看当前时间 |

自定义命令：编辑 `weixin_agent_adapter.py` 中的 `commands` 字典。

## API 接口文档

### 导入服务 (端口 8000)

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/upload` | 上传文件，触发导入流程 |
| `GET` | `/status/{task_id}` | 查询任务处理进度 |
| `GET` | `/import` | 导入页面 |

### 查询服务 (端口 8001)

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/query` | 提交查询（支持流式/非流式） |
| `GET` | `/stream/{session_id}` | SSE 流式返回 |
| `POST` | `/command` | 处理微信命令 |
| `GET` | `/chat.html` | 聊天页面 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/sessions` | 获取所有会话列表 |
| `GET` | `/history/{session_id}` | 获取会话历史 |
| `DELETE` | `/history/{session_id}` | 清除会话历史 |

## 故障排查

### 模型加载失败

```
Error: BGE-M3 模型路径不存在
```

检查 `.env` 中 `BGE_M3_PATH` 路径是否正确，模型是否已下载。

### Milvus 连接失败

```
Error: Fail connecting to server on localhost:19530
```

确认 Milvus 服务已启动：`docker ps | grep milvus`

### 端口被占用

```
Error: [Errno 10048] 通常每个套接字地址只允许使用一次
```

```bash
# 查找占用端口的进程
netstat -ano | findstr :8000
netstat -ano | findstr :8001

# 终止进程
taskkill /PID <进程ID> /F
```

### GPU 内存不足

将 `.env` 中的设备配置改为 CPU 模式：
```
BGE_DEVICE=cpu
BGE_FP16=0
BGE_RERANKER_DEVICE=cpu
BGE_RERANKER_FP16=0
```

### 微信登录超时

```bash
# 删除登录缓存，重新登录
rm -rf ~/.openclaw
cd weixin_gateway
npm run login
```

## 许可证

MIT License
