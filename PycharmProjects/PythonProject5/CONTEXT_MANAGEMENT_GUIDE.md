# 上下文管理改造指南

> 借鉴 RAGFlow（https://github.com/infiniflow/ragflow）的上下文管理策略
> 适配你的 PythonProject5（LangGraph + Milvus + MongoDB）项目

---

## 一、你的项目现状

### 当前的截断方式

在 `app/query_process/agent/nodes/node_answer_output.py` 的 `step_2_construct_prompt` 中：

```python
MAX_CONTEXT_CHARS = 12000

# 文档截断：按字符数
for i, doc in enumerate(reranked_docs, start=1):
    ...
    if used + len(doc) > MAX_CONTEXT_CHARS:
        break

# 历史截断：和文档共用同一个字符上限
for msg in history:
    ...
    used += len(history_str) + 2
    if used > MAX_CONTEXT_CHARS:
        break
```

### 存在的问题

| 问题 | 影响 |
|------|------|
| 字符数 ≠ token 数 | 中文 1 字 ≈ 1-2 token，英文 1 词 ≈ 1 token，用字符截断不精确，可能超出模型限制 |
| 文档和历史共用上限 | 文档多了历史就被截没了，反之亦然，没有合理分配 |
| 无滑动窗口 | `limit=10` 按条数取历史，不区分轮次，可能截断在一轮对话的中间 |
| 无历史压缩 | 长对话时早期历史占用大量 token，但对当前问题价值不大 |
| 无多轮改写 | 用户说"那温度呢？"，系统不知道"那"指的是什么 |

---

## 二、新建了哪些文件

### 文件 1：`app/utils/token_utils.py`

**作用：** Token 计数基础设施，所有上下文管理的地基

**核心函数：**

```python
num_tokens(text) -> int              # 计算文本的 token 数
truncate_to_tokens(text, max) -> str # 按 token 截断文本，不切断单词
messages_token_count(messages) -> int # 计算消息列表的总 token 数
```

**原理：**
```python
encoder = tiktoken.get_encoding("cl100k_base")

# 截断的三步法：encode → 截断 → decode
tokens = encoder.encode("很长的文本...")   # 文本 → token 列表
truncated_tokens = tokens[:100]            # 截取前 100 个 token
result = encoder.decode(truncated_tokens)  # token 列表 → 文本
```

**为什么用 `cl100k_base`？**
- 这是 GPT-3.5/4 系列使用的编码器
- qwen 系列通过 DashScope 的 OpenAI 兼容端点调用，token 划分方式接近
- 不需要加载模型文件，纯 Python 实现，速度很快

---

### 文件 2：`app/utils/context_manager.py`

**作用：** 上下文管理的核心策略层，包含 5 个部分

#### 部分 1：`message_fit_in()` —— 分层截断消息列表

**对应 RAGFlow：** `rag/prompts/generator.py` 第 68-117 行

**三层截断策略：**

```
输入: [system, user1, assistant1, user2, assistant2, user3]
                │
                ▼
        ┌─ 总 token < 预算？ ──Yes──→ 原样返回
        │       No
        ▼
    只保留: [system, user3]  （删除所有中间对话历史）
        │
        ▼
    ┌─ 总 token < 预算？ ──Yes──→ 返回
    │       No
    ▼
    按比例截断:
    ├── system 占比 > 80% → 优先保留 user3，截断 system
    └── system 占比 ≤ 80% → 优先保留 system，截断 user3
```

**为什么要"先删中间历史"？**
- system prompt 包含知识库内容和指令，是最重要的
- 用户当前问题（最后一条）是必须回答的
- 中间的对话历史是"可以牺牲的"——丢失了不影响当前回答的基本能力

**为什么要"按比例截断"？**
- 极端情况下，system prompt + 用户问题仍然超预算
- 如果 system 很长（比如注入了大量知识库内容），优先保留用户问题
- 如果用户问题很长（比如贴了一大段文本），优先保留 system

#### 部分 2：`select_docs_by_tokens()` —— 知识库文档的 token 预算

**对应 RAGFlow：** `rag/prompts/generator.py` 第 127-161 行的 `kb_prompt()`

```python
# 逐条累加 token，超出预算就停
for doc in docs:
    if used_tokens + doc_tokens > budget * 0.97:
        break  # 97% 阈值，留 3% 安全余量
    selected.append(doc)
```

**为什么独立预算？**
- 避免文档和历史互相挤占
- 可以按需调整比例：比如知识库质量高就多分给文档，对话很重要就多分给历史

#### 部分 3：`select_history_by_window()` —— 历史滑动窗口

**对应 RAGFlow：** `agent/canvas.py` 第 719-728 行的 `get_history()`

```python
# 按"轮"取（1轮 = user + assistant 各1条）
window_size=5 → 取最近 10 条消息
```

**为什么按"轮"而不是按"条"？**
- 一轮对话是完整的问答对
- 如果按条数截断在 assistant 回答之后、user 提问之前，LLM 会困惑"谁问了什么"

#### 部分 4：`compress_history()` —— 历史摘要压缩

**对应 RAGFlow：** `tool_call_summary()` 的思路

```
原始（10轮）：
  用户: HAK 180 怎么用？
  助手: 操作步骤是...
  用户: 温度怎么调？
  助手: 温度面板在...
  ...（后续 6 轮）

压缩后：
  [摘要] 用户咨询 HAK 180 使用方法，已讨论操作步骤和温度调节。
  [最近]
  用户: 那压力呢？
  助手: 压力调节...
```

**什么时候用压缩？**
- 短对话（< 5 轮）：不需要压缩，直接用原文
- 长对话（>= 5 轮）：早期对话压缩为摘要，最近 2 轮保留原文
- 需要 LLM 调用：有额外的 API 开销，但节省的 token 远大于消耗

#### 部分 5：`build_context_with_budget()` —— 组装函数

**对应你原来的 `step_2_construct_prompt` 中的截断逻辑**

**Token 预算分配：**
```
模型上下文窗口 (例如 qwen-flash 的 32768)
    │
    ├── 95% = 31130 tokens 用于输入
    │   ├── 60% = 18678 tokens → 知识库文档
    │   ├── 25% =  7782 tokens → 历史对话
    │   └── 15% =  4670 tokens → system prompt + 用户问题（预留）
    │
    └── 5% = 1638 tokens 预留给生成输出
```

---

## 三、如何集成到现有代码

### Step 0：安装依赖

在 `pyproject.toml` 的 `dependencies` 中添加：

```toml
"tiktoken>=0.7.0",
```

然后执行：
```bash
uv sync
```

### Step 1：修改 `node_answer_output.py` 的 `step_2_construct_prompt`

**原来的代码（第 32-98 行）：**

```python
MAX_CONTEXT_CHARS = 12000

def step_2_construct_prompt(state):
    original_query = state.get("original_query", "")
    rewritten_query = state.get("rewritten_query", "")
    question = rewritten_query if rewritten_query else original_query
    history = state.get("history", [])
    item_names = state.get("item_names", [])
    reranked_docs = state.get("reranked_docs") or []

    docs = []
    used = 0
    for i, doc in enumerate(reranked_docs, start=1):
        text = (doc.get("text", "") or "").strip()
        if not text:
            continue
        # ... 格式化 doc ...
        if used + len(doc) > MAX_CONTEXT_CHARS:
            break
        docs.append(doc)
        used += len(doc) + 2
    context_str = "\n\n".join(docs) if docs else "无参考内容"

    history_str = ""
    if history:
        for msg in history:
            # ... 格式化 history ...
            used += len(history_str) + 2
            if used > MAX_CONTEXT_CHARS:
                break
    else:
        history_str = "无历史对话"

    item_names_str = ",".join(item_names) if item_names else "无指定商品"
    prompt = load_prompt("answer_out",
                         context=context_str,
                         history=history_str,
                         item_names=item_names_str,
                         question=question)
    return prompt
```

**改为：**

```python
from app.utils.context_manager import build_context_with_budget
from app.lm.lm_utils import get_llm_client

def step_2_construct_prompt(state):
    original_query = state.get("original_query", "")
    rewritten_query = state.get("rewritten_query", "")
    question = rewritten_query if rewritten_query else original_query
    history = state.get("history", [])
    item_names = state.get("item_names", [])
    reranked_docs = state.get("reranked_docs") or []

    # ===== 新增：用 token 预算管理上下文 =====
    # 如果你知道模型的上下文窗口大小，传入；否则用默认值 32768
    # qwen-flash 一般是 131072，qwen-plus 一般是 131072
    # 你可以在 .env 中配置 LLM_MAX_TOKENS=131072
    model_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "32768"))

    context_str, history_str, used_tokens = build_context_with_budget(
        reranked_docs=reranked_docs,
        history=history,
        model_max_tokens=model_max_tokens,
        doc_ratio=0.60,       # 60% 给知识库文档
        history_ratio=0.25,   # 25% 给历史对话
        compress=False,       # 暂不用摘要压缩，先用滑动窗口
        llm_client=None,
    )
    # ===== 新增结束 =====

    item_names_str = ",".join(item_names) if item_names else "无指定商品"
    prompt = load_prompt("answer_out",
                         context=context_str,
                         history=history_str,
                         item_names=item_names_str,
                         question=question)

    logger.info(f"组装后的提示词为：{prompt}")
    logger.info(f"上下文 token 用量: {used_tokens}/{int(model_max_tokens * 0.95)}")
    return prompt
```

**改动量：** 删除原来的 for 循环截断逻辑，替换为 3 行调用

### Step 2（可选）：启用历史摘要压缩

如果你的对话经常超过 5 轮，可以启用压缩：

```python
context_str, history_str, used_tokens = build_context_with_budget(
    reranked_docs=reranked_docs,
    history=history,
    model_max_tokens=model_max_tokens,
    compress=True,            # 启用压缩
    llm_client=get_llm_client(),  # 传入 LLM 客户端
)
```

### Step 3（可选）：修改历史获取的窗口大小

在 `node_item_name_confirm.py` 的第 397 行：

```python
# 原来
raw_history = get_recent_messages(session_id, limit=10)

# 改为：按轮次取（5轮 = 10条）
raw_history = get_recent_messages(session_id, limit=10)
# 这里 limit=10 实际上就是 5 轮，效果等价
# 但如果想改成 8 轮，就写 limit=16
```

### Step 4（可选）：在 `.env` 中添加配置

```env
# 模型上下文窗口大小（根据你使用的模型调整）
# qwen-flash: 131072
# qwen-plus: 131072
# qwen-turbo: 131072
# qwen3-32b: 32768
LLM_MAX_TOKENS=32768
```

---

## 四、代码对照表

| RAGFlow 源文件 | RAGFlow 函数 | 你的项目新文件 | 新函数 |
|---------------|-------------|--------------|--------|
| `common/token_utils.py` | `num_tokens_from_string()` | `app/utils/token_utils.py` | `num_tokens()` |
| `common/token_utils.py` | `truncate()` | `app/utils/token_utils.py` | `truncate_to_tokens()` |
| `rag/prompts/generator.py` | `message_fit_in()` | `app/utils/context_manager.py` | `message_fit_in()` |
| `rag/prompts/generator.py` | `kb_prompt()` | `app/utils/context_manager.py` | `select_docs_by_tokens()` |
| `agent/canvas.py` | `get_history()` | `app/utils/context_manager.py` | `select_history_by_window()` |
| `rag/prompts/generator.py` | `tool_call_summary()` | `app/utils/context_manager.py` | `compress_history()` |
| （无直接对应） | （分散在各处） | `app/utils/context_manager.py` | `build_context_with_budget()` |
| `rag/prompts/generator.py` | `full_question()` | `app/utils/query_rewriter.py` | `full_question()` (async) + `full_question_sync()` (sync) |

---

## 五、多轮对话改写（已实现）

### 5.1 新增文件：`app/utils/query_rewriter.py`

**对应 RAGFlow：** `rag/prompts/generator.py` 第 244-277 行的 `full_question()`

**解决的问题：**

```
用户第一轮: "HAK 180 怎么用？"
用户第二轮: "那温度呢？"
                ↓
    "那温度呢？" 单独拿去检索 → 搜不到任何结果
    改写为 "HAK 180 烫金机的温度怎么调节？" → 精准命中
```

**核心函数：**

```python
# 同步版本（用于 LangGraph 的 invoke 调用）
from app.utils.query_rewriter import full_question_sync

new_query = full_question_sync(
    messages=[{"role": "user", "text": "HAK 180 怎么用？"},
              {"role": "assistant", "text": "操作步骤..."},
              {"role": "user", "text": "那温度呢？"}],
    llm_client=client,
)
# 结果: "HAK 180 烫金机的温度怎么调节？"

# 异步版本（用于 async 场景）
from app.utils.query_rewriter import full_question
new_query = await full_question(messages, llm_client)
```

**为什么单独做一个模块，而不是改 step_3_extrcat_info？**

- `step_3_extrcat_info` 的主要任务是提取商品名，改写是附带的
- 它的 prompt 是"提取商品名 + 改写问题"，两件事混在一起，LLM 注意力分散
- `full_question()` 只做一件事：把多轮对话改写为独立完整的问题，效果更好

**测试方式：**

```bash
# Mock 测试（不消耗 API）
.venv\Scripts\python -m tests.test_query_rewriter

# 真实 LLM 测试（消耗 API）
set TEST_REAL_LLM=1
.venv\Scripts\python -m tests.test_query_rewriter
```

### 5.2 集成到 node_item_name_confirm.py

在 `step_3_extrcat_info` 之前调用 `full_question_sync()`，用改写后的问题去做商品名提取。

**为什么用 `full_question_sync` 而不是 `full_question`？**

你的图用 `query_app.invoke()`（同步调用），LangGraph 的同步 `invoke` 不支持 async 节点函数。
所以必须用同步版本 `full_question_sync`。

**原来的做法（第 395-403 行）：**

```python
raw_history = get_recent_messages(session_id, limit=10)
history = _clean_history_for_state(raw_history)
extract_res = step_3_extrcat_info(original_query, history)
rewritten_query = extract_res.get("rewritten_query", original_query)
```

**改为：**

```python
from app.utils.query_rewriter import full_question_sync

raw_history = get_recent_messages(session_id, limit=10)
history = _clean_history_for_state(raw_history)

# ===== 新增：多轮对话改写 =====
# 先用 full_question_sync 把省略/指代补全为完整问题
if len(history) > 1:
    llm_client = get_llm_client()
    standalone_query = full_question_sync(history, llm_client)
else:
    standalone_query = original_query
# ===== 新增结束 =====

# 用改写后的问题做商品名提取（效果更好）
extract_res = step_3_extrcat_info(standalone_query, history)
rewritten_query = extract_res.get("rewritten_query", standalone_query)
```

**注意：** 不需要改 `node_item_name_confirm` 为 `async def`，`full_question_sync` 是同步的。

**改动前后对比：**

```
原来的流程：
  original_query + history → step_3_extrcat_info → item_names + rewritten_query
  问题：rewritten_query 质量不高，因为 prompt 同时做两件事

改后的流程：
  history → full_question_sync → standalone_query（独立完整问题）
  standalone_query + history → step_3_extrcat_info → item_names + rewritten_query
  优点：先改写再提取，两步各自专注一件事
```

### 5.2 记忆排序（对应 RAGFlow 的 `rank_memories_async()`）

**RAGFlow 的做法：** 根据当前目标对检索结果做相关性排序

**你的项目现状：** 已经有 BGE Reranker 做重排序，效果等价

### 5.3 Token 预算的动态调整

**RAGFlow 的做法：** Dialog 层用 95%，Agent 层用 97%

**你的项目可以：** 根据查询复杂度动态调整比例——简单问题多给文档，复杂问题多给历史

---

## 六、关键设计原则总结

| 原则 | RAGFlow 的做法 | 你项目的做法 |
|------|---------------|-------------|
| **Token 级精确计数** | `tiktoken cl100k_base` | 同（新引入） |
| **分层截断** | 先删中间历史 → 再按比例截断 | 同（新引入） |
| **独立 Token 预算** | `kb_prompt` 和 `message_fit_in` 各自预算 | 同（新引入） |
| **97% 阈值** | 各模块统一用 97% 作为上限 | 同（新引入） |
| **滑动窗口** | 按轮次（默认 13 轮） | 按轮次（默认 5 轮） |
| **历史压缩** | LLM 摘要 + 相关性排序 | LLM 摘要（可选） |
| **多轮改写** | `full_question()` 补全指代 | 预留接口 |
