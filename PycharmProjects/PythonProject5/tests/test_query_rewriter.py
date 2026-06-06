"""
多轮对话改写模块测试

运行方式：
    cd 项目根目录
    .venv\Scripts\python -m tests.test_query_rewriter

本测试使用 Mock LLM 验证改写逻辑，不消耗真实 API 调用。
如果要测试真实 LLM 效果，运行 test_with_real_llm()。
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.utils.query_rewriter import full_question, full_question_sync, _format_conversation, _build_rewrite_prompt


# ============================================================
# Mock LLM：模拟 LLM 返回改写结果
# ============================================================

class MockResponse:
    def __init__(self, content):
        self.content = content


class MockLLM:
    """模拟 LLM 客户端，同时支持同步和异步调用"""

    def __init__(self, response_text):
        self._response = response_text
        self.last_prompt = None  # 记录最后一次调用的 prompt，方便调试

    def invoke(self, prompt):
        """同步调用（LangGraph invoke 使用）"""
        self.last_prompt = prompt
        return MockResponse(self._response)

    async def ainvoke(self, prompt):
        """异步调用"""
        self.last_prompt = prompt
        return MockResponse(self._response)


# ============================================================
# 辅助函数
# ============================================================

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    icon = "+" if condition else "x"
    print(f"  [{icon}] {name}" + (f"  ({detail})" if detail else ""))
    return condition


# ============================================================
# 测试 1：对话格式化
# ============================================================

def test_format_conversation():
    section("测试 1：对话格式化 (_format_conversation)")

    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "HAK 180 的操作步骤是..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    result = _format_conversation(messages, "role", "text")
    print(f"  格式化结果:\n    " + result.replace("\n", "\n    "))

    check("包含用户消息", "用户: HAK 180 怎么用？" in result)
    check("包含助手消息", "助手: HAK 180 的操作步骤是..." in result)
    check("包含最新问题", "用户: 那温度呢？" in result)

    # 空消息
    result2 = _format_conversation([], "role", "text")
    check("空消息返回空字符串", result2 == "")

    # 只有用户消息
    result3 = _format_conversation(
        [{"role": "user", "text": "你好"}], "role", "text"
    )
    check("单条消息", result3 == "用户: 你好")


# ============================================================
# 测试 2：Prompt 构造
# ============================================================

def test_build_prompt():
    section("测试 2：Prompt 构造 (_build_rewrite_prompt)")

    prompt = _build_rewrite_prompt(
        conversation="用户: HAK 180 怎么用？\n助手: 操作步骤...\n用户: 那温度呢？",
        last_query="那温度呢？",
    )

    check("包含对话历史", "HAK 180 怎么用" in prompt)
    check("包含最新问题", "那温度呢" in prompt)
    check("包含改写规则", "代词" in prompt)
    check("包含示例", "示例" in prompt)
    print(f"  Prompt 长度: {len(prompt)} 字符")


# ============================================================
# 测试 3：单轮对话不需要改写
# ============================================================

async def test_single_turn():
    section("测试 3：单轮对话（不需要改写）")

    messages = [{"role": "user", "text": "HAK 180 怎么用？"}]
    llm = MockLLM("不应该被调用")

    result = await full_question(messages, llm, role_key="role", text_key="text")

    check("单轮直接返回原文", result == "HAK 180 怎么用？")
    check("未调用 LLM", llm.last_prompt is None)


# ============================================================
# 测试 4：多轮对话改写（核心场景）
# ============================================================

async def test_multi_turn():
    section("测试 4：多轮对话改写（核心场景）")

    # 场景 1：代词指代
    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "HAK 180 烫金机的操作步骤是：首先打开电源..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    llm = MockLLM("HAK 180 烫金机的温度怎么调节？")
    result = await full_question(messages, llm)
    check("代词指代改写", result == "HAK 180 烫金机的温度怎么调节？",
          f"'那温度呢？' -> '{result}'")

    # 场景 2：省略主语
    messages = [
        {"role": "user", "text": "你们有哪些烫金机？"},
        {"role": "assistant", "text": "我们有 HAK 180、HAK 200、HAK 300"},
        {"role": "user", "text": "第二个怎么操作？"},
    ]
    llm = MockLLM("HAK 200 烫金机怎么操作？")
    result = await full_question(messages, llm)
    check("省略主语改写", result == "HAK 200 烫金机怎么操作？",
          f"'第二个怎么操作？' -> '{result}'")

    # 场景 3：它/这个 指代
    messages = [
        {"role": "user", "text": "华为 P60 和 iPhone 15 哪个好？"},
        {"role": "assistant", "text": "两款手机各有优势..."},
        {"role": "user", "text": "它的价格是多少？"},
    ]
    llm = MockLLM("华为 P60 的价格是多少？")
    result = await full_question(messages, llm)
    check("它/这个 指代改写", "华为 P60" in result,
          f"'它的价格是多少？' -> '{result}'")

    # 场景 4：3 轮以上对话
    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "操作步骤..."},
        {"role": "user", "text": "温度怎么调？"},
        {"role": "assistant", "text": "温度面板在右侧..."},
        {"role": "user", "text": "压力呢？"},
    ]
    llm = MockLLM("HAK 180 烫金机的压力怎么调节？")
    result = await full_question(messages, llm)
    check("3 轮以上改写", "HAK 180" in result and "压力" in result,
          f"'压力呢？' -> '{result}'")


# ============================================================
# 测试 5：LLM 异常降级
# ============================================================

async def test_error_fallback():
    section("测试 5：LLM 异常降级")

    class ErrorLLM:
        async def ainvoke(self, prompt):
            raise Exception("API 超时")

    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "操作步骤..."},
        {"role": "user", "text": "那温度呢？"},
    ]

    result = await full_question(messages, ErrorLLM())
    check("异常时降级为原始问题", result == "那温度呢？",
          f"降级结果: '{result}'")


# ============================================================
# 测试 6：LLM 返回异常内容
# ============================================================

async def test_bad_response():
    section("测试 6：LLM 返回异常内容")

    # 返回 **ERROR**
    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "操作步骤..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    llm = MockLLM("**ERROR** 上下文超限")
    result = await full_question(messages, llm)
    check("返回 **ERROR** 时降级", result == "那温度呢？")

    # 返回空字符串
    llm = MockLLM("")
    result = await full_question(messages, llm)
    check("返回空字符串时降级", result == "那温度呢？")

    # 返回带 <think> 标签的内容
    llm = MockLLM("<think>用户在问温度...</think> HAK 180 的温度怎么调？")
    result = await full_question(messages, llm)
    check("去掉 <think> 标签", "<think>" not in result and "HAK 180" in result,
          f"结果: '{result}'")


# ============================================================
# 测试 6b：同步版本（LangGraph invoke 使用）
# ============================================================

def test_sync_version():
    section("测试 6b：同步版本 full_question_sync（LangGraph 使用）")

    # 场景 1：代词指改
    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "HAK 180 烫金机的操作步骤是：首先打开电源..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    llm = MockLLM("HAK 180 烫金机的温度怎么调节？")
    result = full_question_sync(messages, llm)
    check("同步改写结果正确", result == "HAK 180 烫金机的温度怎么调节？",
          f"'那温度呢？' -> '{result}'")

    # 场景 2：单轮不改写
    messages = [{"role": "user", "text": "HAK 180 怎么用？"}]
    llm = MockLLM("不应该被调用")
    result = full_question_sync(messages, llm)
    check("单轮直接返回", result == "HAK 180 怎么用？")

    # 场景 3：异常降级
    class ErrorLLM:
        def invoke(self, prompt):
            raise Exception("API 超时")

    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "操作步骤..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    result = full_question_sync(messages, ErrorLLM())
    check("同步异常降级", result == "那温度呢？")


# ============================================================
# 测试 7：Prompt 内容检查（真实调用前的预览）
# ============================================================

def test_prompt_preview():
    section("测试 7：Prompt 内容预览（不调用 LLM）")

    messages = [
        {"role": "user", "text": "HAK 180 怎么用？"},
        {"role": "assistant", "text": "HAK 180 的操作步骤是：1. 打开电源 2. 设置温度..."},
        {"role": "user", "text": "那温度呢？"},
    ]
    conversation = _format_conversation(messages, "role", "text")
    prompt = _build_rewrite_prompt(conversation, "那温度呢？")

    print(f"\n  --- 完整 Prompt 预览 ---")
    for i, line in enumerate(prompt.split("\n")):
        print(f"  {i+1:3d} | {line}")
    print(f"  --- 预览结束 ---\n")

    check("Prompt 包含对话历史", "HAK 180 怎么用" in prompt)
    check("Prompt 包含改写规则", "代词" in prompt)
    check("Prompt 包含示例", "HAK 200" in prompt)


# ============================================================
# 测试 8：真实 LLM 调用（可选，需要 API 配置）
# ============================================================

async def test_with_real_llm():
    """
    真实 LLM 测试。默认跳过，设置环境变量 TEST_REAL_LLM=1 才运行。

    运行方式：
        set TEST_REAL_LLM=1
        .venv\Scripts\python -m tests.test_query_rewriter
    """
    section("测试 8：真实 LLM 调用")

    if os.getenv("TEST_REAL_LLM") != "1":
        print("  [SKIP] 跳过真实 LLM 测试（设置 TEST_REAL_LLM=1 可启用）")
        return

    try:
        from app.lm.lm_utils import get_llm_client
        llm = get_llm_client()

        messages = [
            {"role": "user", "text": "HAK 180 烫金机怎么用？"},
            {"role": "assistant", "text": "HAK 180 烫金机的使用方法：首先接通电源，然后打开控制面板，设置温度到150度，等待预热完成后即可开始烫金操作。"},
            {"role": "user", "text": "那温度怎么调高一点？"},
        ]

        result = await full_question(messages, llm)
        print(f"  输入: '那温度怎么调高一点？'")
        print(f"  输出: '{result}'")
        check("真实 LLM 改写结果合理", "HAK" in result or "温度" in result,
              f"结果: '{result}'")

        # 第二个测试
        messages = [
            {"role": "user", "text": "你们有哪些型号的烫金机？"},
            {"role": "assistant", "text": "我们有 HAK-180 小型烫金机、HAK-200 中型烫金机、HAK-300 大型烫金机三款产品。"},
            {"role": "user", "text": "最大的那个多少钱？"},
        ]

        result = await full_question(messages, llm)
        print(f"  输入: '最大的那个多少钱？'")
        print(f"  输出: '{result}'")
        check("真实 LLM 能识别 '最大的那个'", "HAK" in result or "300" in result,
              f"结果: '{result}'")

    except Exception as e:
        print(f"  [ERROR] 真实 LLM 测试失败: {e}")
        print(f"  请检查 .env 中的 API 配置是否正确")


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  多轮对话改写模块测试")
    print("  对应 RAGFlow 的 full_question()")
    print("=" * 60)

    # 同步测试
    test_format_conversation()
    test_build_prompt()
    test_prompt_preview()
    test_sync_version()  # 同步版本测试（LangGraph 使用）

    # 异步测试
    asyncio.run(test_single_turn())
    asyncio.run(test_multi_turn())
    asyncio.run(test_error_fallback())
    asyncio.run(test_bad_response())
    asyncio.run(test_with_real_llm())

    section("测试完成")
    print("  检查上方是否有 [x] 标记的失败项")
    print("  如果全是 [+]，说明改写模块工作正常！")
    print()
