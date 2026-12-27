"""D19 验收脚本：自反思重试环 + 降级熔断 + 组装完整图（M3 里程碑端到端验收）。

覆盖四项核心验收：
    验收 1（离线）：阈值 0.99 强制满额重试 + rewritten/记忆零污染 + hybrid 自反思扩写 + grade 三态轨迹
    验收 2（离线）：both 路线降级矩阵（SQL 成功+文档低分部分降级 / 双败硬拒答 / 缺参协同）
    验收 3（离线）：recursion_limit 安全步数公式 + GraphRecursionError 熔断降级（/api/chat 与 SSE 双覆盖）
    验收 4（在线）：真实 PostgreSQL + Ollama + DeepSeek 跑通五类路由（M3 里程碑）+ 阈值 0.99 真实重试兜底

用法：
    # 默认：跑全套 4 项验收（离线 1~3 + 在线 M3 全链路 4）
    python -m scripts.eval_d19_reflection

    # 仅跑离线验收（验收 1~3，不连数据库、不调 Ollama/DeepSeek）
    python -m scripts.eval_d19_reflection --offline

    # 保留本次在线验收写入 PG 的 checkpoint 记录，便于 psql 排查
    python -m scripts.eval_d19_reflection --keep-db
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx
from langgraph.checkpoint.memory import MemorySaver
from tabulate import tabulate

# 允许直接 `python scripts/eval_d19_reflection.py` 或 `python -m scripts.eval_d19_reflection` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes  # noqa: E402
from app.agent.graph import build_graph  # noqa: E402
from app.api import chat as chat_api  # noqa: E402
from app.api.chat import RECURSION_FALLBACK_ANSWER, initial_state  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import close_pool, init_pool  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.main import create_checkpointer, ensure_windows_selector_event_loop  # noqa: E402
from app.rag.ask import REFUSAL_ANSWER  # noqa: E402


# ---------------------------------------------------------------------------
# 离线 Mock 工具与 PG 测试记录清理
# ---------------------------------------------------------------------------
def _fake_chunk(
    chunk_id: int,
    score: float,
    *,
    doc_name: str = "售后与退货制度.pdf",
    section_path: str = "第二十五条",
    content: str = "第二十五条 A 级客户签收后 30 天内可无理由退货。",
) -> dict:
    """构造标准检索返回片段，便于离线精准控制 score 与来源元数据。"""
    return {
        "id": chunk_id,
        "chunk_id": chunk_id,
        "doc_id": 1,
        "doc_name": doc_name,
        "page_no": 12,
        "section_path": section_path,
        "content": content,
        "score": score,
    }


def _fake_sql_ok() -> dict:
    """构造标准成功的语义层 SQL 返回。"""
    return {
        "ok": True,
        "metric": {"code": "gmv", "name": "销售额", "unit": "元"},
        "sql": "SELECT c.category_name, SUM(i.line_amount) AS gmv FROM nw.orders o LIMIT 5",
        "chart": "bar",
        "columns": ["品类", "销售额"],
        "rows": [
            {"品类": "饮料", "销售额": "12500.50"},
            {"品类": "乳制品", "销售额": "9800.00"},
        ],
        "range": ["2026-11-01", "2026-11-30"],
        "usage": {"token_in": 35, "token_out": 15},
    }


def _make_fake_stream(chunks: list[str], usage: dict | None = None):
    """构造异步生成器版 app.llm.stream Mock，同时记录每次收到的 messages。"""
    calls: list[list[dict]] = []

    async def _stream(messages: list[dict], **_kwargs):
        calls.append(messages)
        for text in chunks:
            yield {"delta": text}
        yield {"usage": usage or {"token_in": 40, "token_out": 20}}

    return _stream, calls


def _parse_sse_events(body: str) -> list[dict]:
    """按空行分帧解析 SSE 响应文本（与 D21 前端分帧协议一致）。"""
    events: list[dict] = []
    normalized = body.replace("\r\n", "\n")
    for frame in normalized.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    events.append(json.loads(payload))
    return events


async def _cleanup_pg_threads(ck_pool, thread_ids: list[str]) -> None:
    """清理在线验收写入 PG 的临时 checkpoint 记录，避免污染开发库。"""
    if ck_pool is None or not thread_ids:
        return
    async with ck_pool.connection() as conn:
        for tid in thread_ids:
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                with contextlib.suppress(Exception):
                    await conn.execute(f"DELETE FROM {tbl} WHERE thread_id = %s", (tid,))


# ---------------------------------------------------------------------------
# 验收 1（离线）：阈值 0.99 满额重试 + 零污染 + hybrid 自反思扩写 + grade 三态
# ---------------------------------------------------------------------------
async def run_check1_reflection_and_isolation() -> list[tuple[str, bool, str]]:
    """验证 D19 核心机制：0.99 满额退避不死循环、rewritten 零污染、LLM 反思扩写与降级、旧结果清空。"""
    results: list[tuple[str, bool, str]] = []

    # 1a. 阈值 0.99 强制满额重试 2 次 -> grade_result="exhausted" + 硬拒答 + rewritten/turns 零污染
    saver = MemorySaver()
    graph = build_graph(checkpointer=saver)
    tid = f"d19-off-1a-{uuid.uuid4()}"
    events_1a: list[dict] = []
    ret_queries_1a: list[str] = []

    async def _ret_1a(q: str, top_k: int = 6):
        ret_queries_1a.append(q)
        return [_fake_chunk(100 + len(ret_queries_1a), 0.85)]  # 正常高分，但仍低于 0.99

    fake_stream_1a, stream_calls_1a = _make_fake_stream(["不该触发生成"])
    with (
        patch.object(settings, "grade_threshold", 0.99),
        patch.object(settings, "expand_strategy", "rule"),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_1a),
        patch("app.llm.stream", side_effect=fake_stream_1a),
    ):
        out_1a = await graph.ainvoke(
            initial_state("退货窗口是多久"),
            config={
                "configurable": {"thread_id": tid, "emit": events_1a.append},
                "recursion_limit": settings.graph_recursion_limit,
            },
        )

    grade_events_1a = [e.get("result") for e in events_1a if e.get("type") == "step" and e.get("name") == "grade"]
    history_1a = out_1a.get("grade_history") or []
    snap_1a = graph.get_state({"configurable": {"thread_id": tid}})
    saved_turns_1a = (snap_1a.values or {}).get("turns") or []

    ok_1a = (
        out_1a.get("retry") == settings.max_retry == 2
        and out_1a.get("grade_result") == "exhausted"
        and grade_events_1a == ["retry", "retry", "exhausted"]
        and [r.get("result") for r in history_1a] == ["retry", "retry", "exhausted"]
        and len(set(ret_queries_1a)) == 3
        and out_1a.get("rewritten") == "退货窗口是多久"  # 规范问句未被扩写污染
        and out_1a.get("retrieval_query") != out_1a.get("rewritten")
        and bool(saved_turns_1a)
        and saved_turns_1a[-1].get("rewritten") == "退货窗口是多久"  # Checkpointer 记忆同样零污染
        and out_1a.get("answer") == REFUSAL_ANSWER
        and out_1a.get("citations") == []
        and len(stream_calls_1a) == 0
        and "grade" in (out_1a.get("timings") or {})
    )
    results.append(
        (
            "1a. 阈值0.99满额重试2次 -> exhausted拒答 + rewritten与Checkpointer记忆零污染",
            ok_1a,
            f"retry={out_1a.get('retry')}, grade_events={grade_events_1a}, "
            f"rewritten={out_1a.get('rewritten')!r}, retrieval_query={out_1a.get('retrieval_query')!r}",
        )
    )

    # 1b. hybrid 策略下第 1 次重试触发 LLM 自反思扩写 -> 二轮达标 + Token 累加 + generate 读干净 rewritten
    graph_no_ck = build_graph(checkpointer=None)
    events_1b: list[dict] = []
    expand_prompts_1b: list[str] = []
    ret_queries_1b: list[str] = []

    async def _chat_1b(prompt: str, system: str = "", **_kwargs):
        if "自反思查询改写器" in system:
            expand_prompts_1b.append(prompt)
            # 故意带中文引号，同步验证清洗逻辑
            return "“无理由退货 退货窗口 退货申请流程”", {"token_in": 28, "token_out": 12}
        return "kb", {"token_in": 10, "token_out": 2}

    async def _ret_1b(q: str, top_k: int = 6):
        ret_queries_1b.append(q)
        if len(ret_queries_1b) == 1:
            return [_fake_chunk(201, 0.15, doc_name="员工手册.pdf", section_path="总则")]
        return [_fake_chunk(202, 0.91, doc_name="售后与退货制度.pdf", section_path="第二十五条")]

    fake_stream_1b, stream_calls_1b = _make_fake_stream(
        ["A 级客户自签收之日起 30 天内可无理由退货[1]。"],
        usage={"token_in": 50, "token_out": 20},
    )
    with (
        patch.object(settings, "expand_strategy", "hybrid"),
        patch.object(settings, "route_strategy", "llm"),
        patch.object(nodes, "chat", side_effect=_chat_1b),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_1b),
        patch("app.llm.stream", side_effect=fake_stream_1b),
    ):
        out_1b = await graph_no_ck.ainvoke(
            initial_state("东西买完不想要了几天能退"),
            config={
                "configurable": {"emit": events_1b.append},
                "recursion_limit": settings.graph_recursion_limit,
            },
        )

    expand_events_1b = [e for e in events_1b if e.get("type") == "step" and e.get("name") == "expand_query"]
    gen_user_prompt = stream_calls_1b[0][1]["content"] if stream_calls_1b else ""
    usage_1b = out_1b.get("usage") or {}
    ok_1b = (
        out_1b.get("retry") == 1
        and out_1b.get("grade_result") == "pass"
        and [r.get("result") for r in (out_1b.get("grade_history") or [])] == ["retry", "pass"]
        and len(expand_prompts_1b) == 1
        and "员工手册.pdf·总则" in expand_prompts_1b[0]  # 反思 Prompt 拿到了上轮偏题来源诊断
        and len(expand_events_1b) == 1
        and expand_events_1b[0].get("source") == "llm"
        and ret_queries_1b == ["东西买完不想要了几天能退", "无理由退货 退货窗口 退货申请流程"]
        and out_1b.get("rewritten") == "东西买完不想要了几天能退"
        and "【用户问题】\n东西买完不想要了几天能退" in gen_user_prompt  # generate 读的是干净问句
        and usage_1b.get("token_in") == 10 + 28 + 50
        and usage_1b.get("token_out") == 2 + 12 + 20
        and len(out_1b.get("citations") or []) == 1
        and out_1b["citations"][0].get("chunk_id") == 202  # 第 1 轮低分片段 201 已被彻底清空
    )
    results.append(
        (
            "1b. hybrid LLM自反思扩写 -> 二轮达标 + 清空旧低分片段 + 累加Token + 生成不污染",
            ok_1b,
            f"queries={ret_queries_1b}, expand_src={expand_events_1b[0].get('source') if expand_events_1b else None}, "
            f"usage={usage_1b}",
        )
    )

    # 1c. 自反思 LLM 异常 / 输出重复脏词 -> 自动安全回退规则扩写（fallback），绝不崩溃或空转
    events_1c_err: list[dict] = []
    events_1c_dup: list[dict] = []

    async def _chat_raise(*_args, **_kwargs):
        raise RuntimeError("模拟 DeepSeek 暂时超时")

    async def _chat_repeat(*_args, **_kwargs):
        # 故意原样复读原问题，测试重复检测是否触发 fallback
        return "退货窗口是多久", {"token_in": 10, "token_out": 5}

    base_state_1c = {
        **initial_state("退货窗口是多久"),
        "rewritten": "退货窗口是多久",
        "retrieval_query": "退货窗口是多久",
        "retry": 1,
        "grade_history": [{"attempt": 0, "query": "退货窗口是多久", "top_score": 0.12, "result": "retry"}],
    }
    with patch.object(settings, "expand_strategy", "hybrid"):
        with patch.object(nodes, "chat", side_effect=_chat_raise):
            delta_err = await nodes.expand_query(base_state_1c, {"configurable": {"emit": events_1c_err.append}})
        with patch.object(nodes, "chat", side_effect=_chat_repeat):
            delta_dup = await nodes.expand_query(base_state_1c, {"configurable": {"emit": events_1c_dup.append}})

    ok_1c = (
        "rewritten" not in delta_err
        and "依据 标准 口径 规定" in delta_err.get("retrieval_query", "")
        and events_1c_err[0].get("source") == "fallback"
        and "rewritten" not in delta_dup
        and "依据 标准 口径 规定" in delta_dup.get("retrieval_query", "")
        and events_1c_dup[0].get("source") == "fallback"
    )
    results.append(
        (
            "1c. 自反思LLM异常与复读脏输出均安全回退规则扩写（source=fallback）",
            ok_1c,
            f"异常回退={delta_err.get('retrieval_query')!r}, 复读回退={delta_dup.get('retrieval_query')!r}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 2（离线）：both 路线降级矩阵（部分降级 / 双败硬拒答 / 缺参协同）
# ---------------------------------------------------------------------------
async def run_check2_both_degradation() -> list[tuple[str, bool, str]]:
    """验证 both 路线在检索失败与 SQL 异常组合场景下的三重兜底行为。"""
    results: list[tuple[str, bool, str]] = []
    graph = build_graph(checkpointer=None)

    async def _chat_both(_prompt: str, **_kwargs):
        return "both", {"token_in": 8, "token_out": 2}

    # 2a. 部分降级：SQL 成功 + 文档满额重试仍低分 -> 丢弃垃圾 citations + 注入降级约束 + 剔除幻觉 [1]
    sql_calls_2a = 0
    events_2a: list[dict] = []

    async def _sql_ok_2a(_q: str):
        nonlocal sql_calls_2a
        sql_calls_2a += 1
        return _fake_sql_ok()

    async def _ret_low_2a(_q: str, top_k: int = 6):
        return [_fake_chunk(301, 0.11, content="无关低分噪音片段")]

    # 模型故意在回答里编造一个越界编号 [1]，验证 verify 在 citations=[] 时将其清干净
    fake_stream_2a, stream_calls_2a = _make_fake_stream(
        ["2026年11月饮料销售额为 12500.50 元[1]；知识库中未查到对应制度标准。"]
    )
    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(settings, "expand_strategy", "rule"),
        patch.object(nodes, "chat", side_effect=_chat_both),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_low_2a),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_ok_2a),
        patch("app.llm.stream", side_effect=fake_stream_2a),
    ):
        out_2a = await graph.ainvoke(
            initial_state("按未建档标准看上月饮料销售额是否达标"),
            config={
                "configurable": {"emit": events_2a.append},
                "recursion_limit": settings.graph_recursion_limit,
            },
        )

    prompt_2a = stream_calls_2a[0][1]["content"] if stream_calls_2a else ""
    degrade_events_2a = [e for e in events_2a if e.get("type") == "step" and e.get("name") == "degrade"]
    ok_2a = (
        out_2a.get("route") == "both"
        and out_2a.get("retry") == 2
        and out_2a.get("grade_result") == "exhausted"
        and out_2a.get("kb_degraded") is True
        and sql_calls_2a == 1  # SQL 仅查 1 次并在重试中复用
        and len(degrade_events_2a) == 1
        and "无关低分噪音片段" not in prompt_2a
        and "知识库经多次检索仍未命中" in prompt_2a
        and out_2a.get("citations") == []
        and "[1]" not in (out_2a.get("answer") or "")  # 幻觉编号 [1] 已被 verify 清干净
        and "12500.50" in (out_2a.get("answer") or "")
    )
    results.append(
        (
            "2a. both 部分降级（SQL成功+文档低分）：丢弃低分引用、复用SQL并清除幻觉[1]",
            ok_2a,
            f"retry={out_2a.get('retry')}, sql_calls={sql_calls_2a}, kb_degraded={out_2a.get('kb_degraded')}, "
            f"answer={out_2a.get('answer')!r}",
        )
    )

    # 2b. 双败硬拒答：SQL 失败 + 文档满额重试仍低分 -> 短路硬拒答，0 次生成模型调用
    async def _sql_fail_2b(_q: str):
        return {"ok": False, "error": "未找到匹配指标", "usage": {"token_in": 15, "token_out": 5}}

    fake_stream_2b, stream_calls_2b = _make_fake_stream(["不应调用生成"])
    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(settings, "expand_strategy", "rule"),
        patch.object(nodes, "chat", side_effect=_chat_both),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_low_2a),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_fail_2b),
        patch("app.llm.stream", side_effect=fake_stream_2b),
    ):
        out_2b = await graph.ainvoke(
            initial_state("按火星审批标准查毛利率超标订单"),
            config={"recursion_limit": settings.graph_recursion_limit},
        )

    ok_2b = (
        out_2b.get("retry") == 2
        and out_2b.get("grade_result") == "exhausted"
        and out_2b.get("kb_degraded") is True
        and out_2b.get("answer") == REFUSAL_ANSWER
        and out_2b.get("citations") == []
        and len(stream_calls_2b) == 0
    )
    results.append(
        (
            "2b. both 双败硬拒答（SQL失败+文档低分）：不进LLM直接拒答防幻觉",
            ok_2b,
            f"retry={out_2b.get('retry')}, llm.stream={len(stream_calls_2b)}次, answer={out_2b.get('answer')!r}",
        )
    )

    # 2c. 协同场景：文档达标 + SQL 缺参追问 -> 保留制度引用并在 Prompt 附带追问提示
    async def _ret_ok_2c(_q: str, top_k: int = 6):
        return [_fake_chunk(302, 0.90, content="折扣超过 15% 需销售总监审批。")]

    async def _sql_clarify_2c(_q: str):
        return {
            "ok": False,
            "need_clarify": True,
            "missing": ["date"],
            "clarify_question": "请问您想查询「销售额」哪段时间的数据？",
            "usage": {"token_in": 15, "token_out": 5},
        }

    fake_stream_2c, stream_calls_2c = _make_fake_stream(
        ["折扣超过 15% 需总监审批[1]。请问您想查询哪段时间的订单数据？"]
    )
    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(nodes, "chat", side_effect=_chat_both),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_ok_2c),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_clarify_2c),
        patch("app.llm.stream", side_effect=fake_stream_2c),
    ):
        out_2c = await graph.ainvoke(
            initial_state("按折扣标准看需要总监审批的销售额是多少"),
            config={"recursion_limit": settings.graph_recursion_limit},
        )

    prompt_2c = stream_calls_2c[0][1]["content"] if stream_calls_2c else ""
    ok_2c = (
        out_2c.get("grade_result") == "pass"
        and out_2c.get("kb_degraded") is False
        and len(out_2c.get("citations") or []) == 1
        and "请问您想查询「销售额」哪段时间的数据？" in prompt_2c
    )
    results.append(
        (
            "2c. both 文档达标+SQL缺参协同：保留制度引用并向生成层透传追问",
            ok_2c,
            f"citations={len(out_2c.get('citations') or [])}, kb_degraded={out_2c.get('kb_degraded')}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 3（离线）：recursion_limit 安全公式 + GraphRecursionError API 熔断降级
# ---------------------------------------------------------------------------
async def run_check3_recursion_guard_and_api() -> list[tuple[str, bool, str]]:
    """验证递归上限配置化、安全步数公式以及 /api/chat 与 /api/chat/stream 的熔断降级与字段透出。"""
    results: list[tuple[str, bool, str]] = []

    # 3a. min_safe_recursion_limit 安全步数公式校验
    with patch.object(settings, "max_retry", 2):
        lim_2 = settings.min_safe_recursion_limit
    with patch.object(settings, "max_retry", 3):
        lim_3 = settings.min_safe_recursion_limit
    with patch.object(settings, "max_retry", 0):
        lim_0 = settings.min_safe_recursion_limit
    ok_3a = (lim_0, lim_2, lim_3) == (12, 20, 24) and settings.graph_recursion_limit >= lim_2
    results.append(
        (
            "3a. min_safe_recursion_limit 公式（8 + 4*max_retry + 4）与默认配置匹配",
            ok_3a,
            f"retry=0/2/3 -> {lim_0}/{lim_2}/{lim_3}, 当前 graph_recursion_limit={settings.graph_recursion_limit}",
        )
    )

    # 准备离线 FastAPI 测试环境（不连真实数据库）
    saver = MemorySaver()
    fastapi_app.state.checkpointer = saver
    fastapi_app.state.graph = build_graph(checkpointer=saver)

    async def _fake_ensure_session(sid: str | None, _title: str) -> str:
        return sid or str(uuid.uuid4())

    async def _fake_load_fallback(_graph, _sid: str) -> str:
        return ""

    async def _fake_save(*_args, **_kwargs) -> None:
        return None

    async def _ret_always_low(_q: str, top_k: int = 6):
        return [_fake_chunk(401, 0.20)]

    transport = httpx.ASGITransport(app=fastapi_app)
    with (
        patch.object(chat_api, "_ensure_session", side_effect=_fake_ensure_session),
        patch.object(chat_api, "_load_fallback_history", side_effect=_fake_load_fallback),
        patch.object(chat_api, "_save", side_effect=_fake_save),
        patch.object(settings, "expand_strategy", "rule"),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_always_low),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 3b. 故意压低 graph_recursion_limit=12（装不下 kb 满额 15 步），验证 POST /api/chat 优雅降级不 500
            with (
                patch.object(settings, "graph_recursion_limit", 12),
                patch.object(settings, "grade_threshold", 0.99),
            ):
                r_once = await client.post("/api/chat", json={"question": "退货窗口是多久"})
                d_once = r_once.json()

            ok_3b = (
                r_once.status_code == 200
                and d_once.get("degraded") is True
                and d_once.get("error") == "recursion_limit_exceeded"
                and d_once.get("answer") == RECURSION_FALLBACK_ANSWER
                and "Recursion limit" not in (d_once.get("answer") or "")
            )
            results.append(
                (
                    "3b. recursion_limit=12 触发熔断 -> POST /api/chat 降级返回200不500",
                    ok_3b,
                    f"status={r_once.status_code}, degraded={d_once.get('degraded')}, error={d_once.get('error')}",
                )
            )

            # 3c. 同样的熔断条件下，验证 POST /api/chat/stream SSE 优雅推送兜底事件，不泄内部异常
            with (
                patch.object(settings, "graph_recursion_limit", 12),
                patch.object(settings, "grade_threshold", 0.99),
            ):
                r_sse = await client.post("/api/chat/stream", json={"question": "退货窗口是多久"})
                sse_events = _parse_sse_events(r_sse.text)

            rec_steps = [e for e in sse_events if e.get("type") == "step" and e.get("name") == "recursion_limit"]
            rec_tokens = "".join(e.get("text", "") for e in sse_events if e.get("type") == "token")
            done_events = [e for e in sse_events if e.get("type") == "done"]
            ok_3c = (
                r_sse.status_code == 200
                and len(rec_steps) == 1
                and rec_steps[0].get("limit") == 12
                and rec_tokens == RECURSION_FALLBACK_ANSWER
                and len(done_events) == 1
                and done_events[0].get("degraded") is True
                and done_events[0].get("error") == "recursion_limit_exceeded"
            )
            results.append(
                (
                    "3c. recursion_limit=12 触发熔断 -> POST /api/chat/stream SSE 优雅降级",
                    ok_3c,
                    f"status={r_sse.status_code}, rec_step={bool(rec_steps)}, done_error={done_events[0].get('error') if done_events else None}",
                )
            )

            # 3d. 正常 graph_recursion_limit=20 + 阈值0.99 -> 跑完2次重试（15步），接口完整透出观测字段
            with (
                patch.object(settings, "graph_recursion_limit", 20),
                patch.object(settings, "grade_threshold", 0.99),
            ):
                r_ok = await client.post("/api/chat", json={"question": "退货窗口是多久"})
                d_ok = r_ok.json()

            ok_3d = (
                r_ok.status_code == 200
                and d_ok.get("retry") == 2
                and d_ok.get("grade_result") == "exhausted"
                and len(d_ok.get("grade_history") or []) == 3
                and d_ok.get("answer") == REFUSAL_ANSWER
                and len(d_ok.get("trace") or []) == 15
            )
            results.append(
                (
                    "3d. 默认recursion_limit=20 跑通满额重试（15步）并透出retry与grade_history",
                    ok_3d,
                    f"retry={d_ok.get('retry')}, grade_result={d_ok.get('grade_result')}, "
                    f"steps={len(d_ok.get('trace') or [])}, history={len(d_ok.get('grade_history') or [])}轮",
                )
            )

    return results


# ---------------------------------------------------------------------------
# 验收 4（在线）：真实 PostgreSQL + Ollama + DeepSeek · M3 里程碑全链路验收
# ---------------------------------------------------------------------------
async def run_check4_online_m3(
    keep_db: bool = False,
) -> tuple[list[tuple[str, bool, str]], list[dict], list[dict]]:
    """真实环境端到端验收：五类问题自动分流（kb/sql/both/direct/unanswerable）+ D19 阈值0.99 真实重试环。"""
    results: list[tuple[str, bool, str]] = []
    m3_rows: list[dict] = []
    retry_trace_rows: list[dict] = []
    created_threads: list[str] = []

    await init_pool()
    saver, ck_pool = await create_checkpointer()
    graph = build_graph(checkpointer=saver)

    async def _invoke_live(label: str, question: str) -> tuple[dict, int]:
        tid = f"d19-eval-live-{uuid.uuid4()}"
        created_threads.append(tid)
        t0 = time.perf_counter()
        out = await graph.ainvoke(
            initial_state(question),
            config={
                "configurable": {"thread_id": tid},
                "recursion_limit": settings.graph_recursion_limit,
            },
        )
        ms = int((time.perf_counter() - t0) * 1000)
        m3_rows.append(
            {
                "场景": label,
                "路由": f"{out.get('route')}({out.get('route_source')})",
                "重试": out.get("retry", 0),
                "质检": out.get("grade_result") or "-",
                "引用数": len(out.get("citations") or []),
                "步数": len(out.get("trace") or []),
                "耗时ms": ms,
                "回答摘要": (out.get("answer") or "").replace("\n", " ")[:42],
            }
        )
        return out, ms

    try:
        # 4a. kb 制度问答
        out_kb, _ = await _invoke_live("4a. KB制度", "A 级客户的无理由退货窗口是多少天？")
        ok_4a = (
            out_kb.get("route") == "kb"
            and out_kb.get("grade_result") == "pass"
            and "30" in (out_kb.get("answer") or "")
            and len(out_kb.get("citations") or []) > 0
        )
        results.append(
            (
                "4a. [M3·KB] 制度问答准确命中并带引用溯源",
                ok_4a,
                f"route={out_kb.get('route')}, retry={out_kb.get('retry')}, citations={len(out_kb.get('citations') or [])}",
            )
        )

        # 4b. sql 经营数据查询
        out_sql, _ = await _invoke_live("4b. SQL查库", "上个月销售额最高的 5 个品类")
        sql_res_4b = out_sql.get("sql_result") or {}
        ok_4b = (
            out_sql.get("route") == "sql"
            and bool(sql_res_4b.get("ok"))
            and len(sql_res_4b.get("rows") or []) > 0
        )
        results.append(
            (
                "4b. [M3·SQL] 自然语言编译安全SQL并查出真实业务Top5",
                ok_4b,
                f"route={out_sql.get('route')}, rows={len(sql_res_4b.get('rows') or [])}, range={sql_res_4b.get('range')}",
            )
        )

        # 4c. both 制度标准 + 业务数据双路对照（选用 qa.jsonl #34，语义层已支持 discount_rate 按区域聚合）
        out_both, _ = await _invoke_live("4c. BOTH对照", "各区域的折扣率分别是多少，有没有超过审批阈值？")
        sql_res_4c = out_both.get("sql_result") or {}
        ans_4c = out_both.get("answer") or ""
        ok_4c = (
            out_both.get("route") == "both"
            and len(out_both.get("citations") or []) > 0
            and bool(sql_res_4c.get("ok"))
            and len(sql_res_4c.get("rows") or []) > 0
            and ("%" in ans_4c or "15" in ans_4c or "5" in ans_4c)
        )
        results.append(
            (
                "4c. [M3·BOTH] 制度阈值与数据库实际区域数据双路对照回答",
                ok_4c,
                f"route={out_both.get('route')}, sql_ok={sql_res_4c.get('ok')}, "
                f"rows={len(sql_res_4c.get('rows') or [])}, citations={len(out_both.get('citations') or [])}",
            )
        )

        # 4d. direct 纯闲聊短路
        out_direct, _ = await _invoke_live("4d. DIRECT闲聊", "你好，请问你能帮我做什么？")
        ok_4d = (
            out_direct.get("route") == "direct"
            and out_direct.get("retry") == 0
            and out_direct.get("trace") == ["rewrite", "route_node", "generate", "verify"]
        )
        results.append(
            (
                "4d. [M3·DIRECT] 纯闲聊零检索快速短路",
                ok_4d,
                f"route={out_direct.get('route')}, trace={out_direct.get('trace')}",
            )
        )

        # 4e. unanswerable 超纲题拒答防幻觉
        out_unans, _ = await _invoke_live("4e. 超纲拒答", "公司明年的开店计划是什么？")
        ans_4e = out_unans.get("answer") or ""
        ok_4e = "未找到" in ans_4e and len(out_unans.get("citations") or []) == 0
        results.append(
            (
                "4e. [M3·拒答] 知识库未覆盖问题稳定拒答、无幻觉引用",
                ok_4e,
                f"route={out_unans.get('route')}, retry={out_unans.get('retry')}, grade={out_unans.get('grade_result')}, answer={ans_4e[:32]!r}",
            )
        )

        # 4f. D19 计划硬性验收：人为拉高阈值迫使真实检索走满 2 次自反思重试后兜底拒答、无死循环
        # 工程细节：LLM-as-Reranker 输出离散分（0..10 ÷ 10），完全匹配片段会得满分 1.0000 >= 0.99；
        # 因此 llm 精排模式下用 1.01 严格压过满分，bge/none 连续打分模式下用 0.99。
        force_threshold = 1.01 if settings.rerank_backend == "llm" else 0.99
        with patch.object(settings, "grade_threshold", force_threshold):
            out_099, _ = await _invoke_live(f"4f. D19阈值{force_threshold}", "退货申请超过规定窗口期还能受理吗？")

        # 同时展示 4e（真实超纲题）与 4f（人为高阈值题）的自反思轨迹
        for tag, out_item in [("4e·超纲题", out_unans), (f"4f·高阈值({force_threshold})", out_099)]:
            for rec in out_item.get("grade_history") or []:
                retry_trace_rows.append(
                    {
                        "用例": tag,
                        "检索轮次": f"第 {int(rec.get('attempt', 0)) + 1} 轮",
                        "检索词(retrieval_query)": str(rec.get("query") or "")[:40],
                        "最高分": f"{float(rec.get('top_score', 0.0)):.4f}",
                        "阈值": f"{float(rec.get('threshold', force_threshold)):.2f}",
                        "质检结论": rec.get("result"),
                        "头部来源": " / ".join(rec.get("top_sources") or [])[:30] or "-",
                    }
                )

        hist_099 = out_099.get("grade_history") or []
        ok_4f = (
            out_099.get("route") == "kb"
            and out_099.get("retry") == settings.max_retry == 2
            and out_099.get("grade_result") == "exhausted"
            and len(hist_099) == 3
            and out_099.get("rewritten") == "退货申请超过规定窗口期还能受理吗？"
            and out_099.get("answer") == REFUSAL_ANSWER
            and out_099.get("citations") == []
        )
        results.append(
            (
                f"4f. [D19验收] 阈值{force_threshold}真实重试2次(LLM反思+规则)后兜底拒答、无死循环且rewritten零污染",
                ok_4f,
                f"retry={out_099.get('retry')}/2, grade={out_099.get('grade_result')}, "
                f"steps={len(out_099.get('trace') or [])}, rewritten_clean={out_099.get('rewritten') == '退货申请超过规定窗口期还能受理吗？'}",
            )
        )
    finally:
        if not keep_db:
            await _cleanup_pg_threads(ck_pool, created_threads)
        if ck_pool is not None:
            with contextlib.suppress(Exception):
                await ck_pool.close()
        await close_pool()

    return results, m3_rows, retry_trace_rows


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
async def main() -> None:
    parser = argparse.ArgumentParser(description="D19 自反思重试环与 M3 完整图验收脚本")
    parser.add_argument("--offline", action="store_true", help="仅跑离线验收（验收 1~3，不连 PG/Ollama/DeepSeek）")
    parser.add_argument("--keep-db", action="store_true", help="保留在线验收写入 PG 的临时 checkpoint 记录")
    args = parser.parse_args()

    print("=" * 98)
    print("D19 自反思重试环 + 降级熔断 + 组装完整图（M3 里程碑）验收测试")
    print("=" * 98)

    c1 = await run_check1_reflection_and_isolation()
    c2 = await run_check2_both_degradation()
    c3 = await run_check3_recursion_guard_and_api()

    sections: list[tuple[str, list[tuple[str, bool, str]]]] = [
        ("【验收 1 · 阈值0.99重试、rewritten零污染、hybrid自反思扩写与grade三态（离线）】", c1),
        ("【验收 2 · both 路线降级矩阵：部分降级 / 双败硬拒答 / 缺参协同（离线）】", c2),
        ("【验收 3 · recursion_limit 配置化与 GraphRecursionError 熔断降级（离线）】", c3),
    ]

    c4: list[tuple[str, bool, str]] = []
    m3_rows: list[dict] = []
    retry_trace_rows: list[dict] = []

    if not args.offline:
        c4, m3_rows, retry_trace_rows = await run_check4_online_m3(keep_db=args.keep_db)
        sections.append(("【验收 4 · 真实 PostgreSQL + Ollama + DeepSeek · M3 里程碑与阈值0.99实测（在线）】", c4))

    for title, rows in sections:
        print(f"\n{title}")
        print(
            tabulate(
                [{"检查项": name, "状态": "PASS" if ok else "FAIL", "详情": detail} for name, ok, detail in rows],
                headers="keys",
                tablefmt="github",
            )
        )

    if m3_rows:
        print("\n【M3 里程碑 · 五类问题 + D19 阈值0.99 实测总览】")
        print(tabulate(m3_rows, headers="keys", tablefmt="github"))

    if retry_trace_rows:
        print("\n【D19 阈值 0.99 真实 3 轮检索与自反思扩写轨迹（grade_history）】")
        print(tabulate(retry_trace_rows, headers="keys", tablefmt="github"))

    summary = [
        (f"验收 1：自反思重试、零污染与三态判定（{sum(ok for _, ok, _ in c1)}/{len(c1)}）", all(ok for _, ok, _ in c1)),
        (f"验收 2：both 路线降级矩阵（{sum(ok for _, ok, _ in c2)}/{len(c2)}）", all(ok for _, ok, _ in c2)),
        (f"验收 3：recursion_limit 熔断与接口观测（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", all(ok for _, ok, _ in c3)),
    ]
    if not args.offline:
        summary.append(
            (f"验收 4：M3 里程碑在线端到端 + 阈值0.99实测（{sum(ok for _, ok, _ in c4)}/{len(c4)}）", all(ok for _, ok, _ in c4))
        )

    print("\n" + "=" * 98)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 98)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    # Windows 下运行 psycopg 3 异步连接池必须提前切换为 SelectorEventLoop
    ensure_windows_selector_event_loop()
    asyncio.run(main())
