"""D18 验收脚本：checkpointer 会话记忆（AsyncPostgresSaver）+ 滑动窗口 + 多轮指代消解改写。

用法：
    # 默认：跑全套 4 项验收（离线 1~2 + 真实 PostgreSQL 验收 3 + 真实 PG+DeepSeek 端到端多轮验收 4）
    python -m scripts.eval_d18_memory

    # 仅跑离线验收（验收 1~2，不连数据库、不消耗 DeepSeek Token）
    python -m scripts.eval_d18_memory --offline

    # 跑离线 + 真实 PostgreSQL Checkpointer 与接口闭环（验收 1~3，不消耗 DeepSeek Token）
    python -m scripts.eval_d18_memory --no-llm

    # 保留本次测试写入 PG 的会话与 checkpoint 记录，方便手敲 psql 观察
    python -m scripts.eval_d18_memory --keep-db
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import uuid
from datetime import date
from pathlib import Path
from unittest.mock import patch

import httpx
from langgraph.checkpoint.memory import MemorySaver
from tabulate import tabulate

# 允许直接 `python scripts/eval_d18_memory.py` 或 `python -m scripts.eval_d18_memory` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes, prompts  # noqa: E402
from app.agent.graph import build_graph  # noqa: E402
from app.agent.state import Turn, _append_or_trim_turns  # noqa: E402
from app.agent.tools import metric_tool  # noqa: E402
from app.api.chat import initial_state  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import close_pool, init_pool, pool  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.main import create_checkpointer, ensure_windows_selector_event_loop  # noqa: E402


# ---------------------------------------------------------------------------
# 工具函数：Mock 与测试数据清理
# ---------------------------------------------------------------------------
def _make_fake_stream(text: str, usage: dict | None = None):
    """构造异步生成器版 app.llm.stream Mock。"""
    async def _stream(_messages: list[dict], **_kwargs):
        yield {"delta": text}
        yield {"usage": usage or {"token_in": 20, "token_out": 10}}

    return _stream


async def _cleanup_pg_test_records(
    ck_pool,
    thread_ids: list[str],
    session_ids: list[str],
) -> None:
    """清理本次验收产生的临时 checkpoint 与 sessions/messages 记录，避免污染开发库。"""
    if ck_pool is not None and thread_ids:
        async with ck_pool.connection() as conn:
            for tid in thread_ids:
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    with contextlib.suppress(Exception):
                        await conn.execute(f"DELETE FROM {tbl} WHERE thread_id = %s", (tid,))

    if session_ids:
        async with pool().acquire() as conn:
            for sid in session_ids:
                with contextlib.suppress(Exception):
                    # messages 表配了 ON DELETE CASCADE，删 sessions 会自动级联清 messages
                    await conn.execute("DELETE FROM sessions WHERE id = $1", uuid.UUID(sid))


# ---------------------------------------------------------------------------
# 验收 1（离线）：滑动窗口 Reducer、历史格式化与相对时间边界
# ---------------------------------------------------------------------------
def run_check1_window_and_time() -> list[tuple[str, bool, str]]:
    """验证 D18 基础组件：6 轮滑动窗口裁剪、format_turns 渲染与“上上个月”子串防误匹配。"""
    results: list[tuple[str, bool, str]] = []

    # 1a. 滑动窗口 Reducer：连续写入 8 轮，仅保留最近 6 轮；支持 None 保持与 [] 显式清零
    turns: list[Turn] | None = None
    for i in range(1, 9):
        turns = _append_or_trim_turns(
            turns,
            [{"user": f"第{i}轮提问", "rewritten": f"第{i}轮改写", "assistant": f"第{i}轮回答", "route": "sql"}],
        )
    kept_users = [t["user"] for t in (turns or [])]
    kept_none = _append_or_trim_turns(turns, None)
    cleared = _append_or_trim_turns(turns, [])
    ok_1a = (
        len(turns or []) == settings.history_max_turns == 6
        and kept_users == [f"第{i}轮提问" for i in range(3, 9)]
        and len(kept_none) == 6
        and cleared == []
    )
    results.append(
        (
            "1a. _append_or_trim_turns 8轮裁剪保留最近6轮 + None保持 + []清零",
            ok_1a,
            f"保留={kept_users[0]}..{kept_users[-1]}（共 {len(kept_users)} 轮）, 清零后={len(cleared)}",
        )
    )

    # 1b. format_turns：渲染改写锚点、SQL 实际时间区间与长回复截断
    long_reply = "测试回复" * 120  # 480 字，超过默认 300 字上限
    rendered = prompts.format_turns(
        [
            {
                "user": "那上个月呢",
                "rewritten": "2026年11月的销售额是多少？",
                "assistant": long_reply,
                "route": "sql",
                "sql_range": ["2026-11-01", "2026-11-30"],
            }
        ],
        max_turns=6,
        max_chars=100,
    )
    ok_1b = (
        "改写后：2026年11月的销售额是多少？" in rendered
        and "2026-11-01 至 2026-11-30" in rendered
        and "…" in rendered
        and len(rendered) < 260
    )
    results.append(
        (
            "1b. format_turns 保留改写锚点、SQL 时间区间并截断超长回答",
            ok_1b,
            f"渲染长度={len(rendered)} 字符，含改写锚点与时间区间",
        )
    )

    # 1c. resolve_time_hint：验证“上上个月 / 上上月 / 再上个月”不被“上个月”子串截胡
    ref_today = date(2026, 12, 27)
    t_prev2_a = metric_tool.resolve_time_hint("上上个月销售额多少", today=ref_today)
    t_prev2_b = metric_tool.resolve_time_hint("再上月销售额多少", today=ref_today)
    t_prev1 = metric_tool.resolve_time_hint("上个月销售额多少", today=ref_today)
    t_curr = metric_tool.resolve_time_hint("本月销售额多少", today=ref_today)
    ok_1c = (
        t_prev2_a == (date(2026, 10, 1), date(2026, 10, 31))
        and t_prev2_b == (date(2026, 10, 1), date(2026, 10, 31))
        and t_prev1 == (date(2026, 11, 1), date(2026, 11, 30))
        and t_curr == (date(2026, 12, 1), date(2026, 12, 27))
    )
    results.append(
        (
            "1c. resolve_time_hint 修复“上上个月”子串误匹配（-2月 vs -1月）",
            ok_1c,
            f"上上个月={t_prev2_a}, 上个月={t_prev1}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 2（离线）：_clean_rewritten 脏输出清洗 + MemorySaver 多轮状态与窗口
# ---------------------------------------------------------------------------
async def run_check2_clean_and_memory_saver() -> list[tuple[str, bool, str]]:
    """验证改写输出清洗矩阵、MemorySaver 7 轮窗口封顶、临时态清零与纯闲聊短路。"""
    results: list[tuple[str, bool, str]] = []
    fallback = "那上个月呢"

    matrix: list[tuple[str, str | None, str]] = [
        ("2a. 标准纯净改写", "2026年11月的销售额是多少？", "2026年11月的销售额是多少？"),
        ("2b. 剥离中文双引号与书名/直角引号", "“2026年11月的销售额是多少？”", "2026年11月的销售额是多少？"),
        ("2c. 剥离前缀说明（改写后的完整问题：）", "改写后的完整问题：上个月销售额最高的是哪些品类？", "上个月销售额最高的是哪些品类？"),
        ("2d. 前缀独立成行时自动顺取下一行", "改写后的问题：\n上个月的销售额是多少？", "上个月的销售额是多少？"),
        ("2e. Markdown 代码块包裹清洗", "```text\n2026年11月销售额最高的品类有哪些？\n```", "2026年11月销售额最高的品类有哪些？"),
        ("2f. 多行带解释时仅取首行改写句", "上个月销售额最高的是哪些品类？\n（说明：结合第2轮补全时间）", "上个月销售额最高的是哪些品类？"),
        ("2g. 空字符串安全回退原问题", "   \n  ", fallback),
        ("2h. None 输入安全回退原问题", None, fallback),
        ("2i. 拒绝/元解释异常输出安全回退原问题", "抱歉，我无法改写这个问题，请提供更多信息。", fallback),
        ("2j. 超长幻觉输出（>200字）安全回退原问题", "这是一段超长的无效幻觉解释" * 25, fallback),
    ]
    for title, raw, expect in matrix:
        got = nodes._clean_rewritten(raw, fallback=fallback)
        ok = got == expect
        detail = f"-> {got!r}" if ok else f"期望={expect!r}, 实际={got!r}"
        results.append((title, ok, detail))

    # 2k. MemorySaver 连续 7 轮跑图：验证 turns 自动继承 + 封顶 6 轮 + 临时态不污染
    saver = MemorySaver()
    graph = build_graph(checkpointer=saver)
    tid = f"d18-mem-{uuid.uuid4()}"
    seen_histories: list[str] = []

    async def _fake_chat(prompt: str, system: str = "", **_kwargs):
        if "查询重写器" in system:
            seen_histories.append(prompt)
            return "2026年11月销售额是多少", {"token_in": 15, "token_out": 8}
        return "sql", {"token_in": 10, "token_out": 2}

    async def _fake_sql(q: str):
        return {
            "ok": True,
            "metric": {"code": "gmv", "name": "销售额", "unit": "元"},
            "sql": "SELECT 1",
            "chart": "card",
            "columns": ["指标值"],
            "rows": [{"指标值": "12345.67"}],
            "range": ["2026-11-01", "2026-11-30"],
            "usage": {"token_in": 10, "token_out": 5},
        }

    with (
        patch.object(nodes, "chat", side_effect=_fake_chat),
        patch.object(nodes.metric_tool, "run", side_effect=_fake_sql),
        patch("app.llm.stream", side_effect=_make_fake_stream("2026年11月销售额为 12,345.67 元。")),
    ):
        last_out = {}
        for i in range(1, 8):
            last_out = await graph.ainvoke(
                initial_state(f"第{i}轮：那上个月呢"),
                config={"configurable": {"thread_id": tid}, "recursion_limit": 20},
            )

    snap = graph.get_state({"configurable": {"thread_id": tid}})
    saved_turns = (snap.values or {}).get("turns") or []
    ok_2k = (
        len(saved_turns) == 6
        and saved_turns[0]["user"] == "第2轮：那上个月呢"
        and saved_turns[-1]["user"] == "第7轮：那上个月呢"
        and saved_turns[-1]["sql_range"] == ["2026-11-01", "2026-11-30"]
        and len(seen_histories) == 6  # 第 1 轮无历史不调改写，第 2~7 轮共调 6 次
        and last_out.get("trace") == ["rewrite", "route_node", "text2sql", "merge", "grade", "generate", "verify"]
    )
    results.append(
        (
            "2k. MemorySaver 连续7轮：turns自动继承封顶6轮 + 首轮跳过改写 + 单轮trace清零",
            ok_2k,
            f"持久化轮数={len(saved_turns)}, 改写调用={len(seen_histories)}次, 尾部区间={saved_turns[-1].get('sql_range')}",
        )
    )

    # 2l. 多轮状态下纯闲聊（“谢谢你”）在 rewrite 节点 0 Token 短路
    rewrite_calls = 0

    async def _count_chat(prompt: str, system: str = "", **_kwargs):
        nonlocal rewrite_calls
        if "查询重写器" in system:
            rewrite_calls += 1
        return "direct", {"token_in": 5, "token_out": 1}

    with patch.object(nodes, "chat", side_effect=_count_chat):
        out_chitchat = await graph.ainvoke(
            initial_state("谢谢你！"),
            config={"configurable": {"thread_id": tid}, "recursion_limit": 20},
        )
    ok_2l = rewrite_calls == 0 and out_chitchat.get("route") == "direct"
    results.append(
        (
            "2l. 多轮上下文下纯闲聊（谢谢你！）在 rewrite 节点 0 Token 短路",
            ok_2l,
            f"rewrite_llm_calls={rewrite_calls}, route={out_chitchat.get('route')}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 3（真实 PostgreSQL）：AsyncPostgresSaver 跨重启恢复、thread_id 隔离与 API 闭环
# ---------------------------------------------------------------------------
async def run_check3_real_postgres(
    keep_db: bool = False,
) -> list[tuple[str, bool, str]]:
    """直连本机真实 PostgreSQL：验证 AsyncPostgresSaver 跨实例重启恢复、会话隔离、窗口持久化与 /api/chat 闭环。"""
    results: list[tuple[str, bool, str]] = []
    created_threads: list[str] = []
    created_sessions: list[str] = []

    await init_pool()
    ck_pool_a = None
    ck_pool_b = None
    try:
        # 3a. 初始化真实 AsyncPostgresSaver 并核查 PG 4 张标准表
        saver_a, ck_pool_a = await create_checkpointer()
        saver_name = type(saver_a).__name__
        expected_tables = {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
        found_tables: set[str] = set()
        if ck_pool_a is not None:
            async with ck_pool_a.connection() as conn:
                cur = await conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name LIKE 'checkpoint%'"
                )
                found_tables = {r["table_name"] for r in await cur.fetchall()}

        ok_3a = saver_name == "AsyncPostgresSaver" and expected_tables.issubset(found_tables)
        results.append(
            (
                "3a. 本机 Windows 启用 SelectorEventLoop 成功连上真实 AsyncPostgresSaver + 4张表齐备",
                ok_3a,
                f"saver={saver_name}, tables={sorted(found_tables)}",
            )
        )
        if not ok_3a:
            return results

        # 3b. 模拟服务重启恢复：实例 A 写 2 轮并彻底关闭连接池 -> 实例 B 重新连接并读回 + 续聊第 3 轮
        tid_a = f"d18-eval-pg-{uuid.uuid4()}"
        tid_other = f"d18-eval-pg-{uuid.uuid4()}"
        created_threads.extend([tid_a, tid_other])

        graph_a = build_graph(checkpointer=saver_a)

        async def _mock_sql_turn(_q: str):
            return {
                "ok": True,
                "metric": {"code": "gmv", "name": "销售额", "unit": "元"},
                "sql": "SELECT 1",
                "chart": "card",
                "columns": ["指标值"],
                "rows": [{"指标值": "88888.00"}],
                "range": ["2026-11-01", "2026-11-30"],
                "usage": {"token_in": 12, "token_out": 6},
            }

        async def _mock_chat_a(prompt: str, system: str = "", **_kwargs):
            if "查询重写器" in system:
                return "2026年11月销售额是多少？", {"token_in": 14, "token_out": 7}
            return "sql", {"token_in": 8, "token_out": 2}

        with (
            patch.object(nodes, "chat", side_effect=_mock_chat_a),
            patch.object(nodes.metric_tool, "run", side_effect=_mock_sql_turn),
            patch("app.llm.stream", side_effect=_make_fake_stream("2026年11月销售额为 88,888.00 元。")),
        ):
            await graph_a.ainvoke(
                initial_state("本月销售额多少"),
                config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
            )
            await graph_a.ainvoke(
                initial_state("那上个月呢"),
                config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
            )

        # 模拟进程关闭：彻底释放实例 A 的连接池与图对象
        await ck_pool_a.close()
        ck_pool_a = None
        del graph_a, saver_a

        # 模拟进程重启：新建实例 B 与全新连接池，读取同一个 thread_id
        saver_b, ck_pool_b = await create_checkpointer()
        graph_b = build_graph(checkpointer=saver_b)
        restored = await graph_b.aget_state({"configurable": {"thread_id": tid_a}})
        restored_turns = (restored.values or {}).get("turns") or []

        captured_turn3_prompt: list[str] = []

        async def _mock_chat_b(prompt: str, system: str = "", **_kwargs):
            if "查询重写器" in system:
                captured_turn3_prompt.append(prompt)
                return "2026年11月销售额最高的品类有哪些？", {"token_in": 16, "token_out": 9}
            return "sql", {"token_in": 8, "token_out": 2}

        with (
            patch.object(nodes, "chat", side_effect=_mock_chat_b),
            patch.object(nodes.metric_tool, "run", side_effect=_mock_sql_turn),
            patch("app.llm.stream", side_effect=_make_fake_stream("2026年11月销售额最高的是饮料品类。")),
        ):
            out3 = await graph_b.ainvoke(
                initial_state("哪几个品类最高"),
                config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
            )

        ok_3b = (
            len(restored_turns) == 2
            and restored_turns[0]["user"] == "本月销售额多少"
            and restored_turns[1]["sql_range"] == ["2026-11-01", "2026-11-30"]
            and len(captured_turn3_prompt) == 1
            and "2026-11-01 至 2026-11-30" in captured_turn3_prompt[0]
            and out3.get("rewritten") == "2026年11月销售额最高的品类有哪些？"
        )
        results.append(
            (
                "3b. AsyncPostgresSaver 跨实例重启恢复记忆，并驱动第 3 轮改写",
                ok_3b,
                f"重启前恢复轮数={len(restored_turns)}, 第3轮改写={out3.get('rewritten')!r}",
            )
        )

        # 3c. thread_id 严格隔离：新会话完全读不到 tid_a 的记忆
        other_rewrite_calls = 0

        async def _mock_chat_other(prompt: str, system: str = "", **_kwargs):
            nonlocal other_rewrite_calls
            if "查询重写器" in system:
                other_rewrite_calls += 1
            return "sql", {"token_in": 8, "token_out": 2}

        with (
            patch.object(nodes, "chat", side_effect=_mock_chat_other),
            patch.object(nodes.metric_tool, "run", side_effect=_mock_sql_turn),
            patch("app.llm.stream", side_effect=_make_fake_stream("独立会话回答。")),
        ):
            await graph_b.ainvoke(
                initial_state("哪几个品类最高"),
                config={"configurable": {"thread_id": tid_other}, "recursion_limit": 20},
            )

        other_snap = await graph_b.aget_state({"configurable": {"thread_id": tid_other}})
        other_turns = (other_snap.values or {}).get("turns") or []
        ok_3c = other_rewrite_calls == 0 and len(other_turns) == 1 and other_turns[0]["user"] == "哪几个品类最高"
        results.append(
            (
                "3c. 不同 thread_id 严格隔离（新会话不串入其他会话记忆）",
                ok_3c,
                f"新会话改写调用={other_rewrite_calls}次, 持久化轮数={len(other_turns)}",
            )
        )

        # 3d. 真实 PG 中超过 6 轮的滑动窗口裁剪验证（在 tid_a 上继续追问至第 8 轮）
        with (
            patch.object(nodes, "chat", side_effect=_mock_chat_b),
            patch.object(nodes.metric_tool, "run", side_effect=_mock_sql_turn),
            patch("app.llm.stream", side_effect=_make_fake_stream("已查出当期数据。")),
        ):
            for idx in range(4, 9):
                await graph_b.ainvoke(
                    initial_state(f"追问第{idx}轮"),
                    config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
                )

        snap_8 = await graph_b.aget_state({"configurable": {"thread_id": tid_a}})
        turns_8 = (snap_8.values or {}).get("turns") or []
        ok_3d = (
            len(turns_8) == 6
            and turns_8[0]["user"] == "哪几个品类最高"  # 第 1、2 轮被滑出，从第 3 轮开始保留至第 8 轮
            and turns_8[-1]["user"] == "追问第8轮"
        )
        results.append(
            (
                "3d. 真实 PG 连续 8 轮对话严格裁剪至最近 6 轮（防 Checkpoint 膨胀）",
                ok_3d,
                f"留存轮数={len(turns_8)}, 窗口首尾=[{turns_8[0]['user']} .. {turns_8[-1]['user']}]",
            )
        )

        # 3e. FastAPI 完整接口闭环（/api/health + POST /api/chat 双轮持久化 + /memory + 非法 UUID 400）
        fastapi_app.state.checkpointer = saver_b
        fastapi_app.state.graph = graph_b
        fastapi_app.state.ck_pool = ck_pool_b

        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_health = await client.get("/api/health")
            health_data = r_health.json()

            with (
                patch.object(nodes, "chat", side_effect=_mock_chat_b),
                patch.object(nodes.metric_tool, "run", side_effect=_mock_sql_turn),
                patch("app.llm.stream", side_effect=_make_fake_stream("2026年11月销售额为 88,888.00 元。")),
            ):
                r1 = await client.post("/api/chat", json={"question": "上月销售额多少"})
                d1 = r1.json()
                sid = d1.get("session_id")
                if sid:
                    created_sessions.append(sid)
                    created_threads.append(sid)
                r2 = await client.post("/api/chat", json={"question": "哪几个品类最高", "session_id": sid})
                d2 = r2.json()

            r_msgs = await client.get(f"/api/sessions/{sid}/messages")
            r_mem = await client.get(f"/api/sessions/{sid}/memory")
            r_bad = await client.post("/api/chat", json={"question": "你好", "session_id": "not-a-uuid"})

        msg_items = (r_msgs.json() or {}).get("items") or []
        mem_data = r_mem.json() or {}
        ok_3e = (
            health_data.get("checkpointer") == "AsyncPostgresSaver"
            and r1.status_code == 200
            and r2.status_code == 200
            and d2.get("rewritten") == "2026年11月销售额最高的品类有哪些？"
            and len(msg_items) == 4  # 2 轮 = 2 user + 2 assistant，验证 /api/chat 已真正落库 messages
            and mem_data.get("turn_count") == 2
            and bool(mem_data.get("checkpoint_id"))
            and r_bad.status_code == 400
        )
        results.append(
            (
                "3e. /api/health + /api/chat 双轮持久化 + /memory 检查点 + 非法 UUID 400 防护",
                ok_3e,
                f"health={health_data.get('checkpointer')}, messages={len(msg_items)}条, "
                f"memory_turns={mem_data.get('turn_count')}, bad_uuid={r_bad.status_code}",
            )
        )
    finally:
        if not keep_db:
            await _cleanup_pg_test_records(ck_pool_b or ck_pool_a, created_threads, created_sessions)
        for p in (ck_pool_a, ck_pool_b):
            if p is not None:
                with contextlib.suppress(Exception):
                    await p.close()
        await close_pool()

    return results


# ---------------------------------------------------------------------------
# 验收 4（全链路在线）：真实 PostgreSQL + 真实 DeepSeek + 真实业务库多轮验收
# ---------------------------------------------------------------------------
async def run_check4_online_multiturn(
    keep_db: bool = False,
) -> tuple[list[tuple[str, bool, str]], list[dict]]:
    """端到端真实运行：验证 D18 核心 3 轮连贯追问、缺参追问衔接与跨模态话题切换防污染。"""
    results: list[tuple[str, bool, str]] = []
    transcript: list[dict] = []
    created_threads: list[str] = []

    await init_pool()
    saver, ck_pool = await create_checkpointer()
    graph = build_graph(checkpointer=saver)

    try:
        # ---- 链条 A（严格对应 D18 计划验收）：上月销售额多少 -> 那上个月呢 -> 哪几个品类最高 ----
        tid_a = f"d18-eval-live-a-{uuid.uuid4()}"
        created_threads.append(tid_a)

        out_a1 = await graph.ainvoke(
            initial_state("上月销售额多少"),
            config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
        )
        out_a2 = await graph.ainvoke(
            initial_state("那上个月呢"),
            config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
        )
        out_a3 = await graph.ainvoke(
            initial_state("哪几个品类最高"),
            config={"configurable": {"thread_id": tid_a}, "recursion_limit": 20},
        )

        for idx, (q, out) in enumerate(
            [("上月销售额多少", out_a1), ("那上个月呢", out_a2), ("哪几个品类最高", out_a3)],
            start=1,
        ):
            sql_res = out.get("sql_result") or {}
            transcript.append(
                {
                    "场景": f"链条A·第{idx}轮",
                    "原始提问": q,
                    "改写结果": out.get("rewritten") or "",
                    "路由": f"{out.get('route')}({out.get('route_source')})",
                    "SQL区间": str(sql_res.get("range") or "-"),
                    "回答摘要": (out.get("answer") or "").replace("\n", " ")[:48],
                }
            )

        r1 = (out_a1.get("sql_result") or {}).get("range")
        r2 = (out_a2.get("sql_result") or {}).get("range")
        r3 = (out_a3.get("sql_result") or {}).get("range")
        a1_ok = out_a1.get("route") == "sql" and bool((out_a1.get("sql_result") or {}).get("ok"))
        a2_ok = (
            out_a2.get("route") == "sql"
            and bool((out_a2.get("sql_result") or {}).get("ok"))
            and "销售" in (out_a2.get("rewritten") or "")
            and bool(r2)
        )
        a3_rows = (out_a3.get("sql_result") or {}).get("rows") or []
        a3_ok = (
            out_a3.get("route") == "sql"
            and bool((out_a3.get("sql_result") or {}).get("ok"))
            and len(a3_rows) > 0
            and r3 == r2  # 第 3 轮精确继承第 2 轮的时间区间
            and any(k in (out_a3.get("rewritten") or "") for k in ("品类", "类别"))
        )

        results.append(
            (
                "4a. 链条A-第1轮「上月销售额多少」正常查出真实自然月销售额",
                a1_ok,
                f"route={out_a1.get('route')}, range={r1}",
            )
        )
        results.append(
            (
                "4b. 链条A-第2轮「那上个月呢」补全销售额并查出有效区间",
                a2_ok,
                f"rewritten={out_a2.get('rewritten')!r}, range={r2}",
            )
        )
        results.append(
            (
                "4c. 链条A-第3轮「哪几个品类最高」精确继承第2轮同一时间区间并查出品类排名",
                a3_ok,
                f"rewritten={out_a3.get('rewritten')!r}, r2={r2} == r3={r3}, rows={len(a3_rows)}",
            )
        )

        # ---- 链条 B + C（同一 thread_id）：缺参追问衔接 -> 跨模态话题切换防污染 ----
        tid_b = f"d18-eval-live-b-{uuid.uuid4()}"
        created_threads.append(tid_b)

        out_b1 = await graph.ainvoke(
            initial_state("销售额是多少"),
            config={"configurable": {"thread_id": tid_b}, "recursion_limit": 20},
        )
        out_b2 = await graph.ainvoke(
            initial_state("上个月"),
            config={"configurable": {"thread_id": tid_b}, "recursion_limit": 20},
        )
        out_c3 = await graph.ainvoke(
            initial_state("退货窗口是多久"),
            config={"configurable": {"thread_id": tid_b}, "recursion_limit": 20},
        )

        for label, q, out in [
            ("链条B·第1轮(缺参)", "销售额是多少", out_b1),
            ("链条B·第2轮(补时间)", "上个月", out_b2),
            ("链条C·第3轮(切话题)", "退货窗口是多久", out_c3),
        ]:
            sql_res = out.get("sql_result") or {}
            transcript.append(
                {
                    "场景": label,
                    "原始提问": q,
                    "改写结果": out.get("rewritten") or "",
                    "路由": f"{out.get('route')}({out.get('route_source')})",
                    "SQL区间": str(sql_res.get("range") or "-"),
                    "回答摘要": (out.get("answer") or "").replace("\n", " ")[:48],
                }
            )

        b1_clarified = bool((out_b1.get("clarify_question") or "").strip())
        b2_sql = out_b2.get("sql_result") or {}
        b2_ok = (
            b1_clarified
            and out_b2.get("route") == "sql"
            and bool(b2_sql.get("ok"))
            and "销售" in (out_b2.get("rewritten") or "")
            and b2_sql.get("range") == ["2026-11-01", "2026-11-30"]
        )
        results.append(
            (
                "4d. 链条B「销售额是多少(追问) -> 上个月」成功衔接缺参追问并查出上月数",
                b2_ok,
                f"第1轮追问={b1_clarified}, 第2轮改写={out_b2.get('rewritten')!r}, range={b2_sql.get('range')}",
            )
        )

        c3_rewritten = out_c3.get("rewritten") or ""
        c3_ok = (
            out_c3.get("route") == "kb"
            and "销售" not in c3_rewritten
            and "上个月" not in c3_rewritten
            and len(out_c3.get("citations") or []) > 0
        )
        results.append(
            (
                "4e. 链条C「数据查询 -> 退货窗口是多久」话题切换零污染且准确路由 kb 带引用",
                c3_ok,
                f"rewritten={c3_rewritten!r}, route={out_c3.get('route')}, citations={len(out_c3.get('citations') or [])}",
            )
        )
    finally:
        if not keep_db:
            await _cleanup_pg_test_records(ck_pool, created_threads, [])
        if ck_pool is not None:
            with contextlib.suppress(Exception):
                await ck_pool.close()
        await close_pool()

    return results, transcript


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
async def main() -> None:
    parser = argparse.ArgumentParser(description="D18 checkpointer 会话记忆与多轮改写验收脚本")
    parser.add_argument("--offline", action="store_true", help="仅跑离线验收（验收 1~2，不连数据库、不调 LLM）")
    parser.add_argument("--no-llm", action="store_true", help="跑离线 + 真实 PostgreSQL 验收（验收 1~3，不调 DeepSeek）")
    parser.add_argument("--keep-db", action="store_true", help="保留本次测试写入 PG 的临时 checkpoint 与 session 记录")
    args = parser.parse_args()

    print("=" * 96)
    print("D18 checkpointer 会话记忆（AsyncPostgresSaver）+ 6 轮滑动窗口 + 多轮指代消解 验收测试")
    print("=" * 96)

    c1 = run_check1_window_and_time()
    c2 = await run_check2_clean_and_memory_saver()

    sections: list[tuple[str, list[tuple[str, bool, str]]]] = [
        ("【验收 1 · 滑动窗口 Reducer、历史渲染与相对时间边界（离线）】", c1),
        ("【验收 2 · _clean_rewritten 清洗与 MemorySaver 多轮串联（离线）】", c2),
    ]

    c3: list[tuple[str, bool, str]] = []
    c4: list[tuple[str, bool, str]] = []
    transcript: list[dict] = []

    if not args.offline:
        c3 = await run_check3_real_postgres(keep_db=args.keep_db)
        sections.append(("【验收 3 · 真实 PostgreSQL AsyncPostgresSaver 跨重启恢复与接口闭环】", c3))

    if not args.offline and not args.no_llm:
        c4, transcript = await run_check4_online_multiturn(keep_db=args.keep_db)
        sections.append(("【验收 4 · 真实 PostgreSQL + DeepSeek 端到端多轮指代消解验收（在线）】", c4))

    for title, rows in sections:
        print(f"\n{title}")
        print(
            tabulate(
                [{"检查项": name, "状态": "PASS" if ok else "FAIL", "详情": detail} for name, ok, detail in rows],
                headers="keys",
                tablefmt="github",
            )
        )

    if transcript:
        print("\n【多轮端到端实测对话轨迹（可直接写进 D18 笔记与答辩演示）】")
        print(tabulate(transcript, headers="keys", tablefmt="github"))

    summary = [
        (f"验收 1：滑动窗口 Reducer 与相对时间（{sum(ok for _, ok, _ in c1)}/{len(c1)}）", all(ok for _, ok, _ in c1)),
        (f"验收 2：改写清洗与 MemorySaver 多轮（{sum(ok for _, ok, _ in c2)}/{len(c2)}）", all(ok for _, ok, _ in c2)),
    ]
    if not args.offline:
        summary.append(
            (f"验收 3：真实 PG AsyncPostgresSaver 持久化与隔离（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", all(ok for _, ok, _ in c3))
        )
    if not args.offline and not args.no_llm:
        summary.append(
            (f"验收 4：真实 PG + DeepSeek 多轮追问端到端（{sum(ok for _, ok, _ in c4)}/{len(c4)}）", all(ok for _, ok, _ in c4))
        )

    print("\n" + "=" * 96)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 96)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    # Windows 下运行 psycopg 3 异步连接池必须提前切换为 SelectorEventLoop
    ensure_windows_selector_event_loop()
    asyncio.run(main())
