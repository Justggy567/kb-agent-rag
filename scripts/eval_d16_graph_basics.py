"""D16 离线验收脚本：LangGraph 基础（State / Reducer / 节点 / 条件边 / 解耦重试环 / Mermaid 拓扑）。

全程 100% 离线运行（不连 PostgreSQL、不连 Ollama、不消耗 DeepSeek Token），
通过 Mock 底层 IO（chat / llm.stream / rag_retrieve / metric_tool.run）精准验证主项目真实编译图的行为。

用法：
    python -m scripts.eval_d16_graph_basics
    # 或：
    python scripts/eval_d16_graph_basics.py --show-mermaid
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from tabulate import tabulate

# 允许直接 `python scripts/eval_d16_graph_basics.py` 或 `python -m scripts.eval_d16_graph_basics` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes  # noqa: E402
from app.agent.graph import build_graph, build_mermaid  # noqa: E402
from app.agent.state import AgentState, _append_or_reset_trace  # noqa: E402
from app.api.chat import initial_state  # noqa: E402
from app.config import settings  # noqa: E402
from app.rag.ask import REFUSAL_ANSWER  # noqa: E402


# ---------------------------------------------------------------------------
# 离线 Mock 构造工具
# ---------------------------------------------------------------------------
def _fake_chunk(chunk_id: int, score: float, content: str = "第二十五条 客户签收后七日内可无理由退货。") -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": 1,
        "doc_name": "售后与退货制度.pdf",
        "page_no": 12,
        "section_path": "第二十五条",
        "content": content,
        "score": score,
    }


def _fake_sql_ok() -> dict:
    return {
        "ok": True,
        "metric": {"code": "gmv", "name": "销售额", "unit": "元"},
        "sql": "SELECT c.category_name, SUM(i.line_amount) AS gmv FROM nw.orders o LIMIT 5",
        "chart": "bar",
        "columns": ["品类", "销售额"],
        "rows": [
            {"品类": "饮料", "销售额": 12500.5},
            {"品类": "乳制品", "销售额": 9800.0},
        ],
        "range": ("2026-11-01", "2026-11-30"),
        "usage": {"token_in": 40, "token_out": 20},
    }


def _make_fake_stream(chunks: list[str], usage: dict | None = None):
    """构造异步生成器版 app.llm.stream Mock，同时记录调用次数。"""
    calls: list[list[dict]] = []

    async def _stream(messages: list[dict], **_kwargs):
        calls.append(messages)
        for text in chunks:
            yield {"delta": text}
        yield {"usage": usage or {"token_in": 50, "token_out": 25}}

    return _stream, calls


# ---------------------------------------------------------------------------
# 验收 1：图拓扑编译、节点命名冲突复现与 Mermaid 修复（对应建议 1）
# ---------------------------------------------------------------------------
def run_check1_topology_and_mermaid() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    # 1a. 编译与节点集合完整性
    compiled = build_graph(checkpointer=None)
    drawable = compiled.get_graph()
    actual_nodes = set(drawable.nodes.keys())
    expected_nodes = {
        START,
        END,
        "rewrite",
        "route_node",
        "expand_query",
        "retrieve",
        "text2sql",
        "merge",
        "grade",
        "generate",
        "verify",
    }
    ok_nodes = actual_nodes == expected_nodes
    results.append(
        (
            "1a. 编译成功且包含全部 9 个业务节点",
            ok_nodes,
            f"节点数={len(actual_nodes) - 2}（含 expand_query 解耦重试节点）"
            if ok_nodes
            else f"差异: extra={actual_nodes - expected_nodes}, missing={expected_nodes - actual_nodes}",
        )
    )

    # 1b. 亲手复现 LangGraph 经典大坑：节点名与 AgentState 字段重名（'route'）必然报错
    conflict_raised = False
    conflict_msg = ""
    try:
        bad_g = StateGraph(AgentState)
        bad_g.add_node("route", nodes.route)
    except ValueError as exc:
        conflict_raised = "route" in str(exc)
        conflict_msg = str(exc)
    results.append(
        (
            "1b. 复现节点名与 State 键名冲突（route -> route_node）",
            conflict_raised,
            f"正确触发 ValueError: {conflict_msg}" if conflict_raised else "未触发预期冲突异常",
        )
    )

    # 1c. 三个路由函数返回值精确 Literal 类型注解校验
    selector_specs = [
        ("route_selector", nodes.route_selector, {"kb", "sql", "both", "direct"}),
        ("after_retrieve", nodes.after_retrieve, {"text2sql", "merge"}),
        ("grade_selector", nodes.grade_selector, {"pass", "retry"}),
    ]
    bad_selectors = []
    for name, fn, expected_literals in selector_specs:
        ret_type = get_type_hints(fn).get("return")
        if get_origin(ret_type) is not Literal or set(get_args(ret_type)) != expected_literals:
            bad_selectors.append(f"{name}:{ret_type}")
    results.append(
        (
            "1c. 路由函数精确 Literal 返回类型注解",
            not bad_selectors,
            "route_selector / after_retrieve / grade_selector 均已标注 Literal"
            if not bad_selectors
            else f"异常注解: {bad_selectors}",
        )
    )

    # 1d. build_mermaid() 滤除环内条件节点的幽灵 `__end__` 边
    mermaid = build_mermaid()
    end_lines = [line.strip() for line in mermaid.splitlines() if "__end__" in line and "-->" in line or (".->" in line and "__end__" in line)]
    # 排除节点定义行 `__end__([<p>__end__</p>]):::last`
    end_edges = [line for line in end_lines if "-->" in line or ".->" in line]
    ok_end = end_edges == ["verify --> __end__;"]
    results.append(
        (
            "1d. build_mermaid() 无幽灵 __end__ 边",
            ok_end,
            f"唯一终点边: {end_edges[0]}" if ok_end else f"检测到异常终点边: {end_edges}",
        )
    )

    # 1e. build_mermaid() 保留完整分支语义标签（kb / both、sql、direct、retry、pass）
    required_snippets = [
        "kb / both",
        "sql",
        "direct",
        "retry",
        "pass",
        "expand_query --> retrieve;",
        "grade -. &nbsp;retry&nbsp; .-> expand_query;",
    ]
    missing = [s for s in required_snippets if s not in mermaid]
    results.append(
        (
            "1e. build_mermaid() 完整保留四分类与解耦重试标签",
            not missing,
            "kb / both、sql、direct、retry→expand_query→retrieve 全部清晰呈现"
            if not missing
            else f"缺失片段: {missing}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 2：State Reducer、增量累加与 Checkpointer 跨轮隔离（对应建议 2）
# ---------------------------------------------------------------------------
async def run_check2_state_and_checkpointer() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    # 2a. _append_or_reset_trace Reducer 单元校验
    r1 = _append_or_reset_trace(None, ["rewrite"])
    r2 = _append_or_reset_trace(r1, ["route_node"])
    r3 = _append_or_reset_trace(r2, None)
    r4 = _append_or_reset_trace(r3, [])
    ok_reducer = (
        r1 == ["rewrite"]
        and r2 == ["rewrite", "route_node"]
        and r3 == ["rewrite", "route_node"]
        and r4 == []
    )
    results.append(
        (
            "2a. _append_or_reset_trace 追加与显式清零语义",
            ok_reducer,
            f"追加={r2} -> None保持={r3} -> []清零={r4}",
        )
    )

    # 2b & 2c & 2d. 挂 MemorySaver 在同一 thread_id 下连续跑两轮（Turn1: kb -> Turn2: direct）
    saver = MemorySaver()
    graph = build_graph(checkpointer=saver)
    thread_id = f"d16-test-{uuid.uuid4()}"

    turn1_events: list[dict] = []
    turn2_events: list[dict] = []

    async def _fake_chat_turn1(prompt: str, system: str = "", **_kwargs):
        if "查询重写器" in system:
            return "七天无理由退货窗口规定", {"token_in": 12, "token_out": 8}
        return "kb", {"token_in": 10, "token_out": 2}

    async def _fake_retrieve_ok(_q: str, top_k: int = 6):
        return [_fake_chunk(101, 0.91)]

    fake_stream_1, _ = _make_fake_stream(
        ["根据制度，签收后七日内可无理由退货[1]。"],
        usage={"token_in": 30, "token_out": 15},
    )

    with (
        patch.object(nodes, "chat", side_effect=_fake_chat_turn1),
        patch.object(nodes, "rag_retrieve", side_effect=_fake_retrieve_ok),
        patch("app.llm.stream", side_effect=fake_stream_1),
    ):
        out1 = await graph.ainvoke(
            initial_state("它多久内能退？", history="用户：退货政策是什么\n助手：请参考第二十五条"),
            config={
                "configurable": {"thread_id": thread_id, "emit": turn1_events.append},
                "recursion_limit": 20,
            },
        )

    # 2b. 检查单轮 usage 多节点累加 + trace 轨迹自动记录
    usage1 = out1.get("usage") or {}
    expected_in = 12 + 10 + 30
    expected_out = 8 + 2 + 15
    ok_usage = usage1.get("token_in") == expected_in and usage1.get("token_out") == expected_out
    results.append(
        (
            "2b. 单轮多节点 usage 累加与 trace 自动记录",
            ok_usage and len(out1.get("trace") or []) == 7,
            f"usage={usage1}（期望 {expected_in}/{expected_out}）, trace={out1.get('trace')}",
        )
    )

    # Turn 2: 复用同一个 thread_id，改走 direct，验证 initial_state() 彻底清零上一轮状态
    async def _fake_chat_turn2(prompt: str, system: str = "", **_kwargs):
        return "direct", {"token_in": 9, "token_out": 1}

    with patch.object(nodes, "chat", side_effect=_fake_chat_turn2):
        out2 = await graph.ainvoke(
            initial_state("谢谢你", history=""),
            config={
                "configurable": {"thread_id": thread_id, "emit": turn2_events.append},
                "recursion_limit": 20,
            },
        )

    ok_isolation = (
        out2.get("trace") == ["rewrite", "route_node", "generate", "verify"]
        and out2.get("citations") == []
        and out2.get("retrieved") == []
        and out2.get("sql_result") is None
        and out2.get("retry") == 0
        and (out2.get("usage") or {}).get("token_in") == 9
    )
    results.append(
        (
            "2c. MemorySaver 同 thread_id 跨轮零状态污染",
            ok_isolation,
            f"Turn2 trace={out2.get('trace')}, citations={len(out2.get('citations') or [])}, usage={out2.get('usage')}",
        )
    )

    # 2d. emit 走 config['configurable'] 透传：事件完整收到，且 checkpointer 快照不含 emit 函数对象
    event_types_1 = [e.get("type") for e in turn1_events]
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    ok_emit = (
        {"step", "route", "sources", "token"}.issubset(set(event_types_1))
        and "emit" not in (snapshot.values or {})
    )
    results.append(
        (
            "2d. emit 回调经 configurable 透传且不污染 State 快照",
            ok_emit,
            f"Turn1 收到事件类型={sorted(set(event_types_1))}, 快照已正常持久化",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 3：四条主干路线精确轨迹与短路验证（D16 核心流转）
# ---------------------------------------------------------------------------
async def run_check3_four_routes() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    graph = build_graph(checkpointer=None)

    # 3a. direct 路线
    async def _chat_direct(_p: str, **_kw):
        return "direct", {"token_in": 5, "token_out": 1}

    fake_stream_unused, stream_calls_direct = _make_fake_stream(["不该调用"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_direct),
        patch("app.llm.stream", side_effect=fake_stream_unused),
    ):
        out_direct = await graph.ainvoke(initial_state("你好"), config={"recursion_limit": 20})
    expected_direct = ["rewrite", "route_node", "generate", "verify"]
    ok_direct = (
        out_direct.get("trace") == expected_direct
        and len(stream_calls_direct) == 0
        and "助手" in (out_direct.get("answer") or "")
    )
    results.append(
        (
            "3a. direct 路线轨迹与闲聊短路",
            ok_direct,
            f"trace={out_direct.get('trace')}, llm.stream调用={len(stream_calls_direct)}",
        )
    )

    # 3b. kb 路线（高分直通 + verify 剔除越界 [9]）
    async def _chat_kb(_p: str, **_kw):
        return "kb", {"token_in": 8, "token_out": 1}

    async def _ret_kb(_q: str, top_k: int = 6):
        return [_fake_chunk(201, 0.89)]

    fake_stream_kb, _ = _make_fake_stream(["七天无理由退货[1]，且禁止越界引用[9]。"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_kb),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_kb),
        patch("app.llm.stream", side_effect=fake_stream_kb),
    ):
        out_kb = await graph.ainvoke(initial_state("退货窗口是多久"), config={"recursion_limit": 20})
    expected_kb = ["rewrite", "route_node", "retrieve", "merge", "grade", "generate", "verify"]
    ok_kb = (
        out_kb.get("trace") == expected_kb
        and "[1]" in (out_kb.get("answer") or "")
        and "[9]" not in (out_kb.get("answer") or "")
        and len(out_kb.get("citations") or []) == 1
    )
    results.append(
        (
            "3b. kb 路线高分直通 + verify 越界剔除",
            ok_kb,
            f"trace={out_kb.get('trace')}, answer={out_kb.get('answer')!r}",
        )
    )

    # 3c. sql 路线（正常查库 + 缺参追问短路双验证）
    async def _chat_sql(_p: str, **_kw):
        return "sql", {"token_in": 8, "token_out": 1}

    async def _sql_ok(_q: str):
        return _fake_sql_ok()

    fake_stream_sql, _ = _make_fake_stream(["2026年11月销售额第一品类为饮料（12500.50元）。"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_sql),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_ok),
        patch("app.llm.stream", side_effect=fake_stream_sql),
    ):
        out_sql = await graph.ainvoke(initial_state("上月销售额最高的品类"), config={"recursion_limit": 20})

    async def _sql_clarify(_q: str):
        return {
            "ok": False,
            "need_clarify": True,
            "missing": ["date"],
            "clarify_question": "请问您想查询哪个时间范围的销售额？",
            "usage": {"token_in": 20, "token_out": 10},
        }

    fake_stream_clarify, clarify_stream_calls = _make_fake_stream(["不该调用"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_sql),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_clarify),
        patch("app.llm.stream", side_effect=fake_stream_clarify),
    ):
        out_clarify = await graph.ainvoke(initial_state("销售额是多少"), config={"recursion_limit": 20})

    expected_sql = ["rewrite", "route_node", "text2sql", "merge", "grade", "generate", "verify"]
    ok_sql = (
        out_sql.get("trace") == expected_sql
        and bool((out_sql.get("sql_result") or {}).get("ok"))
        and out_clarify.get("trace") == expected_sql
        and len(clarify_stream_calls) == 0
        and "时间范围" in (out_clarify.get("answer") or "")
    )
    results.append(
        (
            "3c. sql 路线正常查库 + 缺参追问短路",
            ok_sql,
            f"trace={out_sql.get('trace')}, 缺参追问短路llm.stream调用={len(clarify_stream_calls)}",
        )
    )

    # 3d. both 路线（先 retrieve 再 text2sql 再 merge）
    async def _chat_both(_p: str, **_kw):
        return "both", {"token_in": 8, "token_out": 1}

    fake_stream_both, _ = _make_fake_stream(["制度规定阈值[1]，实际饮料销售额12500.50元。"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_both),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_kb),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_ok),
        patch("app.llm.stream", side_effect=fake_stream_both),
    ):
        out_both = await graph.ainvoke(initial_state("按标准看上月销售额是否达标"), config={"recursion_limit": 20})
    expected_both = [
        "rewrite",
        "route_node",
        "retrieve",
        "text2sql",
        "merge",
        "grade",
        "generate",
        "verify",
    ]
    ok_both = (
        out_both.get("trace") == expected_both
        and bool((out_both.get("sql_result") or {}).get("ok"))
        and len(out_both.get("citations") or []) == 1
    )
    results.append(
        (
            "3d. both 路线串联（retrieve -> text2sql -> merge）",
            ok_both,
            f"trace={out_both.get('trace')}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 4：解耦重试环（expand_query -> retrieve）、防路由漂移与上限退出（对应建议 3）
# ---------------------------------------------------------------------------
async def run_check4_retry_loop_decoupling() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    graph = build_graph(checkpointer=None)

    # 4a. kb 路线首轮低分 -> expand_query -> 第二轮达标，且 rewrite / route_node 仅跑 1 次
    chat_calls_4a: list[str] = []
    ret_queries_4a: list[str] = []

    async def _chat_4a(_p: str, system: str = "", **_kw):
        tag = "rewrite" if "查询重写器" in system else "route"
        chat_calls_4a.append(tag)
        return ("退货流程怎么走", {"token_in": 10, "token_out": 5}) if tag == "rewrite" else ("kb", {"token_in": 8, "token_out": 1})

    async def _ret_4a(q: str, top_k: int = 6):
        ret_queries_4a.append(q)
        if len(ret_queries_4a) == 1:
            return [_fake_chunk(301, 0.15)]  # 首轮低于 grade_threshold(0.35)
        return [_fake_chunk(302, 0.88)]      # 扩写后二次检索达标

    fake_stream_4a, _ = _make_fake_stream(["退货流程需在七日内申请[1]。"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_4a),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_4a),
        patch("app.llm.stream", side_effect=fake_stream_4a),
    ):
        out_4a = await graph.ainvoke(
            initial_state("流程怎么走", history="用户：问下退货\n助手：好的"),
            config={"recursion_limit": 20},
        )

    expected_4a = [
        "rewrite",
        "route_node",
        "retrieve",
        "merge",
        "grade",
        "expand_query",
        "retrieve",
        "merge",
        "grade",
        "generate",
        "verify",
    ]
    ok_4a = (
        out_4a.get("trace") == expected_4a
        and chat_calls_4a == ["rewrite", "route"]
        and len(ret_queries_4a) == 2
        and "依据 标准 口径 规定" in ret_queries_4a[1]
        and out_4a.get("retry") == 1
    )
    results.append(
        (
            "4a. kb 低分重试只走 expand_query→retrieve（不重跑 rewrite/route）",
            ok_4a,
            f"LLM调用={chat_calls_4a}, retry={out_4a.get('retry')}, 二次检索词={ret_queries_4a[-1]!r}",
        )
    )

    # 4b. both 路线低分重试：路由不漂移、首轮 sql_result 完整复用（text2sql 仅调用 1 次）
    route_calls_4b = 0
    sql_calls_4b = 0
    ret_calls_4b = 0

    async def _chat_4b(_p: str, **_kw):
        nonlocal route_calls_4b
        route_calls_4b += 1
        # 如果重试误回流到 route_node，这里故意返回 "kb" 来放大漂移缺陷
        return ("both" if route_calls_4b == 1 else "kb"), {"token_in": 8, "token_out": 1}

    async def _ret_4b(_q: str, top_k: int = 6):
        nonlocal ret_calls_4b
        ret_calls_4b += 1
        return [_fake_chunk(401, 0.12 if ret_calls_4b == 1 else 0.85)]

    async def _sql_4b(_q: str):
        nonlocal sql_calls_4b
        sql_calls_4b += 1
        return _fake_sql_ok()

    fake_stream_4b, _ = _make_fake_stream(["按标准[1]对比，上月饮料销售额 12500.50 元达标。"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_4b),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_4b),
        patch.object(nodes.metric_tool, "run", side_effect=_sql_4b),
        patch("app.llm.stream", side_effect=fake_stream_4b),
    ):
        out_4b = await graph.ainvoke(
            initial_state("按折扣标准看上月饮料销售额是否达标"),
            config={"recursion_limit": 20},
        )

    expected_4b = [
        "rewrite",
        "route_node",
        "retrieve",
        "text2sql",
        "merge",
        "grade",
        "expand_query",
        "retrieve",
        "merge",
        "grade",
        "generate",
        "verify",
    ]
    ok_4b = (
        out_4b.get("trace") == expected_4b
        and out_4b.get("route") == "both"
        and route_calls_4b == 1
        and sql_calls_4b == 1
        and ret_calls_4b == 2
        and bool((out_4b.get("sql_result") or {}).get("ok"))
    )
    results.append(
        (
            "4b. both 路线重试防路由漂移 & 复用首轮 sql_result",
            ok_4b,
            f"route={out_4b.get('route')}, route_llm={route_calls_4b}次, sql查库={sql_calls_4b}次, retrieve={ret_calls_4b}次",
        )
    )

    # 4c. 持续低分触发满额 max_retry（2 次）后自动退出 + 硬拒答兜底（且不撞 recursion_limit=20）
    ret_queries_4c: list[str] = []

    async def _chat_4c(_p: str, **_kw):
        return "kb", {"token_in": 8, "token_out": 1}

    async def _ret_always_low(q: str, top_k: int = 6):
        ret_queries_4c.append(q)
        return [_fake_chunk(500 + len(ret_queries_4c), 0.10)]

    fake_stream_4c, stream_calls_4c = _make_fake_stream(["不应调用生成模型"])
    with (
        patch.object(nodes, "chat", side_effect=_chat_4c),
        patch.object(nodes, "rag_retrieve", side_effect=_ret_always_low),
        patch("app.llm.stream", side_effect=fake_stream_4c),
    ):
        out_4c = await graph.ainvoke(
            initial_state("公司2030年火星上市计划是什么"),
            config={"recursion_limit": 20},
        )

    # 满额 max_retry=2 -> 共 retrieve 3 次、expand_query 2 次、总步数 15 步
    ok_4c = (
        out_4c.get("retry") == settings.max_retry
        and len(ret_queries_4c) == settings.max_retry + 1
        and len(set(ret_queries_4c)) == settings.max_retry + 1  # 递进扩写，三次查询词互不重复
        and out_4c.get("answer") == REFUSAL_ANSWER
        and out_4c.get("citations") == []
        and len(stream_calls_4c) == 0
    )
    results.append(
        (
            "4c. 满额重试自动退出 + 递进扩写 + 低分硬拒答短路",
            ok_4c,
            f"retry={out_4c.get('retry')}/{settings.max_retry}, 总步数={len(out_4c.get('trace') or [])}, "
            f"3次检索词互异={len(set(ret_queries_4c)) == 3}, 拒答={out_4c.get('answer')!r}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
async def main() -> None:
    parser = argparse.ArgumentParser(description="D16 LangGraph 基础与图拓扑离线验收脚本")
    parser.add_argument("--show-mermaid", action="store_true", help="打印修正后的完整 Mermaid 图源码")
    args = parser.parse_args()

    print("=" * 94)
    print("D16 LangGraph 基础（State / Reducer / 节点 / 条件边 / 解耦重试环）离线验收测试")
    print("=" * 94)

    # D16 专注验证图拓扑、状态隔离与重试环（通过 Mock nodes.chat 断言节点调用次数与 Token 累加）；
    # D17 默认开启 hybrid 规则快车道、D19 默认开启 hybrid LLM 自反思扩写，会改变 nodes.chat 调用次数，
    # 因此这里固定以 route_strategy="llm"、expand_strategy="rule" 运行 D16 离线回归测试。
    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(settings, "expand_strategy", "rule"),
    ):
        c1 = run_check1_topology_and_mermaid()
        c2 = await run_check2_state_and_checkpointer()
        c3 = await run_check3_four_routes()
        c4 = await run_check4_retry_loop_decoupling()

    sections = [
        ("【验收 1 · 图拓扑编译、命名冲突复现与 Mermaid 修复（建议 1）】", c1),
        ("【验收 2 · State Reducer、增量累加与 Checkpointer 隔离（建议 2）】", c2),
        ("【验收 3 · 四条主干路线精确轨迹与短路保护（D16 基础流转）】", c3),
        ("【验收 4 · 解耦重试环（expand_query）与防漂移（建议 3）】", c4),
    ]

    for title, rows in sections:
        print(f"\n{title}")
        print(
            tabulate(
                [{"检查项": name, "状态": "PASS" if ok else "FAIL", "详情": detail} for name, ok, detail in rows],
                headers="keys",
                tablefmt="github",
            )
        )

    if args.show_mermaid:
        print("\n【修正后的 Mermaid 图源码（可直接贴到 mermaid.live 渲染）】")
        print(build_mermaid())

    summary = [
        (f"验收 1：图拓扑编译与 Mermaid 修复（{sum(ok for _, ok, _ in c1)}/{len(c1)}）", all(ok for _, ok, _ in c1)),
        (f"验收 2：State Reducer 与跨轮隔离（{sum(ok for _, ok, _ in c2)}/{len(c2)}）", all(ok for _, ok, _ in c2)),
        (f"验收 3：四条主干路线精确轨迹（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", all(ok for _, ok, _ in c3)),
        (f"验收 4：解耦重试环与防漂移（{sum(ok for _, ok, _ in c4)}/{len(c4)}）", all(ok for _, ok, _ in c4)),
    ]

    print("\n" + "=" * 94)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 94)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
