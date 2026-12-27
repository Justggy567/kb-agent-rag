"""D17 验收脚本：条件边 + 四分类混合路由（规则快车道 / Few-Shot LLM / 脏输出清洗 / 启发式兜底）。

用法：
    # 默认：跑全套 4 项验收（验收 1~3 离线 + 验收 4 真实 DeepSeek 对比 llm vs hybrid）
    python -m scripts.eval_d17_routing

    # 仅跑离线验收（验收 1~3，不连数据库、不消耗 DeepSeek Token）
    python -m scripts.eval_d17_routing --offline

    # 快速抽样在线实测（每类抽取若干条，或限制总条数）
    python -m scripts.eval_d17_routing --limit 12
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tabulate import tabulate

# 允许直接 `python scripts/eval_d17_routing.py` 或 `python -m scripts.eval_d17_routing` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes  # noqa: E402
from app.agent.graph import build_graph  # noqa: E402
from app.api.chat import initial_state  # noqa: E402
from app.config import settings  # noqa: E402

# 补充 6 条 direct 闲聊样例，与 scripts/qa.jsonl 的 34 条（kb 12 / sql 14 / both 8）拼成完整 40 题四分类集
# 注意：排除 qa.jsonl 中 6 条 unanswerable，因为“无法回答”是检索/生成层拒答能力，不属于四分类路由标签
DIRECT_CASES: list[dict] = [
    {"id": 101, "route": "direct", "q": "你好"},
    {"id": 102, "route": "direct", "q": "你好，请问你能帮我做什么？"},
    {"id": 103, "route": "direct", "q": "谢谢你！"},
    {"id": 104, "route": "direct", "q": "明白了，非常感谢"},
    {"id": 105, "route": "direct", "q": "你是谁？"},
    {"id": 106, "route": "direct", "q": "再见啦"},
]


def load_routing_cases(qa_path: Path) -> list[dict]:
    """加载四分类评测集：qa.jsonl 中的 kb/sql/both（34 题）+ direct（6 题）= 40 题。"""
    cases: list[dict] = []
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item.get("route") in ("kb", "sql", "both"):
            cases.append(item)
    cases.extend(DIRECT_CASES)
    return cases


# ---------------------------------------------------------------------------
# 验收 1（离线）：_clean_route() 脏输出清洗矩阵
# ---------------------------------------------------------------------------
def run_check1_clean_route() -> list[tuple[str, bool, str]]:
    """验证 LLM 常见脏输出清洗：标点/引号/Markdown/中文紧贴/单词内部防误切/多标签冲突拒判。"""
    matrix: list[tuple[str, str | None, str | None]] = [
        ("1a. 标准纯净标签（kb / SQL / both / direct）", "  SQL \n", "sql"),
        ("1b. 带中文句号/感叹号（sql。）", "sql。", "sql"),
        ("1c. 带反引号与 Markdown 粗体（**`both`**）", "**`both`**", "both"),
        ("1d. 带中英文引号（「direct」）", "「direct」", "direct"),
        ("1e. 中文紧贴标签（分类是sql。——验证非 \\b 负向环视）", "分类是sql。", "sql"),
        ("1f. 带前缀说明与换行（路由结果：kb\\n理由：询问规定）", "路由结果：kb\n理由：询问制度规定", "kb"),
        ("1g. Markdown 代码块包裹（```text\\nboth\\n```）", "```text\nboth\n```", "both"),
        ("1h. 重复同一标签可去重采信（sql\\nsql）", "sql\nsql", "sql"),
        ("1i. 英文词内子串防误切（mysql 数据库 -> None）", "mysql 数据库", None),
        ("1j. 英文词内子串防误切（bidirectional -> None）", "bidirectional", None),
        ("1k. 多标签互斥冲突拒判（不是 kb 而是 sql -> None）", "不是 kb 而是 sql", None),
        ("1l. 斜杠枚举冲突拒判（kb/both -> None）", "kb/both", None),
        ("1m. 空字符串与 None 安全返回 None", "", None),
    ]

    results: list[tuple[str, bool, str]] = []
    for title, raw, expect in matrix:
        got = nodes._clean_route(raw)
        ok = got == expect
        detail = f"raw={raw!r} -> {got!r}" if ok else f"raw={raw!r} 期望={expect!r} 实际={got!r}"
        results.append((title, ok, detail))

    # 额外验证 None 输入
    got_none = nodes._clean_route(None)
    results.append(
        (
            "1n. None 输入安全返回 None",
            got_none is None,
            f"raw=None -> {got_none!r}",
        )
    )
    return results


# ---------------------------------------------------------------------------
# 验收 2（离线）：高精确率规则快车道（零误杀 + 对抗边界题）
# ---------------------------------------------------------------------------
def run_check2_rule_precision(qa_path: Path) -> list[tuple[str, bool, str]]:
    """验证规则层核心原则：宁可返回 None 放行给 LLM，也绝不误杀！"""
    results: list[tuple[str, bool, str]] = []
    cases = load_routing_cases(qa_path)

    hits = 0
    correct = 0
    wrong_items: list[str] = []
    by_route_hits: Counter[str] = Counter()
    by_route_total: Counter[str] = Counter()

    for c in cases:
        expect = c["route"]
        by_route_total[expect] += 1
        got = nodes._rule_route(c["q"])
        if got is not None:
            hits += 1
            by_route_hits[expect] += 1
            if got == expect:
                correct += 1
            else:
                wrong_items.append(f"#{c['id']}({expect}->{got}): {c['q']}")

    precision = (correct / hits) if hits else 0.0
    coverage = hits / len(cases) if cases else 0.0

    # 2a. 精确率红线：40 题上只要规则短路，必须 100% 准确（0 错判）
    results.append(
        (
            "2a. 40 题规则快车道精确率必须 100%（零误杀红线）",
            hits > 0 and correct == hits,
            f"命中 {hits}/{len(cases)} 题（短路率 {coverage:.1%}），精确率 {precision:.1%}"
            + ("" if not wrong_items else f"，误判: {wrong_items}"),
        )
    )

    # 2b. 覆盖率检查：规则层应分流掉至少 50% 的确定性请求，真正起到降延迟省 Token 作用
    breakdown = ", ".join(f"{k}:{by_route_hits[k]}/{by_route_total[k]}" for k in ("kb", "sql", "both", "direct"))
    results.append(
        (
            "2b. 规则快车道分流覆盖率 >= 50%",
            coverage >= 0.50,
            f"短路率={coverage:.1%}（分类命中：{breakdown}）",
        )
    )

    # 2c. 对抗边界题：验证不会因为“你好/谢谢/最高/最长/毛利率/残缺追问”触发误判
    adversarial: list[tuple[str, str, set[str | None]]] = [
        ("2c-1. 礼貌前缀查数据不被误杀 direct", "你好，上个月的销售额是多少？", {"sql"}),
        ("2c-2. 感谢前缀查制度不被误杀 direct", "谢谢，再帮我查一下退货窗口", {"kb"}),
        ("2c-3. 制度题含“最长”不被误杀 both/sql", "退货窗口最长是多少天？", {"kb", None}),
        ("2c-4. 制度题含“最高”不被误杀 both/sql", "最高审批权限由谁负责？", {"kb", None}),
        ("2c-5. “按什么标准”发问不被误杀 both", "客户等级是按什么标准划分的？", {"kb"}),
        ("2c-6. 无成本指标“毛利率”不误短路 sql", "各品类的毛利率是多少？", {None}),
        ("2c-7. 跨边界词“再订货点”交 LLM 细判", "低于再订货点的商品里，库存量最低的是哪个？", {None}),
        ("2c-8. 多轮残缺省略交 LLM 结合历史", "那上个月呢？", {None}),
    ]
    for title, q, allowed in adversarial:
        got = nodes._rule_route(q)
        ok = got in allowed
        results.append(
            (
                title,
                ok,
                f"got={got!r}（允许={sorted(str(x) for x in allowed)}）",
            )
        )

    return results


# ---------------------------------------------------------------------------
# 验收 3（离线）：条件边四分类端到端流转 + 策略开关 + 故障降级
# ---------------------------------------------------------------------------
async def run_check3_graph_and_fallback() -> list[tuple[str, bool, str]]:
    """通过 Mock 底层 IO，验证 hybrid/llm 策略、脏输出恢复、LLM 崩溃启发式兜底与条件边分流。"""
    results: list[tuple[str, bool, str]] = []
    graph = build_graph(checkpointer=None)

    def _fake_chunk(score: float = 0.9) -> dict:
        return {
            "chunk_id": 1,
            "doc_id": 1,
            "doc_name": "制度手册.pdf",
            "page_no": 5,
            "section_path": "第十条",
            "content": "第十条 测试制度条款。",
            "score": score,
        }

    def _fake_sql_ok() -> dict:
        return {
            "ok": True,
            "metric": {"code": "gmv", "name": "销售额", "unit": "元"},
            "sql": "SELECT 1 LIMIT 5",
            "chart": "bar",
            "columns": ["品类", "销售额"],
            "rows": [{"品类": "饮料", "销售额": 1000.0}],
            "range": ("2026-11-01", "2026-11-30"),
            "usage": {"token_in": 15, "token_out": 8},
        }

    async def _fake_stream(_messages: list[dict], **_kw):
        yield {"delta": "测试回答[1]。"}
        yield {"usage": {"token_in": 20, "token_out": 10}}

    # 3a. hybrid 模式下，确定性题走规则快车道（0 次路由 LLM 调用，route_source='rule'，SSE 带 source）
    llm_calls_3a = 0
    events_3a: list[dict] = []

    async def _chat_should_not_be_called(_p: str, **_kw):
        nonlocal llm_calls_3a
        llm_calls_3a += 1
        return "kb", {"token_in": 10, "token_out": 1}

    with (
        patch.object(settings, "route_strategy", "hybrid"),
        patch.object(nodes, "chat", side_effect=_chat_should_not_be_called),
        patch.object(nodes.metric_tool, "run", return_value=_fake_sql_ok()),
        patch("app.llm.stream", side_effect=_fake_stream),
    ):
        out_3a = await graph.ainvoke(
            initial_state("上个月销售额最高的 5 个品类"),
            config={"configurable": {"emit": events_3a.append}, "recursion_limit": 20},
        )
    route_evt_3a = next((e for e in events_3a if e.get("type") == "route"), {})
    ok_3a = (
        out_3a.get("route") == "sql"
        and out_3a.get("route_source") == "rule"
        and llm_calls_3a == 0
        and route_evt_3a.get("source") == "rule"
        and "text2sql" in (out_3a.get("trace") or [])
    )
    results.append(
        (
            "3a. hybrid 规则快车道 0 Token 短路并正确经条件边进 text2sql",
            ok_3a,
            f"route={out_3a.get('route')}, source={out_3a.get('route_source')}, llm_calls={llm_calls_3a}",
        )
    )

    # 3b. 模糊题放行给 LLM，且 LLM 返回脏输出 "分类是sql。" 时经 _clean_route 成功路由到 text2sql
    llm_calls_3b = 0

    async def _chat_dirty_sql(_p: str, **_kw):
        nonlocal llm_calls_3b
        llm_calls_3b += 1
        return "分类是sql。", {"token_in": 18, "token_out": 4}

    with (
        patch.object(settings, "route_strategy", "hybrid"),
        patch.object(nodes, "chat", side_effect=_chat_dirty_sql),
        patch.object(nodes.metric_tool, "run", return_value=_fake_sql_ok()),
        patch("app.llm.stream", side_effect=_fake_stream),
    ):
        out_3b = await graph.ainvoke(
            initial_state("现在有多少商品库存低于再订货点？"),
            config={"recursion_limit": 20},
        )
    ok_3b = (
        out_3b.get("route") == "sql"
        and out_3b.get("route_source") == "llm"
        and llm_calls_3b == 1
        and "text2sql" in (out_3b.get("trace") or [])
    )
    results.append(
        (
            "3b. 边界题放行 LLM + 脏输出「分类是sql。」清洗后准确分流",
            ok_3b,
            f"route={out_3b.get('route')}, source={out_3b.get('route_source')}, llm_calls={llm_calls_3b}",
        )
    )

    # 3c. llm 模式下 LLM 抛出网络超时，启发式兜底仍能把 SQL 问题救回 sql（不再无脑退回 kb）
    async def _chat_boom(_p: str, **_kw):
        raise RuntimeError("simulated timeout")

    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(nodes, "chat", side_effect=_chat_boom),
        patch.object(nodes.metric_tool, "run", return_value=_fake_sql_ok()),
        patch("app.llm.stream", side_effect=_fake_stream),
    ):
        out_3c = await graph.ainvoke(
            initial_state("上个月销售额最高的 5 个品类"),
            config={"recursion_limit": 20},
        )
    ok_3c = (
        out_3c.get("route") == "sql"
        and out_3c.get("route_source") == "fallback"
        and "text2sql" in (out_3c.get("trace") or [])
    )
    results.append(
        (
            "3c. LLM 超时故障时启用启发式兜底（SQL 题救回 sql，不 500）",
            ok_3c,
            f"route={out_3c.get('route')}, source={out_3c.get('route_source')}, trace={out_3c.get('trace')}",
        )
    )

    # 3d. llm 模式下 LLM 输出多标签冲突 "kb 或 both"，触发启发式兜底到 both 并串联 retrieve -> text2sql
    async def _chat_ambiguous(_p: str, **_kw):
        return "可能是 kb 或 both", {"token_in": 18, "token_out": 6}

    async def _fake_retrieve(_q: str, top_k: int = 6):
        return [_fake_chunk(0.91)]

    with (
        patch.object(settings, "route_strategy", "llm"),
        patch.object(nodes, "chat", side_effect=_chat_ambiguous),
        patch.object(nodes, "rag_retrieve", side_effect=_fake_retrieve),
        patch.object(nodes.metric_tool, "run", return_value=_fake_sql_ok()),
        patch("app.llm.stream", side_effect=_fake_stream),
    ):
        out_3d = await graph.ainvoke(
            initial_state("按折扣审批规范，哪些订单的折扣需要总监审批？"),
            config={"recursion_limit": 20},
        )
    ok_3d = (
        out_3d.get("route") == "both"
        and out_3d.get("route_source") == "fallback"
        and "retrieve" in (out_3d.get("trace") or [])
        and "text2sql" in (out_3d.get("trace") or [])
    )
    results.append(
        (
            "3d. LLM 输出互斥冲突标签时启发式兜底 both 并完整串联双路",
            ok_3d,
            f"route={out_3d.get('route')}, source={out_3d.get('route_source')}, trace={out_3d.get('trace')}",
        )
    )

    # 3e. route_selector 面对非法脏 state 永不抛 KeyError，安全兜底 kb
    bad_sel = nodes.route_selector({"route": "unknown_route"})  # type: ignore[typeddict-item]
    results.append(
        (
            "3e. route_selector 非法值防御（安全退回 kb 不抛 KeyError）",
            bad_sel == "kb",
            f"route_selector({{'route': 'unknown_route'}}) -> {bad_sel!r}",
        )
    )

    return results


# ---------------------------------------------------------------------------
# 验收 4（在线）：真实 DeepSeek 四分类评测 & llm vs hybrid 消融对照
# ---------------------------------------------------------------------------
async def _eval_strategy_online(cases: list[dict], strategy: str) -> dict:
    """用真实 DeepSeek 对给定策略逐题跑 nodes.route()，统计准确率、短路率、耗时与 Token。"""
    records: list[dict] = []
    with patch.object(settings, "route_strategy", strategy):
        for c in cases:
            state = initial_state(c["q"], "")
            state["rewritten"] = c["q"]
            t0 = time.perf_counter()
            out = await nodes.route(state, config={})
            ms = int((time.perf_counter() - t0) * 1000)
            usage = out.get("usage") or {}
            records.append(
                {
                    "id": c["id"],
                    "q": c["q"],
                    "expect": c["route"],
                    "actual": out.get("route"),
                    "source": out.get("route_source"),
                    "ok": out.get("route") == c["route"],
                    "ms": ms,
                    "token_in": usage.get("token_in", 0),
                    "token_out": usage.get("token_out", 0),
                }
            )

    n = len(records)
    acc = sum(r["ok"] for r in records) / n if n else 0.0
    rule_cnt = sum(1 for r in records if r["source"] == "rule")
    llm_cnt = sum(1 for r in records if r["source"] == "llm")
    fb_cnt = sum(1 for r in records if r["source"] == "fallback")
    avg_ms = sum(r["ms"] for r in records) / n if n else 0.0
    tot_in = sum(r["token_in"] for r in records)
    tot_out = sum(r["token_out"] for r in records)

    per_class: dict[str, tuple[int, int]] = {}
    for cls in ("kb", "sql", "both", "direct"):
        sub = [r for r in records if r["expect"] == cls]
        per_class[cls] = (sum(r["ok"] for r in sub), len(sub))

    return {
        "strategy": strategy,
        "n": n,
        "acc": acc,
        "rule_cnt": rule_cnt,
        "llm_cnt": llm_cnt,
        "fb_cnt": fb_cnt,
        "avg_ms": avg_ms,
        "tot_in": tot_in,
        "tot_out": tot_out,
        "per_class": per_class,
        "wrong": [r for r in records if not r["ok"]],
    }


async def run_check4_online_ablation(qa_path: Path, limit: int = 0) -> tuple[list[tuple[str, bool, str]], dict, dict]:
    """在线对比纯 LLM（llm）与混合策略（hybrid）在真实 DeepSeek 上的准确率、耗时与 Token 消耗。"""
    cases = load_routing_cases(qa_path)
    if limit > 0:
        # 抽样时按比例覆盖四类，避免只抽到前面的 kb 题
        buckets: dict[str, list[dict]] = {"kb": [], "sql": [], "both": [], "direct": []}
        for c in cases:
            buckets[c["route"]].append(c)
        sampled: list[dict] = []
        idx = 0
        while len(sampled) < min(limit, len(cases)):
            added = False
            for cls in ("kb", "sql", "both", "direct"):
                if idx < len(buckets[cls]) and len(sampled) < limit:
                    sampled.append(buckets[cls][idx])
                    added = True
            if not added:
                break
            idx += 1
        cases = sampled

    llm_stat = await _eval_strategy_online(cases, "llm")
    hyb_stat = await _eval_strategy_online(cases, "hybrid")

    results: list[tuple[str, bool, str]] = [
        (
            f"4a. 纯 LLM（Few-Shot）路由准确率 >= 80%（共 {llm_stat['n']} 题）",
            llm_stat["acc"] >= 0.80,
            f"准确率={llm_stat['acc']:.1%}，平均耗时={llm_stat['avg_ms']:.0f}ms，"
            f"总Token={llm_stat['tot_in']}+{llm_stat['tot_out']}",
        ),
        (
            f"4b. 混合策略（hybrid）路由准确率 >= 80%（目标 >= 90%，共 {hyb_stat['n']} 题）",
            hyb_stat["acc"] >= 0.80,
            f"准确率={hyb_stat['acc']:.1%}，规则短路={hyb_stat['rule_cnt']}/{hyb_stat['n']}，"
            f"平均耗时={hyb_stat['avg_ms']:.0f}ms，总Token={hyb_stat['tot_in']}+{hyb_stat['tot_out']}",
        ),
        (
            "4c. 混合策略显著节省 Token 且未劣化准确率",
            hyb_stat["tot_in"] < llm_stat["tot_in"] and hyb_stat["acc"] >= llm_stat["acc"] - 0.05,
            f"输入Token下降 {(1 - hyb_stat['tot_in'] / max(llm_stat['tot_in'], 1)):.1%}，"
            f"平均耗时 {llm_stat['avg_ms']:.0f}ms -> {hyb_stat['avg_ms']:.0f}ms",
        ),
    ]
    return results, llm_stat, hyb_stat


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
async def main() -> None:
    parser = argparse.ArgumentParser(description="D17 条件边与四分类混合路由验收脚本")
    parser.add_argument("--qa", type=Path, default=Path("scripts/qa.jsonl"), help="测试集路径")
    parser.add_argument("--offline", action="store_true", help="仅跑离线验收（验收 1~3，不调用 DeepSeek）")
    parser.add_argument("--limit", type=int, default=0, help="在线验收抽样题数（0 表示全量 40 题）")
    args = parser.parse_args()

    print("=" * 94)
    print("D17 条件边 + 四分类混合路由（规则快车道 / Few-Shot LLM / 脏输出清洗 / 启发式兜底）验收测试")
    print("=" * 94)

    c1 = run_check1_clean_route()
    c2 = run_check2_rule_precision(args.qa)
    c3 = await run_check3_graph_and_fallback()

    sections: list[tuple[str, list[tuple[str, bool, str]]]] = [
        ("【验收 1 · _clean_route() 脏输出容错清洗（离线）】", c1),
        ("【验收 2 · 高精确率规则快车道与反误杀边界（离线）】", c2),
        ("【验收 3 · 条件边端到端流转与故障降级（离线）】", c3),
    ]

    llm_stat = hyb_stat = None
    c4: list[tuple[str, bool, str]] = []
    if not args.offline:
        c4, llm_stat, hyb_stat = await run_check4_online_ablation(args.qa, limit=args.limit)
        sections.append(("【验收 4 · 真实 DeepSeek 四分类实测与 llm vs hybrid 消融对照（在线）】", c4))

    for title, rows in sections:
        print(f"\n{title}")
        print(
            tabulate(
                [{"检查项": name, "状态": "PASS" if ok else "FAIL", "详情": detail} for name, ok, detail in rows],
                headers="keys",
                tablefmt="github",
            )
        )

    if llm_stat and hyb_stat:
        print("\n【在线消融对比表（可直接写进 D17 笔记与 D24 报告）】")
        compare_rows = []
        for st in (llm_stat, hyb_stat):
            cls_str = " / ".join(
                f"{cls}:{st['per_class'][cls][0]}/{st['per_class'][cls][1]}"
                for cls in ("kb", "sql", "both", "direct")
            )
            compare_rows.append(
                {
                    "策略": st["strategy"],
                    "路由准确率": f"{st['acc']:.1%}",
                    "分类明细": cls_str,
                    "来源分布(rule/llm/fb)": f"{st['rule_cnt']}/{st['llm_cnt']}/{st['fb_cnt']}",
                    "平均耗时(ms)": f"{st['avg_ms']:.0f}",
                    "总Token(in+out)": f"{st['tot_in']}+{st['tot_out']}",
                }
            )
        print(tabulate(compare_rows, headers="keys", tablefmt="github"))

        for st in (llm_stat, hyb_stat):
            if st["wrong"]:
                print(f"\n[{st['strategy']}] 错判明细（共 {len(st['wrong'])} 题）：")
                for w in st["wrong"]:
                    print(f"  - #{w['id']} [{w['source']}] 期望={w['expect']} 实际={w['actual']} | {w['q']}")

    summary = [
        (f"验收 1：_clean_route 脏输出清洗（{sum(ok for _, ok, _ in c1)}/{len(c1)}）", all(ok for _, ok, _ in c1)),
        (f"验收 2：高精确率规则快车道（{sum(ok for _, ok, _ in c2)}/{len(c2)}）", all(ok for _, ok, _ in c2)),
        (f"验收 3：条件边与故障降级（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", all(ok for _, ok, _ in c3)),
    ]
    if not args.offline:
        summary.append(
            (f"验收 4：DeepSeek 在线四分类与消融对照（{sum(ok for _, ok, _ in c4)}/{len(c4)}）", all(ok for _, ok, _ in c4))
        )

    print("\n" + "=" * 94)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 94)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
