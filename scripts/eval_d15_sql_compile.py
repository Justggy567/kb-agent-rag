"""D15 / M2 验收脚本：时间解析 + SQL 确定性编译 + 缺参追问 + 端到端自然语言查库实测。

用法：
    # 默认：跑全套 4 项验收（含真实 DeepSeek 槽位抽取 + 只读 PostgreSQL 实跑 M2 闭环）
    python -m scripts.eval_d15_sql_compile

    # 仅跑离线单元测试（验收 1 ~ 3，不连数据库、不消耗 LLM Token）
    python -m scripts.eval_d15_sql_compile --offline
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import date
from pathlib import Path

from tabulate import tabulate

# 允许直接 `python scripts/eval_d15_sql_compile.py` 或 `python -m scripts.eval_d15_sql_compile` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes  # noqa: E402
from app.agent.tools import metric_tool, sql_guard  # noqa: E402
from app.db import close_pool, init_pool  # noqa: E402
from app.semantic.metrics import (  # noqa: E402
    METRIC_BY_CODE,
    METRICS,
    Metric,
    normalize_filter_value,
    validate_metrics,
)


def run_check1_time_parser() -> list[tuple[str, bool, str]]:
    """验收 1：时间解析矩阵（自然月、跨年、闰年、中文数字、区间防截断、非法日期容错）。"""
    ref = date(2026, 12, 27)
    cases: list[tuple[str, str, date, tuple[date, date] | None]] = [
        # 1) 上个月：自然月（常规 / 跨年1月 / 闰年2月）
        ("1a. 上个月（常规月）", "上个月销售额最高的 5 个品类", date(2026, 11, 15), (date(2026, 10, 1), date(2026, 10, 31))),
        ("1b. 上月（1月跨年回退去年12月）", "上月订单数", date(2026, 1, 10), (date(2025, 12, 1), date(2025, 12, 31))),
        ("1c. 上个月（闰年3月回退29天）", "上个月客单价", date(2024, 3, 10), (date(2024, 2, 1), date(2024, 2, 29))),
        # 2) 近 N 个月/周/天：修复“近3个月跨4个月”Bug + 支持中文数字
        ("1d. 近三个月（中文数字，严格含本月3个月）", "近三个月销售额趋势", ref, (date(2026, 10, 1), ref)),
        ("1e. 近 3 个月（阿拉伯数字，含空白）", "近 3 个月每个月的销售额趋势", ref, (date(2026, 10, 1), ref)),
        ("1f. 近 1 个月（等于本月1号至今天）", "近1个月订单量", ref, (date(2026, 12, 1), ref)),
        ("1g. 过去七天（中文数字）", "过去七天销售额", ref, (date(2026, 12, 21), ref)),
        ("1h. 近两周（中文数字）", "近两周发货时长", ref, (date(2026, 12, 14), ref)),
        # 3) 本周期与季度
        ("1i. 本月（MTD 口径）", "本月销售额", ref, (date(2026, 12, 1), ref)),
        ("1j. 今年（YTD 口径）", "今年运费合计", ref, (date(2026, 1, 1), ref)),
        ("1k. 去年（完整自然年）", "去年销售额", ref, (date(2025, 1, 1), date(2025, 12, 31))),
        ("1l. 上季度（常规 Q4->Q3）", "上季度订单数", ref, (date(2026, 7, 1), date(2026, 9, 30))),
        ("1m. 上季度（Q1跨年->去年Q4）", "上季度销售额", date(2026, 2, 10), (date(2025, 10, 1), date(2025, 12, 31))),
        ("1n. 显式季度 2026年Q3", "2026年Q3销售额", ref, (date(2026, 7, 1), date(2026, 9, 30))),
        ("1o. 显式季度 2026年二季度", "2026年二季度运费", ref, (date(2026, 4, 1), date(2026, 6, 30))),
        # 4) 双端区间防误截断
        ("1p. 年月区间防截断：2026年8月到10月", "2026年8月到10月订单数", ref, (date(2026, 8, 1), date(2026, 10, 31))),
        ("1q. 跨年年月区间：2025年11月到2026年2月", "2025年11月到2026年2月销售额", ref, (date(2025, 11, 1), date(2026, 2, 28))),
        ("1r. 年份区间：2025年到2026年", "2025年到2026年销售额", ref, (date(2025, 1, 1), date(2026, 12, 31))),
        ("1s. 显式日期区间：2026-08-01至2026-10-15", "2026-08-01至2026-10-15销量", ref, (date(2026, 8, 1), date(2026, 10, 15))),
        # 5) 单月 / 单年 / 单边开放不误截断
        ("1t. 单月：2026年8月", "2026 年 8 月的运费合计是多少？", ref, (date(2026, 8, 1), date(2026, 8, 31))),
        ("1u. 单边开放不误判：2026年以后", "2026年以后的销售额", ref, None),
        # 6) 非法日期边界不崩溃且不误落单年分支
        ("1v. 非法月份：2026年13月 -> None", "2026年13月销售额", ref, None),
        ("1w. 非法区间：2026年8月到13月 -> None", "2026年8月到13月销售额", ref, None),
        ("1x. 非法天数：近0天 -> None", "近0天销售额", ref, None),
        ("1y. 反序日期区间 -> None", "2026-10-01到2026-08-01销售额", ref, None),
    ]

    results: list[tuple[str, bool, str]] = []
    for title, q, today_val, expect in cases:
        try:
            got = metric_tool.resolve_time_hint(q, today=today_val)
            ok = got == expect
            detail = f"got={got}" if ok else f"expect={expect}, got={got}"
        except Exception as exc:
            ok = False
            detail = f"抛异常：{type(exc).__name__}: {exc}"
        results.append((title, ok, detail))
    return results


def run_check2_compile_sql() -> list[tuple[str, bool, str]]:
    """验收 2：SQL 编译边界（单边时间、升序、维度去重、中英映射、多值 IN、趋势不截断）+ AST 全通。"""
    results: list[tuple[str, bool, str]] = []
    gmv = METRIC_BY_CODE["gmv"]
    stock = METRIC_BY_CODE["stock_qty"]

    # 2a. 双边半开区间 + Top5 + AST 校验
    sql_a = metric_tool.compile_sql(
        gmv, ["品类"], date(2026, 11, 1), date(2026, 11, 30), {}, limit=5
    )
    g_a = sql_guard.validate(sql_a)
    ok_a = (
        "o.order_date >= DATE '2026-11-01'" in sql_a
        and "o.order_date < DATE '2026-11-30' + INTERVAL '1 day'" in sql_a
        and 'ORDER BY "指标值" DESC NULLS LAST' in sql_a
        and "LIMIT 5" in sql_a
        and bool(g_a.tables)
    )
    results.append(("2a. 标准 Top5 + 左闭右开区间 + AST 校验", ok_a, f"tables={len(g_a.tables)} limit_clamped={g_a.limit_clamped}"))

    # 2b. 单边 start / 单边 end / 反序报错
    sql_start = metric_tool.compile_sql(gmv, ["区域"], date(2026, 6, 1), None)
    sql_end = metric_tool.compile_sql(gmv, ["区域"], None, date(2026, 10, 31))
    sql_guard.validate(sql_start)
    sql_guard.validate(sql_end)
    bad_range_caught = False
    try:
        metric_tool.compile_sql(gmv, ["区域"], date(2026, 10, 1), date(2026, 8, 1))
    except ValueError:
        bad_range_caught = True
    ok_b = (
        ">= DATE '2026-06-01'" in sql_start
        and "+ INTERVAL '1 day'" not in sql_start
        and "< DATE '2026-10-31' + INTERVAL '1 day'" in sql_end
        and ">=" not in sql_end
        and bad_range_caught
    )
    results.append(("2b. 单边时间（仅 start / 仅 end）与反序校验", ok_b, f"bad_range_caught={bad_range_caught}"))

    # 2c. 升序排序（最低/最少）+ 恶意 sort 注入免疫
    sql_asc = metric_tool.compile_sql(stock, ["商品"], None, None, limit=5, sort="asc")
    sql_evil_sort = metric_tool.compile_sql(
        stock, ["商品"], None, None, limit=5, sort="asc; DROP TABLE nw.orders"
    )
    sql_guard.validate(sql_asc)
    sql_guard.validate(sql_evil_sort)
    ok_c = (
        'ORDER BY "指标值" ASC NULLS LAST' in sql_asc
        and 'ORDER BY "指标值" DESC NULLS LAST' in sql_evil_sort
        and "DROP" not in sql_evil_sort.upper()
    )
    results.append(("2c. 升序 sort='asc' 支持与恶意 sort 参数防御", ok_c, "ASC 生效 & 非法 sort 回落 DESC"))

    # 2d. 维度去重 + 越权维度过滤
    sql_dedup = metric_tool.compile_sql(gmv, ["品类", "品类", "承运商", "火星维度"], None, None)
    sql_guard.validate(sql_dedup)
    ok_d = sql_dedup.count('AS "品类"') == 1 and "承运商" not in sql_dedup and "GROUP BY 1" in sql_dedup
    results.append(("2d. 维度保序去重与白名单过滤", ok_d, "重复/非法维度已清理"))

    # 2e. 筛选值中英文映射 + 多值列表 IN + 单引号转义
    sql_filter = metric_tool.compile_sql(
        gmv,
        ["城市"],
        date(2026, 8, 1),
        date(2026, 8, 31),
        filters={
            "品类": "饮料",
            "国家": "法国",
            "区域": ["华东", "北美区"],
            "客户": "O'Reilly",
        },
    )
    sql_guard.validate(sql_filter)
    ok_e = (
        "c.category_name = 'Beverages'" in sql_filter
        and "cu.country = 'France'" in sql_filter
        and "cu.region_group IN ('华东区', '北美区')" in sql_filter
        and "cu.company_name = 'O''Reilly'" in sql_filter
        and normalize_filter_value("预警等级", "红色") == "红色预警"
    )
    results.append(("2e. 中英文筛选值规范化 + 多值 IN + 单引号转义", ok_e, "Beverages / France / IN / O''Reilly 均命中"))

    # 2f. 时间趋势默认 limit 不截断 12 个月 + 脏 limit 容错
    sql_trend = metric_tool.compile_sql(gmv, ["月份"], date(2025, 1, 1), date(2025, 12, 31), limit=None)
    sql_dirty_lim = metric_tool.compile_sql(gmv, ["品类"], None, None, limit="top7")  # type: ignore[arg-type]
    sql_all_lim = metric_tool.compile_sql(gmv, ["品类"], None, None, limit="all")  # type: ignore[arg-type]
    sql_guard.validate(sql_trend)
    sql_guard.validate(sql_dirty_lim)
    sql_guard.validate(sql_all_lim)
    ok_f = (
        "ORDER BY 1 ASC" in sql_trend
        and f"LIMIT {metric_tool.DEFAULT_TREND_LIMIT}" in sql_trend
        and "LIMIT 7" in sql_dirty_lim
        and f"LIMIT {metric_tool.DEFAULT_RANK_LIMIT}" in sql_all_lim
    )
    results.append(("2f. 月度趋势默认 LIMIT 36 防截断 + 脏 limit 容错", ok_f, f"trend={metric_tool.DEFAULT_TREND_LIMIT}, top7->7, all->10"))

    return results


def run_check3_clarify_and_schema() -> list[tuple[str, bool, str]]:
    """验收 3：required_params 校验与缺参数追问策略（兼顾 D15 追问与 D24 单轮评测集）。"""
    results: list[tuple[str, bool, str]] = []
    gmv = METRIC_BY_CODE["gmv"]
    stock = METRIC_BY_CODE["stock_qty"]

    # 3a. 12 个内置指标 required_params 校验 + 负例拦截（product 域错配 date）
    errs_ok = validate_metrics(METRICS)
    bad_prod = Metric(
        code="bad_prod_date",
        name="错配时间参数",
        aliases=[],
        domain="product",
        expr="COUNT(*)",
        allowed_dims=["品类"],
        required_params=["date"],
    )
    bad_errs = validate_metrics([bad_prod])
    ok_a = not errs_ok and any("无时间列" in e for e in bad_errs)
    results.append(("3a. required_params 静态合法性校验与负例拦截", ok_a, f"builtin_errs={errs_ok} | caught={len(bad_errs)}"))

    # 3b. 裸问（无时间、无维度、无全量词）-> 触发追问
    m_bare = metric_tool.check_missing_params(gmv, question="销售额是多少？", dims=[], start=None, end=None)
    clarify_text = metric_tool.build_clarify_question(gmv, m_bare)
    ok_b = m_bare == ["date"] and "哪段时间" in clarify_text and "销售额" in clarify_text
    results.append(("3b. 裸问'销售额是多少？' -> 缺失 date 并生成追问", ok_b, clarify_text))

    # 3c. 带时间 / 显式全量词 -> 不触发追问
    m_dated = metric_tool.check_missing_params(
        gmv, question="上个月销售额是多少？", dims=[], start=date(2026, 11, 1), end=date(2026, 11, 30)
    )
    m_all = metric_tool.check_missing_params(gmv, question="历史累计销售额是多少？", dims=[], start=None, end=None)
    ok_c = m_dated == [] and m_all == []
    results.append(("3c. 带时间或显式全量词 -> 放行不追问", ok_c, f"dated={m_dated}, all_time={m_all}"))

    # 3d. 带维度榜单（如 qa.jsonl 第17题）默认放行，strict=True 严格模式追问
    m_rank_default = metric_tool.check_missing_params(
        gmv, question="各区域的销售额排名", dims=["区域"], start=None, end=None, strict=False
    )
    m_rank_strict = metric_tool.check_missing_params(
        gmv, question="各区域的销售额排名", dims=["区域"], start=None, end=None, strict=True
    )
    ok_d = m_rank_default == [] and m_rank_strict == ["date"]
    results.append(("3d. 榜单默认放行（护 D24 评测）+ strict=True 严格追问", ok_d, f"default={m_rank_default}, strict={m_rank_strict}"))

    # 3e. product 域快照指标永远不因缺时间触发追问
    m_prod = metric_tool.check_missing_params(
        stock, question="库存量是多少？", dims=[], start=None, end=None, strict=True
    )
    ok_e = m_prod == []
    results.append(("3e. product 域快照指标无时间列 -> 严格模式也不追问", ok_e, f"missing={m_prod}"))

    return results


async def run_check4_e2e_online() -> tuple[list[dict], list[tuple[str, bool, str]]]:
    """验收 4：M2 端到端实测（真实 DeepSeek 槽位抽取 + SQL 编译 + AST 校验 + nw_readonly 实跑）。"""
    # 固定基准日期为 2026-12-27（与当前环境一致，确保“上月=2026-11”恒定可复现）
    demo_today = date(2026, 12, 27)
    rows_out: list[dict] = []
    checks: list[tuple[str, bool, str]] = []

    await init_pool()
    try:
        e2e_cases = [
            {
                "id": "4a",
                "title": "核心验收：上月销售额 Top5 品类",
                "q": "上月销售额最高的 5 个品类",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "gmv"
                    and r.get("dims") == ["品类"]
                    and r.get("range") == ["2026-11-01", "2026-11-30"]
                    and 1 <= len(r.get("rows") or []) <= 5
                    and (r.get("usage") or {}).get("token_in", 0) > 0
                ),
            },
            {
                "id": "4b",
                "title": "中文数字趋势：近三个月每月销售额",
                "q": "近三个月每个月的销售额趋势",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "gmv"
                    and r.get("dims") == ["月份"]
                    and r.get("chart") == "line"
                    and r.get("range") == ["2026-10-01", "2026-12-27"]
                    and len(r.get("rows") or []) >= 1
                ),
            },
            {
                "id": "4c",
                "title": "升序查询：库存量最低的 5 个商品",
                "q": "库存量最低的 5 个商品",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "stock_qty"
                    and r.get("sort") == "asc"
                    and len(r.get("rows") or []) == 5
                    and float(r["rows"][0]["指标值"]) <= float(r["rows"][-1]["指标值"])
                ),
            },
            {
                "id": "4d",
                "title": "中英筛选映射：2026年8月饮料品类销售额",
                "q": "2026年8月饮料品类的销售额是多少？",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "gmv"
                    and "'Beverages'" in (r.get("sql") or "")
                    and len(r.get("rows") or []) == 1
                    and r["rows"][0].get("指标值") is not None
                    and float(r["rows"][0]["指标值"]) > 0
                ),
            },
            {
                "id": "4e",
                "title": "榜单不误追问：各区域的销售额排名",
                "q": "各区域的销售额排名",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "gmv"
                    and r.get("dims") == ["区域"]
                    and len(r.get("rows") or []) >= 3
                ),
            },
            {
                "id": "4f",
                "title": "区间防截断：2026年8月到10月订单数",
                "q": "2026年8月到10月的订单数是多少？",
                "expect_ok": True,
                "verify": lambda r: (
                    r.get("ok") is True
                    and (r.get("metric") or {}).get("code") == "order_cnt"
                    and r.get("range") == ["2026-08-01", "2026-10-31"]
                    and len(r.get("rows") or []) == 1
                    and int(float(r["rows"][0]["指标值"])) > 100
                ),
            },
            {
                "id": "4g",
                "title": "缺参追问闭环：裸问'销售额是多少？'",
                "q": "销售额是多少？",
                "expect_ok": False,
                "verify": lambda r: (
                    r.get("ok") is False
                    and r.get("need_clarify") is True
                    and r.get("missing") == ["date"]
                    and bool(r.get("clarify_question"))
                    and "sql" not in r
                ),
            },
        ]

        core_demo_result: dict | None = None
        for case in e2e_cases:
            res = await metric_tool.run(case["q"], today=demo_today)
            if case["id"] == "4a":
                core_demo_result = res
            passed = bool(case["verify"](res))
            usage = res.get("usage") or {}

            if res.get("ok"):
                preview = metric_tool.summarize_rows(res, max_rows=2).replace("\n", " // ")
            elif res.get("need_clarify"):
                preview = f"[追问] {res.get('clarify_question')}"
            else:
                preview = f"[错误] {res.get('error')}"

            rows_out.append({
                "用例": f"{case['id']}. {case['title']}",
                "状态": "PASS" if passed else "FAIL",
                "指标": (res.get("metric") or {}).get("code", "-"),
                "区间": str(res.get("range") or "-"),
                "行数": len(res.get("rows") or []) if res.get("ok") else "-",
                "Token(in/out)": f"{usage.get('token_in', 0)}/{usage.get('token_out', 0)}",
                "结果摘要": preview[:68],
            })
            checks.append((f"{case['id']}. {case['title']}", passed, preview[:90]))

        # 4h. Agent nodes.text2sql + nodes.generate 追问与 usage 透传验证
        events: list[dict] = []
        state = {
            "query": "销售额是多少？",
            "rewritten": "销售额是多少？",
            "route": "sql",
            "usage": {"token_in": 0, "token_out": 0},
            "timings": {},
        }
        cfg = {"configurable": {"emit": events.append}}
        sql_update = await nodes.text2sql(state, cfg)
        merged_state = {**state, **sql_update}
        gen_update = await nodes.generate(merged_state, cfg)
        node_ok = (
            bool(sql_update.get("clarify_question"))
            and (sql_update.get("usage") or {}).get("token_in", 0) > 0
            and any(e.get("type") == "clarify" for e in events)
            and gen_update.get("answer") == sql_update.get("clarify_question")
        )
        checks.append((
            "4h. Agent 节点联动：clarify 短路反问 + usage 累计透传",
            node_ok,
            f"events={[e.get('type') for e in events]} usage={sql_update.get('usage')}",
        ))

        if core_demo_result and core_demo_result.get("ok"):
            print("\n【M2 里程碑演示输出 · 上月销售额最高的 5 个品类】")
            print("生成 SQL（经 sql_guard 校验）：")
            print(core_demo_result["sql"])
            print("\n只读库实跑结果：")
            print(metric_tool.summarize_rows(core_demo_result, max_rows=5))
    finally:
        await close_pool()

    return rows_out, checks


async def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="D15 / M2 SQL 编译与时间解析验收测试")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="仅跑离线单元测试（时间解析 / SQL 编译 / 缺参追问），不连数据库也不调 LLM",
    )
    args = parser.parse_args()

    print("=" * 92)
    print(f"D15 / M2 SQL 编译与时间解析验收测试 | mode={'offline' if args.offline else 'full'}")
    print("=" * 92)

    c1 = run_check1_time_parser()
    c2 = run_check2_compile_sql()
    c3 = run_check3_clarify_and_schema()

    print(f"\n【验收 1 · 时间解析矩阵（共 {len(c1)} 条用例）】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c1],
            headers="keys",
            tablefmt="github",
        )
    )

    print(f"\n【验收 2 · SQL 确定性编译 + AST 联动（共 {len(c2)} 项）】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c2],
            headers="keys",
            tablefmt="github",
        )
    )

    print(f"\n【验收 3 · required_params 与缺参数追问策略（共 {len(c3)} 项）】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c3],
            headers="keys",
            tablefmt="github",
        )
    )

    ok1 = all(ok for _, ok, _ in c1)
    ok2 = all(ok for _, ok, _ in c2)
    ok3 = all(ok for _, ok, _ in c3)
    ok4 = True

    if not args.offline:
        e2e_rows, c4 = await run_check4_e2e_online()
        print("\n【验收 4 · M2 端到端实测（DeepSeek 槽位抽取 + 只读库实跑）】")
        print(tabulate(e2e_rows, headers="keys", tablefmt="github"))
        node_check = c4[-1]
        print(f"\n  [{'PASS' if node_check[1] else 'FAIL'}] {node_check[0]} | {node_check[2]}")
        ok4 = all(ok for _, ok, _ in c4)

    summary = [
        (f"验收 1：时间解析矩阵（{sum(ok for _, ok, _ in c1)}/{len(c1)}）", ok1),
        (f"验收 2：SQL 确定性编译 + AST 联动（{sum(ok for _, ok, _ in c2)}/{len(c2)}）", ok2),
        (f"验收 3：required_params 与缺参数追问（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", ok3),
    ]
    if not args.offline:
        summary.append(("验收 4：M2 端到端实测 + Agent 节点联动", ok4))

    print("\n" + "=" * 92)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 92)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
