"""D13 验收脚本：指标语义层（DOMAINS / DIMS / METRICS + 别名匹配 + 落库缓存 + 口径实测）。

用法：
    # 默认：跑全套 4 项验收（需先启动 Postgres 并执行 python -m scripts.seed_metrics）
    python -m scripts.eval_d13_metrics

    # 仅跑离线语义层校验（验收 1 & 2，不连数据库）
    python -m scripts.eval_d13_metrics --offline

    # 打印完整 catalog_text 清单供肉眼核对
    python -m scripts.eval_d13_metrics --show-catalog
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from tabulate import tabulate

# 允许直接 `python scripts/eval_d13_metrics.py` 或 `python -m scripts.eval_d13_metrics` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.tools import metric_tool  # noqa: E402
from app.db import close_pool, init_pool, pool, ro_pool  # noqa: E402
from app.semantic.metrics import (  # noqa: E402
    DIMS,
    DOMAINS,
    METRIC_BY_CODE,
    METRICS,
    Metric,
    all_aliases,
    catalog_text,
    match_metric_by_alias,
    validate_metrics,
)

TMP_METRIC_CODE = "__eval_d13_tmp_metric__"


def run_check1_static_schema() -> list[tuple[str, bool, str]]:
    """验收 1：DOMAINS / DIMS / METRICS 静态完整性、catalog_text 与白名单维度过滤。"""
    results: list[tuple[str, bool, str]] = []

    # 1a. 12 个指标全量静态校验
    errs = validate_metrics(METRICS)
    ok_1a = len(METRICS) == 12 and not errs
    results.append((
        "1a. 内置 12 个指标静态校验（域/维度/唯一性/无撞名）",
        ok_1a,
        f"count={len(METRICS)} errors={errs}",
    ))

    # 1b. validate_metrics 负例拦截（坏域 / 错别字维度 / 重复 code / 别名冲突）
    bad_samples = [
        Metric(code="bad_domain", name="坏域", aliases=[], domain="unknown_dom", expr="COUNT(*)", allowed_dims=["月份"]),
        Metric(code="bad_dim", name="错维度", aliases=[], domain="order", expr="COUNT(*)", allowed_dims=["月份", "不存在维度"]),
        Metric(code="dup_code", name="重名1", aliases=["唯一别名A"], domain="order", expr="COUNT(*)", allowed_dims=["月份"]),
        Metric(code="dup_code", name="重名2", aliases=["唯一别名A"], domain="order", expr="COUNT(*)", allowed_dims=["月份"]),
        Metric(code="conflict_a", name="冲突A", aliases=["同义词X"], domain="order", expr="COUNT(*)", allowed_dims=["月份"]),
        Metric(code="conflict_b", name="冲突B", aliases=["同义词 X"], domain="order", expr="COUNT(*)", allowed_dims=["月份"]),
    ]
    bad_errs = validate_metrics(bad_samples)
    ok_1b = (
        any("unknown_dom" in e for e in bad_errs)
        and any("不存在维度" in e for e in bad_errs)
        and any("重复" in e for e in bad_errs)
        and any("同时属于" in e for e in bad_errs)
    )
    results.append((
        "1b. validate_metrics 负例拦截（坏域/错维度/重code/别名冲突）",
        ok_1b,
        f"拦截错误数={len(bad_errs)}",
    ))

    # 1c. catalog_text 格式完整性
    cat = catalog_text(METRICS)
    lines = [ln for ln in cat.splitlines() if ln.strip()]
    ok_1c = len(lines) == 12 and all(
        ("域=" in ln and "维度=" in ln and ln.startswith("- ")) for ln in lines
    )
    results.append((
        "1c. catalog_text 生成 12 行（含 code/name/域/维度/口径）",
        ok_1c,
        f"lines={len(lines)} total_chars={len(cat)}",
    ))

    # 1d. Metric.dims() 非法维度过滤（不抛 KeyError）
    gmv = METRIC_BY_CODE["gmv"]
    filtered = gmv.dims(["品类", "承运商", "火星维度"])
    dirty_metric = Metric(
        code="dirty",
        name="脏维度测试",
        aliases=[],
        domain="order",
        expr="COUNT(*)",
        allowed_dims=["月份", "火星维度"],
    )
    bad_domain_metric = Metric(
        code="bad_dom",
        name="未知域测试",
        aliases=[],
        domain="non_exist",
        expr="COUNT(*)",
        allowed_dims=["月份"],
    )
    ok_1d = (
        list(filtered.keys()) == ["品类"]
        and "承运商" not in gmv.dims()
        and list(dirty_metric.dims().keys()) == ["月份"]
        and bad_domain_metric.dims() == {}
    )
    results.append((
        "1d. Metric.dims() 过滤越权/非法维度（零 KeyError）",
        ok_1d,
        f"gmv(['品类','承运商','火星维度'])={list(filtered.keys())}",
    ))

    return results


def run_check2_alias_matching() -> list[tuple[str, bool, str]]:
    """验收 2：零 token 别名匹配（最长优先、大小写/空白无关、无关句不误杀）。"""
    results: list[tuple[str, bool, str]] = []

    # 2a. all_aliases() 按长度降序 & metric_tool 导出兼容
    alias_map = all_aliases(METRICS)
    lens = [len(k) for k in alias_map.keys()]
    ok_2a = (
        len(alias_map) >= 40
        and lens == sorted(lens, reverse=True)
        and metric_tool.match_metric_by_alias is match_metric_by_alias
    )
    results.append((
        "2a. all_aliases() 长度降序 & metric_tool 兼容导出",
        ok_2a,
        f"total_aliases={len(alias_map)} max_len={lens[0]} min_len={lens[-1]}",
    ))

    # 2b. 对抗用例：短别名与长别名分属不同指标时，必须由最长别名胜出
    short_m = Metric(code="short_cust", name="客户数", aliases=["客户数"], domain="order", expr="1", allowed_dims=[])
    long_m = Metric(code="long_cust", name="下单客户数", aliases=["下单客户数"], domain="order", expr="2", allowed_dims=[])
    hit_long = match_metric_by_alias("上月下单客户数是多少", [short_m, long_m])
    hit_short = match_metric_by_alias("当前客户数有多少", [short_m, long_m])
    ok_2b = (
        hit_long is not None and hit_long.code == "long_cust"
        and hit_short is not None and hit_short.code == "short_cust"
    )
    results.append((
        "2b. 对抗测试：长别名'下单客户数'不被短别名'客户数'抢走",
        ok_2b,
        f"下单客户数->{hit_long.code if hit_long else None}, 客户数->{hit_short.code if hit_short else None}",
    ))

    # 2c. 12 指标 + 大小写/空白/包含冲突 + 无关句回归集
    cases: list[tuple[str, str | None]] = [
        ("上月卖了多少单", "order_cnt"),
        ("上个月一共多少张订单？", "order_cnt"),
        ("下单客户数", "customer_cnt"),
        ("上个月 GMV 是多少", "gmv"),
        ("上个月gmv趋势", "gmv"),
        ("各区域的营业总额排名", "gmv"),
        ("客单价最高的 5 个国家", "aov"),
        ("销量前 10 的商品", "qty"),
        ("折扣率最高的 5 个客户", "discount_rate"),
        ("2026 年 8 月的运费合计是多少？", "freight"),
        ("最近 3 个月的平均发货时长", "avg_ship_days"),
        ("上个月有多少逾期订单？", "late_order_cnt"),
        ("各品类的 SKU 数分布", "product_cnt"),
        ("各品类sku数", "product_cnt"),
        ("现在仓库现有库存有多少？", "stock_qty"),
        ("现在有多少商品库存低于再订货点？", "below_reorder"),
        ("明天天气怎么样？", None),
    ]
    mismatches: list[str] = []
    for q, expect in cases:
        got = match_metric_by_alias(q, METRICS)
        got_code = got.code if got else None
        if got_code != expect:
            mismatches.append(f"{q!r}: expect={expect}, got={got_code}")
    ok_2c = not mismatches
    results.append((
        f"2c. 别名规则匹配回归（{len(cases)} 题，含 GMV/sku/长短冲突/无关句）",
        ok_2c,
        "全部命中" if ok_2c else "; ".join(mismatches[:3]),
    ))

    return results


async def run_check3_db_and_cache() -> list[tuple[str, bool, str]]:
    """验收 3：metrics 表落库校验、60 秒缓存生效、不改代码热新增指标。"""
    results: list[tuple[str, bool, str]] = []

    # 3a. DB 已落库 12 个指标 & JSONB 别名无重复
    async with pool().acquire() as conn:
        rows = await conn.fetch("SELECT code, name, aliases FROM metrics ORDER BY code")
    dup_alias_codes: list[str] = []
    for r in rows:
        raw = json.loads(r["aliases"]) if isinstance(r["aliases"], str) else list(r["aliases"])
        if len(raw) != len(set(raw)):
            dup_alias_codes.append(r["code"])
    db_codes = {r["code"] for r in rows}
    expected_codes = {m.code for m in METRICS}
    ok_3a = expected_codes.issubset(db_codes) and not dup_alias_codes
    results.append((
        "3a. public.metrics 已落库全部 12 指标且 aliases 无重复",
        ok_3a,
        f"db_count={len(rows)} dup_alias_codes={dup_alias_codes}",
    ))

    # 3b. load_metrics() 命中 DB 且 60s 缓存生效
    metric_tool.clear_metrics_cache()
    items1, by_code1 = await metric_tool.load_metrics()
    info1 = metric_tool.get_metrics_cache_info()
    items2, _ = await metric_tool.load_metrics()
    ok_3b = (
        info1["source"] == "db"
        and len(items1) >= 12
        and expected_codes.issubset(by_code1.keys())
        and items1 is items2  # 第二次直接命中内存缓存对象
    )
    results.append((
        "3b. load_metrics() 从 DB 加载并命中 60s 内存缓存",
        ok_3b,
        f"source={info1['source']} count={info1['count']} same_obj={items1 is items2}",
    ))

    # 3c. 动态插表不改代码新增指标（测试完毕自动清理）
    hot_ok = False
    hot_detail = ""
    async with pool().acquire() as conn:
        try:
            await conn.execute(
                """
                INSERT INTO metrics (code, name, aliases, domain, expr, unit,
                                     chart_hint, allowed_dims, description)
                VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8::jsonb, $9)
                ON CONFLICT (code) DO UPDATE SET name = EXCLUDED.name, updated_at = now()
                """,
                TMP_METRIC_CODE,
                "零运费订单数",
                json.dumps(["零运费订单数", "免运费单量"], ensure_ascii=False),
                "order_head",
                "COUNT(*) FILTER (WHERE o.freight = 0)",
                "单",
                "card",
                json.dumps(["月份", "区域"], ensure_ascii=False),
                "D13 验收临时指标（验证插表即生效）",
            )
            # 缓存期内仍读旧缓存
            cached_items, cached_map = await metric_tool.load_metrics()
            still_cached = TMP_METRIC_CODE not in cached_map

            # 清缓存后立刻生效，且别名可命中
            metric_tool.clear_metrics_cache()
            fresh_items, fresh_map = await metric_tool.load_metrics()
            hit_tmp = match_metric_by_alias("上月免运费单量是多少", fresh_items)
            hot_ok = (
                still_cached
                and TMP_METRIC_CODE in fresh_map
                and hit_tmp is not None
                and hit_tmp.code == TMP_METRIC_CODE
            )
            hot_detail = (
                f"cached_cnt={len(cached_items)} -> reload_cnt={len(fresh_items)} "
                f"alias_hit={hit_tmp.code if hit_tmp else None}"
            )
        finally:
            await conn.execute("DELETE FROM metrics WHERE code = $1", TMP_METRIC_CODE)
            metric_tool.clear_metrics_cache()

    results.append((
        "3c. 不改代码动态插表新增指标（缓存隔离 + 重载生效 + 自动清理）",
        hot_ok,
        hot_detail,
    ))

    return results


async def run_check4_sql_and_caliber() -> tuple[list[dict], list[tuple[str, bool, str]]]:
    """验收 4：用只读账号验证 12 个指标表达式可执行性 + 5 项核心业务口径硬断言。"""
    items, _ = await metric_tool.load_metrics(force_reload=True)
    metric_rows: list[dict] = []
    expr_all_ok = True

    async with ro_pool().acquire() as conn:
        for m in items:
            from_sql = DOMAINS[m.domain]["from_sql"].strip()
            dim_map = m.dims()
            first_dim = next(iter(dim_map), None)
            sql_total = f'SELECT {m.expr} AS val\n{from_sql}'
            try:
                val = await conn.fetchval(sql_total)
                dim_cnt = 0
                if first_dim:
                    sql_dim = (
                        f'SELECT {dim_map[first_dim]} AS d, {m.expr} AS val\n'
                        f'{from_sql}\nGROUP BY 1 LIMIT 5'
                    )
                    dim_cnt = len(await conn.fetch(sql_dim))
                status = "PASS"
                val_str = f"{float(val):,.4f}" if isinstance(val, (int, float)) else str(val)
                note = f"按[{first_dim}]分组返回 {dim_cnt} 行" if first_dim else "无维度"
            except Exception as exc:
                expr_all_ok = False
                status = "FAIL"
                val_str = "-"
                note = repr(exc)

            metric_rows.append({
                "code": m.code,
                "指标名": m.name,
                "域": m.domain,
                "全量值": val_str,
                "单位": m.unit or "-",
                "状态": status,
                "抽样验证": note,
            })

        # 5 项业务口径与防坑硬断言
        caliber_checks: list[tuple[str, bool, str]] = []
        caliber_checks.append((
            "4a. 12 个指标 expr + 首个维度在 nw_readonly 上全部可执行",
            expr_all_ok,
            f"pass={sum(1 for r in metric_rows if r['状态'] == 'PASS')}/{len(metric_rows)}",
        ))

        # 4b. gmv 扣折扣验证（必须严格小于不扣折扣金额）
        order_from = DOMAINS["order"]["from_sql"]
        gmv_val = await conn.fetchval(f"SELECT {METRIC_BY_CODE['gmv'].expr} {order_from}")
        gross_val = await conn.fetchval(f"SELECT SUM(i.unit_price * i.quantity) {order_from}")
        ok_4b = gmv_val is not None and gross_val is not None and 0 < float(gmv_val) < float(gross_val)
        caliber_checks.append((
            "4b. gmv 扣除折扣（SUM(line_amount) < 未折总额）",
            ok_4b,
            f"gmv={float(gmv_val):,.2f} < gross={float(gross_val):,.2f}",
        ))

        # 4c. freight 拆域防放大验证（order_head << 错误的 order 明细域）
        head_from = DOMAINS["order_head"]["from_sql"]
        freight_head = await conn.fetchval(f"SELECT SUM(o.freight) {head_from}")
        freight_inflated = await conn.fetchval(f"SELECT SUM(o.freight) {order_from}")
        ratio = float(freight_inflated) / float(freight_head) if freight_head else 0.0
        ok_4c = float(freight_head) > 0 and ratio > 2.0
        caliber_checks.append((
            "4c. freight 走 order_head 域防明细 JOIN 放大",
            ok_4c,
            f"正确={float(freight_head):,.2f} vs 错放order域={float(freight_inflated):,.2f}（放大 {ratio:.2f}x）",
        ))

        # 4d. aov 空区间 NULLIF 防除零 & avg_ship_days 合理天数
        aov_empty = await conn.fetchval(f"SELECT {METRIC_BY_CODE['aov'].expr} {order_from} WHERE 1 = 0")
        ship_days = await conn.fetchval(f"SELECT {METRIC_BY_CODE['avg_ship_days'].expr} {head_from}")
        ok_4d = aov_empty is None and ship_days is not None and 1.0 < float(ship_days) < 30.0
        caliber_checks.append((
            "4d. aov 空集防除零 + avg_ship_days 日期差修复验证",
            ok_4d,
            f"aov(empty)={aov_empty} | avg_ship_days={float(ship_days):.2f} 天",
        ))

        # 4e. below_reorder 排除停售 & 预警等级四档对齐《库存预警管理办法》
        prod_from = DOMAINS["product"]["from_sql"]
        below_val = await conn.fetchval(f"SELECT {METRIC_BY_CODE['below_reorder'].expr} {prod_from}")
        below_raw = await conn.fetchval(
            f"SELECT COUNT(*) FILTER (WHERE p.units_in_stock < p.reorder_level) {prod_from}"
        )
        alert_expr = DIMS["product"]["预警等级"]
        alert_rows = await conn.fetch(
            f"SELECT {alert_expr} AS lvl, COUNT(*) AS cnt {prod_from} GROUP BY 1 ORDER BY 2 DESC"
        )
        alert_map = {r["lvl"]: r["cnt"] for r in alert_rows}
        ok_4e = (
            int(below_val) < int(below_raw)
            and {"红色预警", "橙色预警", "黄色预警", "正常", "已停售"}.issubset(alert_map.keys())
        )
        caliber_checks.append((
            "4e. below_reorder 排除停售 + 预警等级四档分布对齐制度",
            ok_4e,
            f"below_reorder={below_val}(含停售={below_raw}) | 分布={alert_map}",
        ))

    return metric_rows, caliber_checks


async def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="D13 指标语义层 4 项验收测试")
    parser.add_argument("--offline", action="store_true", help="仅运行离线语义层与别名匹配测试（不连库）")
    parser.add_argument("--show-catalog", action="store_true", help="打印完整 catalog_text() 清单")
    args = parser.parse_args()

    print("=" * 84)
    print(f"D13 指标语义层验收测试 | mode={'offline' if args.offline else 'full'}")
    print("=" * 84)

    if args.show_catalog:
        print("\n【catalog_text() 清单预览】")
        print(catalog_text(METRICS))

    c1 = run_check1_static_schema()
    c2 = run_check2_alias_matching()

    print("\n【验收 1 & 2 · 语义层静态校验、维度过滤与别名规则匹配】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in (*c1, *c2)],
            headers="keys",
            tablefmt="github",
        )
    )
    ok1 = all(ok for _, ok, _ in c1)
    ok2 = all(ok for _, ok, _ in c2)

    ok3 = ok4 = True
    if not args.offline:
        # 先验证未初始化连接池时降级不污染缓存
        metric_tool.clear_metrics_cache()
        fallback_items, _ = await metric_tool.load_metrics()
        fallback_info = metric_tool.get_metrics_cache_info()
        fallback_ok = len(fallback_items) == 12 and fallback_info["source"] == "empty"

        await init_pool()
        try:
            c3 = [
                (
                    "3-pre. 未建连接池时降级返回内置指标且不污染 60s 缓存",
                    fallback_ok,
                    f"fallback_cnt={len(fallback_items)} cache_source={fallback_info['source']}",
                ),
                *(await run_check3_db_and_cache()),
            ]
            metric_rows, c4 = await run_check4_sql_and_caliber()
        finally:
            await close_pool()

        print("\n【验收 3 · metrics 表落库、60s 缓存与不改代码动态加指标】")
        print(
            tabulate(
                [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c3],
                headers="keys",
                tablefmt="github",
            )
        )

        print("\n【验收 4 · 12 个指标只读库实测结果】")
        print(tabulate(metric_rows, headers="keys", tablefmt="github"))

        print("\n【验收 4 · 核心业务口径与防坑断言】")
        print(
            tabulate(
                [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c4],
                headers="keys",
                tablefmt="github",
            )
        )

        ok3 = all(ok for _, ok, _ in c3)
        ok4 = all(ok for _, ok, _ in c4)

    summary = [
        ("验收 1：DOMAINS/DIMS/METRICS 静态校验与维度白名单", ok1),
        ("验收 2：零 token 别名匹配（最长优先 + 大小写/空白无关）", ok2),
    ]
    if not args.offline:
        summary.extend([
            ("验收 3：metrics 表落库 + 60s 缓存 + 动态插表热生效", ok3),
            ("验收 4：12 指标只读库全通 + 核心口径硬断言", ok4),
        ])

    print("\n" + "=" * 84)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 84)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
