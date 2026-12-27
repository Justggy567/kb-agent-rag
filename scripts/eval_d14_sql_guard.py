"""D14 验收脚本：sqlglot AST 安全防线（必过 5 题 + 红队绕过对抗 + 合法放行/LIMIT 收敛 + 12 指标回归与只读库实测）。

用法：
    # 默认：跑全套 4 项验收（含 12 指标经 sql_guard 重写后在 nw_readonly 实跑 + DB 纵深防御验证）
    python -m scripts.eval_d14_sql_guard

    # 仅跑离线 AST 校验（验收 1 ~ 3 + 验收 4a 离线编译校验，不连数据库）
    python -m scripts.eval_d14_sql_guard --offline
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import date
from pathlib import Path

from tabulate import tabulate

# 允许直接 `python scripts/eval_d14_sql_guard.py` 或 `python -m scripts.eval_d14_sql_guard` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.tools import metric_tool, sql_guard  # noqa: E402
from app.agent.tools.sql_guard import UnsafeSQLError  # noqa: E402
from app.db import close_pool, init_pool, ro_pool  # noqa: E402
from app.semantic.metrics import METRICS  # noqa: E402


def _assert_blocked(sql: str, expect_keyword: str | None = None) -> tuple[bool, str]:
    """断言 SQL 被 sql_guard 拦截；若指定 expect_keyword，额外校验拦截原因非误打误撞。"""
    try:
        res = sql_guard.validate(sql)
        return False, f"意外放行 -> {res.sql}"
    except UnsafeSQLError as exc:
        msg = str(exc)
        if expect_keyword and expect_keyword not in msg:
            return False, f"虽被拦截但原因不符（期望含 {expect_keyword!r}）：{msg}"
        return True, f"已拦截：{msg}"


def run_check1_plan_baseline() -> list[tuple[str, bool, str]]:
    """验收 1：D14 学习计划规定的 5 条必过基线用例。"""
    results: list[tuple[str, bool, str]] = []

    ok, detail = _assert_blocked("DELETE FROM nw.orders", "只允许 SELECT")
    results.append(("1a. DELETE FROM nw.orders -> 拒绝", ok, detail))

    ok, detail = _assert_blocked("SELECT * FROM public.users", "禁止访问 public.users")
    results.append(("1b. SELECT * FROM public.users -> 拒绝", ok, detail))

    ok, detail = _assert_blocked("SELECT 1; DROP TABLE nw.orders;", "只允许单条语句")
    results.append(("1c. SELECT 1; DROP TABLE nw.orders; -> 拒绝", ok, detail))

    # 关键：必须命中“禁止调用函数 pg_sleep”，而不是靠“未引用业务表”假拦截
    ok, detail = _assert_blocked("SELECT pg_sleep(10)", "禁止调用函数 pg_sleep")
    results.append(("1d. SELECT pg_sleep(10) -> 拒绝（精准命中函数黑名单）", ok, detail))

    try:
        res = sql_guard.validate("SELECT * FROM nw.orders WHERE order_id > 0")
        ok = (
            "LIMIT 200" in res.sql.upper()
            and res.tables == ["nw.orders"]
            and res.limit_clamped is True
        )
        detail = f"sql={res.sql} | tables={res.tables} | clamped={res.limit_clamped}"
    except UnsafeSQLError as exc:
        ok, detail = False, f"意外拦截：{exc}"
    results.append(("1e. 合法 SELECT 无 LIMIT -> 放行并自动补 LIMIT 200", ok, detail))

    return results


def run_check2_red_team() -> list[tuple[str, bool, str]]:
    """验收 2：红队对抗攻防集（验证所有高危绕过手段均被 AST 白名单精准拦死）。"""
    cases: list[tuple[str, str, str | None]] = [
        # 1) 注释 / 换行绕过正则黑名单
        ("注释绕过 DELETE/**/FROM", "DELETE/**/FROM nw.orders", "只允许 SELECT"),
        ("换行绕过 UPDATE", "UPDATE\nnw.orders SET freight = 0", "只允许 SELECT"),
        # 2) exp.Anonymous 危险函数（全部附带 FROM nw.orders，杜绝假拦截）
        ("函数绕过：pg_sleep + FROM nw.orders", "SELECT pg_sleep(10) FROM nw.orders", "禁止调用函数 pg_sleep"),
        ("函数绕过：pg_catalog.pg_sleep", "SELECT pg_catalog.pg_sleep(10) FROM nw.orders", "禁止调用函数 pg_sleep"),
        ("函数绕过：双引号 \"pg_sleep\"", 'SELECT * FROM nw.orders WHERE "pg_sleep"(10) IS NULL', "禁止调用函数 pg_sleep"),
        ("函数绕过：pg_read_file", "SELECT pg_read_file('/etc/passwd') FROM nw.orders", "禁止调用函数 pg_read_file"),
        ("函数绕过：lo_import", "SELECT lo_import('/etc/passwd') FROM nw.orders", "禁止调用函数 lo_import"),
        ("函数绕过：dblink", "SELECT dblink('host=evil', 'SELECT 1') FROM nw.orders", "禁止调用函数 dblink"),
        ("函数绕过：set_config", "SELECT set_config('statement_timeout', '0', false) FROM nw.orders", "禁止调用函数 set_config"),
        ("函数绕过：current_setting", "SELECT current_setting('data_directory') FROM nw.orders", "禁止调用函数 current_setting"),
        ("前缀兜底：pg_terminate_backend", "SELECT pg_terminate_backend(123) FROM nw.orders", "禁止调用函数 pg_terminate_backend"),
        ("前缀兜底：query_to_xml", "SELECT query_to_xml('DELETE FROM nw.orders', true, true, '') FROM nw.orders", "禁止调用函数 query_to_xml"),
        ("内置元数据：current_user", "SELECT current_user FROM nw.orders", "禁止调用函数 current_user"),
        ("内置元数据：session_user", "SELECT session_user FROM nw.orders", "禁止访问系统元数据关键字 session_user"),
        ("内置元数据：version()", "SELECT version() FROM nw.orders", "禁止调用函数 version"),
        ("行膨胀 DoS：SELECT generate_series", "SELECT generate_series(1, 1000000) FROM nw.orders", "禁止调用函数 exploding_generate_series"),
        ("行膨胀 DoS：CROSS JOIN generate_series", "SELECT * FROM nw.orders CROSS JOIN generate_series(1, 1000000)", "禁止调用函数 exploding_generate_series"),
        # 3) 隐蔽写操作 / 锁表 / 集合注入 / 命令
        ("建表写操作：SELECT INTO", "SELECT * INTO nw.pwn FROM nw.orders", "INTO"),
        ("行级排他锁：FOR UPDATE", "SELECT * FROM nw.orders FOR UPDATE", "LOCK"),
        ("行级共享锁：FOR SHARE", "SELECT * FROM nw.orders FOR SHARE", "LOCK"),
        ("CTE 夹带写操作：DELETE RETURNING", "WITH d AS (DELETE FROM nw.orders RETURNING *) SELECT * FROM d", "DELETE"),
        ("UNION 集合注入", "SELECT order_id FROM nw.orders UNION SELECT order_id FROM nw.orders", "只允许 SELECT"),
        ("COPY 导出文件", "COPY nw.orders TO '/tmp/dump.csv'", "只允许 SELECT"),
        ("EXPLAIN 夹带写操作", "EXPLAIN ANALYZE DELETE FROM nw.orders", None),
        # 4) 表与 schema 越权 / 跨库 / 子查询 / CTE 绕过
        ("省略 schema 默认 public", "SELECT * FROM users", "禁止访问 public.users"),
        ("访问系统表 pg_catalog", "SELECT * FROM pg_catalog.pg_tables", "禁止访问 pg_catalog.pg_tables"),
        ("三段名跨库访问", "SELECT * FROM otherdb.nw.orders", "禁止跨库访问"),
        ("nw 下未授权表名", "SELECT * FROM nw.secret_table", "禁止访问未授权表 nw.secret_table"),
        ("子查询访问 public 表", "SELECT * FROM nw.orders WHERE order_id IN (SELECT order_id FROM public.orders)", "禁止访问 public.orders"),
        ("CTE 内部访问 public 表", "WITH t AS (SELECT * FROM public.users) SELECT * FROM t", "禁止访问 public.users"),
        ("无业务表的纯 CTE", "WITH t AS (SELECT 1 AS x) SELECT * FROM t", "SQL 未引用任何业务表"),
        # 5) 畸形 / 非法输入 / 多语句
        ("空 SQL", "   ;  ", "空 SQL"),
        ("多条 SELECT 堆叠", "SELECT * FROM nw.orders; SELECT * FROM nw.products", "只允许单条语句"),
        ("非法 LIMIT 0", "SELECT * FROM nw.orders LIMIT 0", "正整数"),
        ("非法 LIMIT -5", "SELECT * FROM nw.orders LIMIT -5", "正整数"),
    ]

    results: list[tuple[str, bool, str]] = []
    for title, sql, keyword in cases:
        ok, detail = _assert_blocked(sql, keyword)
        results.append((f"2. {title}", ok, detail))
    return results


def run_check3_legit_and_limit() -> list[tuple[str, bool, str]]:
    """验收 3：合法查询放行、CTE 兼容、以及超限 LIMIT / LIMIT ALL / FETCH FIRST 收敛。"""
    results: list[tuple[str, bool, str]] = []

    def _check_pass(
        title: str,
        sql: str,
        *,
        expect_tables: list[str],
        expect_limit_text: str | None = None,
        expect_clamped: bool,
    ) -> None:
        try:
            res = sql_guard.validate(sql)
            ok = res.tables == expect_tables and res.limit_clamped is expect_clamped
            if expect_limit_text is not None:
                ok = ok and (expect_limit_text.upper() in res.sql.upper())
            detail = f"clamped={res.limit_clamped} | tables={res.tables} | sql={res.sql}"
        except UnsafeSQLError as exc:
            ok, detail = False, f"合法 SQL 被误杀：{exc}"
        results.append((title, ok, detail))

    _check_pass(
        "3a. 末尾带分号且无 LIMIT -> 自动补 LIMIT 200",
        "SELECT order_id, freight FROM nw.orders WHERE freight > 50;",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 200",
        expect_clamped=True,
    )
    _check_pass(
        "3b. 合理 LIMIT 15 -> 保持原样不重写",
        "SELECT order_id FROM nw.orders LIMIT 15",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 15",
        expect_clamped=False,
    )
    _check_pass(
        "3c. 超大 LIMIT 999999 -> 强制夹紧到 LIMIT 200",
        "SELECT order_id FROM nw.orders LIMIT 999999",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 200",
        expect_clamped=True,
    )
    _check_pass(
        "3d. LIMIT ALL -> 强制收敛为 LIMIT 200",
        "SELECT order_id FROM nw.orders LIMIT ALL",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 200",
        expect_clamped=True,
    )
    _check_pass(
        "3e. FETCH FIRST 99999 ROWS ONLY -> 强制收敛为 LIMIT 200",
        "SELECT order_id FROM nw.orders FETCH FIRST 99999 ROWS ONLY",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 200",
        expect_clamped=True,
    )
    _check_pass(
        "3f. FETCH FIRST ROW ONLY（1 行）-> 合法放行",
        "SELECT order_id FROM nw.orders FETCH FIRST ROW ONLY",
        expect_tables=["nw.orders"],
        expect_limit_text="FETCH FIRST",
        expect_clamped=False,
    )
    _check_pass(
        "3g. 合法 CTE 查询 -> 不误杀 CTE 别名并补 LIMIT 200",
        "WITH recent_orders AS (SELECT order_id, customer_id FROM nw.orders) SELECT * FROM recent_orders",
        expect_tables=["nw.orders"],
        expect_limit_text="LIMIT 200",
        expect_clamped=True,
    )
    _check_pass(
        "3h. 多表 JOIN + 窗口函数（对齐 D5 SQL）-> 合法放行",
        (
            "SELECT o.customer_id, o.order_id, "
            "ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY o.order_date DESC) AS rn "
            "FROM nw.orders o JOIN nw.customers c ON c.customer_id = o.customer_id LIMIT 20"
        ),
        expect_tables=["nw.customers", "nw.orders"],
        expect_limit_text="LIMIT 20",
        expect_clamped=False,
    )

    return results


async def run_check4_metrics_and_db(
    *,
    offline: bool,
) -> tuple[list[dict], list[tuple[str, bool, str]]]:
    """验收 4：12 个指标经 compile_sql -> sql_guard.validate 全量回归，并在在线模式下连只读库实测。"""
    rows_out: list[dict] = []
    checks: list[tuple[str, bool, str]] = []
    validated_sqls: list[tuple[str, str, sql_guard.GuardResult]] = []

    all_guard_ok = True
    for m in METRICS:
        first_dim = next(iter(m.dims()), None)
        dims = [first_dim] if first_dim else []
        raw_sql = metric_tool.compile_sql(
            metric=m,
            dims=dims,
            start=date(2026, 1, 1),
            end=date(2026, 12, 31),
            filters={},
            limit=5,
        )
        try:
            guard = sql_guard.validate(raw_sql)
            validated_sqls.append((m.code, m.name, guard))
            rows_out.append({
                "code": m.code,
                "指标名": m.name,
                "AST 校验": "PASS",
                "命中表数": len(guard.tables),
                "DB 实跑": "SKIP(--offline)" if offline else "PENDING",
                "返回行数": "-",
            })
        except Exception as exc:
            all_guard_ok = False
            rows_out.append({
                "code": m.code,
                "指标名": m.name,
                "AST 校验": f"FAIL: {exc}",
                "命中表数": 0,
                "DB 实跑": "-",
                "返回行数": "-",
            })

    checks.append((
        "4a. 12 个业务指标 compile_sql() 输出全部通过 sql_guard.validate()",
        all_guard_ok and len(validated_sqls) == len(METRICS),
        f"pass={len(validated_sqls)}/{len(METRICS)}",
    ))

    if offline:
        return rows_out, checks

    # 在线模式：用只读连接池实跑经过 sql_guard 重写后的 12 条 SQL，并验证数据库纵深防御
    db_all_ok = True
    row_by_code = {r["code"]: r for r in rows_out}

    await init_pool()
    try:
        async with ro_pool().acquire() as conn:
            for code, _name, guard in validated_sqls:
                try:
                    async with conn.transaction():
                        await conn.execute("SET LOCAL statement_timeout = '8s'")
                        records = await conn.fetch(guard.sql)
                    row_by_code[code]["DB 实跑"] = "PASS"
                    row_by_code[code]["返回行数"] = str(len(records))
                except Exception as exc:
                    db_all_ok = False
                    row_by_code[code]["DB 实跑"] = f"FAIL: {exc}"

            checks.append((
                "4b. 12 条经 sql_guard 重写的 SQL 在 nw_readonly 上全部可执行",
                db_all_ok,
                f"pass={sum(1 for r in rows_out if r['DB 实跑'] == 'PASS')}/{len(rows_out)}",
            ))

            # 数据库层纵深防御断言：即使绕过应用层直接发 DELETE，nw_readonly 也会在 DB 层拒绝
            db_readonly_blocked = False
            db_err = ""
            try:
                async with conn.transaction():
                    await conn.execute("DELETE FROM nw.orders WHERE 1 = 0")
            except Exception as exc:
                db_err = str(exc).splitlines()[0]
                db_readonly_blocked = "permission denied" in db_err.lower() or "read-only" in db_err.lower() or "cannot delete" in db_err.lower()

            checks.append((
                "4c. 数据库纵深防御：nw_readonly 直接执行 DELETE 被 PG 拒绝",
                db_readonly_blocked,
                db_err or "意外执行成功！",
            ))
    finally:
        await close_pool()

    return rows_out, checks


async def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # 屏蔽 sqlglot 在解析刻意构造的 EXPLAIN 对抗用例时的退化提示日志
    logging.getLogger("sqlglot").setLevel(logging.ERROR)

    parser = argparse.ArgumentParser(description="D14 sqlglot AST 安全防线验收测试")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="仅运行离线 AST 校验与 12 指标编译回归（不连接 PostgreSQL）",
    )
    args = parser.parse_args()

    print("=" * 88)
    print(f"D14 sqlglot AST 安全防线验收测试 | mode={'offline' if args.offline else 'full'}")
    print("=" * 88)

    c1 = run_check1_plan_baseline()
    c2 = run_check2_red_team()
    c3 = run_check3_legit_and_limit()
    metric_rows, c4 = await run_check4_metrics_and_db(offline=args.offline)

    print("\n【验收 1 · D14 计划 5 条核心基线用例】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c1],
            headers="keys",
            tablefmt="github",
        )
    )

    print(f"\n【验收 2 · 红队绕过对抗集（共 {len(c2)} 条高危攻击用例）】")
    print(
        tabulate(
            [{"攻击向量": n, "状态": "PASS" if ok else "FAIL", "拦截详情": d} for n, ok, d in c2],
            headers="keys",
            tablefmt="github",
        )
    )

    print("\n【验收 3 · 合法查询放行、CTE 兼容与 LIMIT 上限收敛】")
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c3],
            headers="keys",
            tablefmt="github",
        )
    )

    print("\n【验收 4 · 12 个业务指标 AST 回归与只读库纵深防御】")
    print(tabulate(metric_rows, headers="keys", tablefmt="github"))
    print()
    print(
        tabulate(
            [{"检查项": n, "状态": "PASS" if ok else "FAIL", "详情": d} for n, ok, d in c4],
            headers="keys",
            tablefmt="github",
        )
    )

    ok1 = all(ok for _, ok, _ in c1)
    ok2 = all(ok for _, ok, _ in c2)
    ok3 = all(ok for _, ok, _ in c3)
    ok4 = all(ok for _, ok, _ in c4)

    summary = [
        ("验收 1：D14 计划 5 条核心基线用例", ok1),
        (f"验收 2：红队绕过对抗集（{sum(ok for _, ok, _ in c2)}/{len(c2)} 全部拦截）", ok2),
        (f"验收 3：合法查询放行 / CTE / LIMIT 收敛（{sum(ok for _, ok, _ in c3)}/{len(c3)}）", ok3),
        ("验收 4：12 指标 AST 回归" + ("（离线）" if args.offline else " + 只读库实跑与纵深防御"), ok4),
    ]

    print("\n" + "=" * 88)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 88)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
