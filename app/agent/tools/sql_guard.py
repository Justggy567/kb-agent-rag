"""
SQL 安全校验（D14 安全防线）：用 sqlglot 做 AST 白名单，而不是正则黑名单。

为什么不用正则黑名单（ChatBI 生产系统里真实存在的一类缺陷）：
    1. 正则看的是“字符流”，例如 `re.compile(r'\\b(DELETE|UPDATE|...)\\b')`
       很容易被注释/换行绕过：`DELETE/**/FROM nw.orders`
    2. 正则无法准确识别“这条 SQL 到底访问了哪几张表”（子查询、CTE、省略 schema 的表）
    3. 正则无法识别隐藏在 SELECT 语法里的写操作或锁表操作（如 `SELECT ... INTO`、`FOR UPDATE`）

本模块采用 6 道 AST 静态防线：
    1. 严格解析（PostgreSQL 方言）+ 强制单条语句（防 `; DROP TABLE` 堆叠注入）
    2. 根节点必须是 `exp.Select`（直接拒掉 DML / DDL / COPY / UNION 注入等）
    3. 全树 `walk()` 递归拦截写操作、建表（`SELECT INTO`）、行锁（`FOR UPDATE`）等危险节点
    4. 危险函数拦截：专门兼容 `exp.Anonymous`（PostgreSQL 扩展函数如 `pg_sleep` 在 sqlglot 中
       `sql_name()` 返回 `'ANONYMOUS'`，必须取 `node.name`），并用黑名单 + 前缀双重兜底
    5. 严格的表级白名单：禁跨库三段名（`catalog`）、只允许 `nw.*` 且表名必须在已授权视图集合中；
       同时识别 `WITH` CTE 别名，避免误杀合法的 CTE 查询
    6. 行数上限保护：无 LIMIT 自动补 `DEFAULT_LIMIT`，超限 / `LIMIT ALL` / `FETCH FIRST` 强制夹紧到 `MAX_LIMIT`

最后一道防线在数据库层（纵深防御）：
    执行 SQL 使用只有 `nw.*` 只读权限的 `nw_readonly` 账号，并在事务内设置 `statement_timeout = '8s'`。
"""
from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

# ---------------------------------------------------------------
# 安全策略常量（集中管理，便于审计与单元测试覆盖）
# ---------------------------------------------------------------
ALLOWED_SCHEMA = "nw"

# 与 scripts/load_northwind.py 创建的 nw.* 视图严格对齐（表级白名单）
ALLOWED_TABLES: frozenset[str] = frozenset({
    "orders",
    "order_details",
    "order_items",
    "products",
    "categories",
    "customers",
    "employees",
    "shippers",
})

# 默认补齐行数与硬上限（符合 D14 计划的 LIMIT 200 要求）
DEFAULT_LIMIT = 200
MAX_LIMIT = 200

# 全树禁止出现的 AST 节点：涵盖 DML/DDL/建表/行锁/导出/事务控制/兜底 Command
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Into,         # 拦截 `SELECT * INTO nw.evil FROM nw.orders`（PG 建表写操作）
    exp.Lock,         # 拦截 `SELECT * FROM nw.orders FOR UPDATE / FOR SHARE`（行级锁）
    exp.Copy,         # 拦截 `COPY ... TO/FROM`
    exp.Grant,        # 拦截权限变更
    exp.Set,          # 拦截 `SET` 修改会话参数
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Command,      # 拦截 sqlglot 无法识别而退化的未知命令
)

# 危险函数黑名单（均以小写存储）
# 注意：即使有 nw_readonly 账号，PG 默认也允许 PUBLIC 调用 pg_sleep 等函数打垮连接池
FORBIDDEN_FUNCS: frozenset[str] = frozenset({
    # 休眠 / DoS / 行膨胀
    # 注：sqlglot 把 Postgres 的 generate_series 解析为 ExplodingGenerateSeries，
    # 其 sql_name() 为 'exploding_generate_series'，因此两个名字都需要覆盖
    "pg_sleep",
    "pg_sleep_for",
    "pg_sleep_until",
    "generate_series",
    "exploding_generate_series",
    "generate_subscripts",
    # 文件系统 / 大对象 / 外部连接
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "lo_import",
    "lo_export",
    "lo_get",
    "lo_put",
    "lo_from_bytea",
    "dblink",
    "dblink_exec",
    "dblink_connect",
    # 动态执行 / 进程控制 / 配置与敏感元数据探测
    "set_config",
    "current_setting",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_reload_conf",
    "pg_rotate_logfile",
    "pg_advisory_lock",
    "query_to_xml",
    "query_to_json",
    "version",
    "current_user",
    "current_database",
    "session_user",
    "inet_server_addr",
    "inet_client_addr",
})

# PostgreSQL 无括号系统伪列函数（sqlglot 会将其解析为无表前缀的 exp.Column）
FORBIDDEN_PSEUDO_COLS: frozenset[str] = frozenset({
    "session_user",
    "current_schema",
    "current_catalog",
})

# 前缀黑名单：一网打尽 Postgres 系统管理类函数（业务指标不会用到这些前缀）
FORBIDDEN_FUNC_PREFIXES: tuple[str, ...] = (
    "pg_",
    "lo_",
    "dblink",
    "query_to_",
)


class UnsafeSQLError(ValueError):
    """SQL 未通过 AST 安全校验时抛出。"""


@dataclass
class GuardResult:
    sql: str
    tables: list[str]
    limit_clamped: bool = False  # True 表示触发了“自动补 LIMIT”或“超限/ALL 强制截断”


# ---------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------
def _extract_func_name(node: exp.Func) -> str:
    """提取函数名（小写）。

    关键坑点：
        sqlglot 对内置函数（如 COALESCE、CURRENT_USER）有专门子类，其 `sql_name()` 返回函数名；
        但对 PostgreSQL 专属函数（如 pg_sleep、pg_read_file、dblink），sqlglot 会解析成
        `exp.Anonymous`，此时 `node.sql_name()` 固定返回 `'ANONYMOUS'`！
        真正的函数名藏在 `node.name`（即 `node.this`）里。
        如果不区分 `exp.Anonymous`，函数黑名单会 100% 静默失效。
    """
    if isinstance(node, exp.Anonymous):
        return (node.name or "").strip().lower()
    return (node.sql_name() or node.name or "").strip().lower()


def _is_forbidden_func(name: str) -> bool:
    if not name:
        return False
    if name in FORBIDDEN_FUNCS:
        return True
    return any(name.startswith(prefix) for prefix in FORBIDDEN_FUNC_PREFIXES)


def _enforce_limit(
    root: exp.Select,
    *,
    default_limit: int,
    max_limit: int,
) -> tuple[exp.Select, bool]:
    """统一校验并收敛顶层 SELECT 的行数限制，覆盖无 LIMIT / 超大 LIMIT / LIMIT ALL / FETCH FIRST。"""
    limit_node = root.args.get("limit")

    # 情况 1：没有写 LIMIT / FETCH -> 自动补上默认行数
    if limit_node is None:
        return root.limit(default_limit), True

    # 情况 2：PostgreSQL 标准 `LIMIT <expr>`
    if isinstance(limit_node, exp.Limit):
        expr = limit_node.expression
        # 拦截明显非法的负数（如 LIMIT -1）
        if isinstance(expr, exp.Neg):
            raise UnsafeSQLError("LIMIT 必须为正整数")
        if isinstance(expr, exp.Literal) and expr.is_int:
            val = int(expr.this)
            if val <= 0:
                raise UnsafeSQLError("LIMIT 必须为正整数")
            if val <= max_limit:
                return root, False
            # 超过硬上限（如 LIMIT 999999）-> 强制截断为 max_limit
            root.set("limit", None)
            return root.limit(max_limit), True
        # 非整数常量（如 LIMIT ALL / LIMIT NULL / 表达式）-> 强制重写为 max_limit
        root.set("limit", None)
        return root.limit(max_limit), True

    # 情况 3：ANSI SQL 风格 `FETCH FIRST N ROWS ONLY`（在 sqlglot 中也挂在 args["limit"]）
    if isinstance(limit_node, exp.Fetch):
        # 带 PERCENT（如 FETCH FIRST 50 PERCENT ROWS ONLY）无法静态定界 -> 强制收敛
        if limit_node.args.get("percent"):
            root.set("limit", None)
            return root.limit(max_limit), True
        count = limit_node.args.get("count")
        # `FETCH FIRST ROW ONLY` 省略 count 时语义为 1 行，安全放行
        if count is None:
            return root, False
        if isinstance(count, exp.Neg):
            raise UnsafeSQLError("FETCH 行数必须为正整数")
        if isinstance(count, exp.Literal) and count.is_int:
            val = int(count.this)
            if val <= 0:
                raise UnsafeSQLError("FETCH 行数必须为正整数")
            if val <= max_limit:
                return root, False
        # 超限或非常量 FETCH -> 统一重写为 LIMIT max_limit
        root.set("limit", None)
        return root.limit(max_limit), True

    # 其他未知 limit 节点 -> 兜底收敛到 max_limit
    root.set("limit", None)
    return root.limit(max_limit), True


# ---------------------------------------------------------------
# 对外主入口
# ---------------------------------------------------------------
def validate(
    raw_sql: str,
    default_limit: int = DEFAULT_LIMIT,
    max_limit: int = MAX_LIMIT,
    allowed_tables: frozenset[str] | None = ALLOWED_TABLES,
) -> GuardResult:
    """校验并规范化 SQL，不通过直接抛出 UnsafeSQLError。

    参数：
        raw_sql:        待校验的原始 SQL
        default_limit:  未指定 LIMIT 时自动补上的行数（默认 200，不会超过 max_limit）
        max_limit:      允许返回的最大行数硬上限（默认 200）
        allowed_tables: 允许访问的表/视图白名单（None 表示仅校验 schema == nw）
    """
    sql = (raw_sql or "").strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("空 SQL")

    effective_max = max(1, int(max_limit))
    effective_default = max(1, min(int(default_limit), effective_max))

    # 1. 严格模式解析 AST：避免无法识别的语法静默退化成 Command 或打印告警
    try:
        statements = sqlglot.parse(
            sql,
            read="postgres",
            error_level=sqlglot.ErrorLevel.RAISE,
        )
    except Exception as exc:
        raise UnsafeSQLError(f"SQL 无法解析：{exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError("只允许单条语句")

    # 2. 根节点白名单：只允许顶层 SELECT（同时拒绝 DML/DDL 以及 UNION/INTERSECT 集合注入）
    root = statements[0]
    if not isinstance(root, exp.Select):
        raise UnsafeSQLError(f"只允许 SELECT，检测到 {type(root).__name__.upper()}")

    # 3. 全树递归扫描：防 CTE / 子查询里藏写操作，也防 SELECT INTO / FOR UPDATE
    for node in root.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"SQL 中包含禁止操作：{type(node).__name__.upper()}")

    # 4. 危险函数拦截（同时覆盖内置 exp.Func 与 Postgres 专属 exp.Anonymous）
    #    注：`pg_catalog.pg_sleep(10)` 解析为 Dot(pg_catalog, Anonymous(pg_sleep))，
    #    `find_all(exp.Func)` 同样能准确遍历到内部的 Anonymous 节点。
    for node in root.find_all(exp.Func):
        func_name = _extract_func_name(node)
        if _is_forbidden_func(func_name):
            raise UnsafeSQLError(f"禁止调用函数 {func_name}")

    # 4b. 拦截 PG 无括号系统信息关键字（如 session_user / current_schema）
    for col in root.find_all(exp.Column):
        if not col.table and not col.db:
            col_name = (col.name or "").strip().lower()
            if col_name in FORBIDDEN_PSEUDO_COLS:
                raise UnsafeSQLError(f"禁止访问系统元数据关键字 {col_name}")

    # 5. 表级白名单：先收集 CTE 别名，避免 `WITH t AS (...) SELECT * FROM t` 被误判为 public.t
    cte_names: set[str] = {
        cte.alias_or_name.strip().lower()
        for cte in root.find_all(exp.CTE)
        if cte.alias_or_name
    }

    tables: list[str] = []
    for table in root.find_all(exp.Table):
        catalog = (table.catalog or "").strip().lower()
        schema = (table.db or "").strip().lower()
        name = (table.name or "").strip().lower()

        # 5a. 禁止三段式跨库访问（如 otherdb.nw.orders）
        if catalog:
            raise UnsafeSQLError(f"禁止跨库访问 {catalog}.{schema or 'public'}.{name}")

        # 5b. 无 schema 限定且命中已声明的 CTE 名 -> 属于内部临时表引用，跳过表白名单
        #     （CTE 内部引用的真实底层表仍会被本循环逐一校验）
        if not schema and name and name in cte_names:
            continue

        # 5c. 拦截空表名（例如表值函数 `FROM generate_series(...)` 在 AST 中的占位 Table）
        if not name:
            raise UnsafeSQLError("禁止访问非常规表源或表值函数")

        # 5d. Schema 白名单：必须显式限定在 nw schema 下
        if schema != ALLOWED_SCHEMA:
            raise UnsafeSQLError(
                f"禁止访问 {schema or 'public'}.{name}，只允许 {ALLOWED_SCHEMA}.*"
            )

        # 5e. 表名白名单：只允许访问已授权的 Northwind 业务视图
        if allowed_tables is not None and name not in allowed_tables:
            raise UnsafeSQLError(
                f"禁止访问未授权表 {schema}.{name}，允许的表：{sorted(allowed_tables)}"
            )

        tables.append(f"{schema}.{name}")

    if not tables:
        raise UnsafeSQLError("SQL 未引用任何业务表")

    # 6. 行数上限保护：补齐缺失 LIMIT，并夹紧超大 LIMIT / LIMIT ALL / FETCH FIRST
    root, limit_clamped = _enforce_limit(
        root,
        default_limit=effective_default,
        max_limit=effective_max,
    )

    return GuardResult(
        sql=root.sql(dialect="postgres"),
        tables=sorted(set(tables)),
        limit_clamped=limit_clamped,
    )
