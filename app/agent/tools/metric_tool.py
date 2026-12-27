"""Text2SQL 工具：指标匹配 -> 时间解析 -> 槽位抽取 -> 缺参追问 -> 编译 SQL -> AST 校验 -> 只读执行。

这是本项目 Text2SQL 准确率与安全性的核心闭环（D13 语义层 + D14 安全防线 + D15 编译与时间解析）：
    整条链路里 LLM 不写 SQL，只输出结构化槽位 JSON：
        {"metric_code": "gmv", "dims": ["品类"], "start_date": "2026-11-01",
         "end_date": "2026-11-30", "filters": {}, "sort": "desc", "limit": 5}
    之后由确定性代码完成 SQL 拼装、AST 白名单安检和只读库查询，将幻觉空间压缩到最小。
"""
from __future__ import annotations

import calendar
import json
import logging
import re
import time
from datetime import date, datetime, timedelta
from typing import Any

from app.agent.tools import sql_guard
from app.agent.tools.sql_guard import UnsafeSQLError
from app.db import pool, ro_pool
from app.llm import chat_json
from app.semantic.metrics import (
    DIMS,
    DOMAINS,
    METRIC_BY_CODE,
    METRICS,
    Metric,
    catalog_text,
    default_required_params,
    match_metric_by_alias,
    normalize_alias_text,
    normalize_filter_value,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------
# 槽位抽取提示词（LLM 只负责理解意图并填槽，绝不手写 SQL）
# ---------------------------------------------------------------
SLOT_SYSTEM = """你是企业数据查询的"语义解析器"，只输出 JSON，不写 SQL。

任务：把用户问题解析成指标 + 维度 + 时间范围 + 筛选条件 + 排序方向 + 条数限制。

规则：
1. metric_code 必须从给定清单里选一个；清单里没有能回答该问题的指标时，输出 {"metric_code": ""}
2. dims 只能选该指标允许的维度；用户问"趋势/变化/每月"时选 月份，问"排名/分布/最多/最高/最低"时选对应维度
3. 时间一律输出绝对日期（YYYY-MM-DD），不要输出"上个月"这种相对说法；支持只填 start_date 或只填 end_date 表示单边区间
4. 用户没提时间就将 start_date 和 end_date 留空字符串，绝对不要臆造默认时间
5. filters 只能放该指标允许的维度：
   - 区域用中文（华东区/北美区/南美区/亚太区）
   - 库存状态用中文（正常/低于再订货点/缺货/已停售）
   - 预警等级用中文（红色预警/橙色预警/黄色预警/正常/已停售/待配置）
   - 品类与国家可填中文或数据库英文名（系统会自动做中英规范化映射）
   - 若筛选多个值，可用字符串列表，例如 {"区域": ["华东区", "北美区"]}
6. sort 只能是 "desc" 或 "asc"：默认 "desc"（最高/最多/前N/排名）；当用户明确问"最低/最少/最短/倒数/排名靠后"时输出 "asc"
7. limit：用户明确提到"前5/Top10/最高3个"等数量时填对应正整数；问按月或按季度趋势且未指定条数时填 null；其他情况可填 10 或 null
8. 只输出 JSON，不要解释"""

SLOT_TEMPLATE = """今天是 {today}。

【可用指标清单】
{catalog}

【用户问题】
{question}

{metric_hint}
{time_hint}

输出格式：
{{"metric_code": "...", "dims": ["..."], "start_date": "YYYY-MM-DD 或 空",
  "end_date": "YYYY-MM-DD 或 空", "filters": {{}}, "sort": "desc 或 asc", "limit": null}}"""


# ---------------------------------------------------------------
# 时间解析：先在 Python 里做确定性日历计算，减轻模型负担并防幻觉
# ---------------------------------------------------------------
_CN_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "俩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# 支持匹配阿拉伯数字与常见中文数字（如 "3"、"三"、"十二"、"三十"）
_NUM_PATTERN = r"[0-9一二两俩三四五六七八九十零〇]+"

# 季度字符映射到 1~4
_QUARTER_MAP: dict[str, int] = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
}

# 用户显式要求查全量/历史口径时的关键词（命中则不因缺时间触发追问）
_ALL_TIME_RE = re.compile(
    r"(?:全部|全量|历年|历史|累计|至今|所有时间|所有订单|总计|历来|有史以来)"
)

# SQL 排序方向白名单（防拼接注入）
_ALLOWED_SORT: frozenset[str] = frozenset({"asc", "desc"})
DEFAULT_RANK_LIMIT = 10
DEFAULT_TREND_LIMIT = 36
MAX_COMPILE_LIMIT = 50


def _parse_cn_or_int(raw: str) -> int | None:
    """将阿拉伯数字或 1~99 中文数字解析为整数；无法识别时返回 None。"""
    text = (raw or "").strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        parts = text.split("十", 1)
        tens = 1 if parts[0] == "" else _CN_DIGITS.get(parts[0])
        ones = 0 if parts[1] == "" else _CN_DIGITS.get(parts[1])
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    if len(text) == 1 and text in _CN_DIGITS:
        return _CN_DIGITS[text]
    return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    """安全构造 date，非法年月日（如 2026-02-30 或 2026-13-01）返回 None 而不抛异常。"""
    if not (1970 <= year <= 2100 and 1 <= month <= 12):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _month_range(year: int, month: int) -> tuple[date, date]:
    """返回自然月的起止日期（调用方需保证 month 在 1..12）。"""
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last)


def _safe_month_range(year: int, month: int) -> tuple[date, date] | None:
    """带范围校验的自然月区间，遇到 0 月/13 月等非法输入时安全返回 None。"""
    if not (1970 <= year <= 2100 and 1 <= month <= 12):
        return None
    return _month_range(year, month)


def _shift_months(year: int, month: int, delta: int) -> tuple[int, int]:
    """按自然月做精确加减（如 (2026, 1) 减 1 个月 -> (2025, 12)）。"""
    total = year * 12 + (month - 1) + delta
    return divmod(total, 12)[0], divmod(total, 12)[1] + 1


def _quarter_range(year: int, quarter: int) -> tuple[date, date] | None:
    """返回指定年份第 quarter (1..4) 自然季度的起止日期。"""
    if not (1970 <= year <= 2100 and 1 <= quarter <= 4):
        return None
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2
    return _month_range(year, start_month)[0], _month_range(year, end_month)[1]


def resolve_time_hint(question: str, today: date | None = None) -> tuple[date, date] | None:
    """从自然语言问题中解析出确定性的 (start_date, end_date) 闭区间。

    设计原则（解决原版三大坑）：
    1. 严格先匹配"双端区间"和"季度"，再匹配"相对时间"，最后匹配"单月/单年"，
       防止 "2026年8月到10月" 被单月正则误截断为 2026-08 反而误导 LLM；
    2. 支持中文数字（如 "近三个月"、"过去七天"），与业务口语保持一致；
    3. 所有年月日构造均走安全校验，遇到 "2026年13月"、"近0天" 等非法表达直接返回 None 而不崩溃；
    4. 口径统一：
       - "上个月/上月"：严格按上个完整自然月（不按往前推 30 天）
       - "近 N 个月"：含本月共 N 个自然月（从本月 1 号往前推 N-1 个月，截止今天），
         修正原版"近 3 个月实际跨 4 个自然月"的语义错位
       - "本月/本季度/今年"：自然周期起点至 today（MTD / QTD / YTD）
    """
    today = today or date.today()
    q = (question or "").strip()
    if not q:
        return None

    # ---- 1. 双端显式日期区间：2026-08-01 到 2026-10-31 / 2026/8/1至2026/10/31 ----
    if m := re.search(
        r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\s*(?:到|至|~|～|—|-)\s*"
        r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})",
        q,
    ):
        s = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        e = _safe_date(int(m.group(4)), int(m.group(5)), int(m.group(6)))
        if s and e and s <= e:
            return s, e
        return None

    # ---- 2. 双端年月区间：2026年8月到10月 / 2025年11月到2026年2月 ----
    if m := re.search(
        r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(?:到|至|~|～|—|-)\s*"
        r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月",
        q,
    ):
        y1, m1 = int(m.group(1)), int(m.group(2))
        y2 = int(m.group(3)) if m.group(3) else y1
        m2 = int(m.group(4))
        r1 = _safe_month_range(y1, m1)
        r2 = _safe_month_range(y2, m2)
        if r1 and r2 and r1[0] <= r2[1]:
            return r1[0], r2[1]
        return None

    # ---- 3. 双端年份区间：2025年到2026年 / 2025-2026年 ----
    if m := re.search(r"(\d{4})\s*年?\s*(?:到|至|~|～|—|-)\s*(\d{4})\s*年", q):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if 1970 <= y1 <= y2 <= 2100:
            return date(y1, 1, 1), date(y2, 12, 31)
        return None

    # ---- 4. 显式季度：2026年Q3 / 2026年第3季度 / 2026年三季度 / 今年Q1 / 去年Q4 ----
    if m := re.search(
        r"(?:(\d{4})\s*年?|(今年|本年|去年))\s*(?:[Qq]([1-4])|第?\s*([1-4一二三四])\s*季度)",
        q,
    ):
        if m.group(1):
            year = int(m.group(1))
        elif m.group(2) == "去年":
            year = today.year - 1
        else:
            year = today.year
        q_raw = m.group(3) or m.group(4) or ""
        q_num = _QUARTER_MAP.get(q_raw)
        if q_num is None:
            return None
        return _quarter_range(year, q_num)

    # ---- 5. 相对季度：上季度 / 本季度 ----
    if "上季度" in q or "上个季度" in q:
        cur_q = (today.month - 1) // 3 + 1
        if cur_q == 1:
            return _quarter_range(today.year - 1, 4)
        return _quarter_range(today.year, cur_q - 1)

    if "本季度" in q or "这个季度" in q:
        cur_q = (today.month - 1) // 3 + 1
        qr = _quarter_range(today.year, cur_q)
        return (qr[0], min(qr[1], today)) if qr else None

    # ---- 6. 相对时间：近/最近/过去 N 个月 | 周 | 天 ----
    if m := re.search(rf"(?:近|最近|过去)\s*({_NUM_PATTERN})\s*个?月", q):
        n = _parse_cn_or_int(m.group(1))
        if n is None or n <= 0:
            return None
        # 含本月共 n 个自然月：n=1 -> 本月1号~今天；n=3 -> 往前推 2 个自然月的1号~今天
        start_y, start_m = _shift_months(today.year, today.month, -(n - 1))
        return date(start_y, start_m, 1), today

    if m := re.search(rf"(?:近|最近|过去)\s*({_NUM_PATTERN})\s*周", q):
        n = _parse_cn_or_int(m.group(1))
        if n is None or n <= 0:
            return None
        return today - timedelta(days=n * 7 - 1), today

    if m := re.search(rf"(?:近|最近|过去)\s*({_NUM_PATTERN})\s*天", q):
        n = _parse_cn_or_int(m.group(1))
        if n is None or n <= 0:
            return None
        return today - timedelta(days=n - 1), today

    # ---- 7. 常用相对单周期 ----
    # 必须先判断“上上个月 / 上上月 / 再上个月”，避免被下方 `"上个月" in q` 子串误截胡成 -1 个月
    if any(tok in q for tok in ("上上个月", "上上月", "再上个月", "再上月")):
        prev2_y, prev2_m = _shift_months(today.year, today.month, -2)
        return _month_range(prev2_y, prev2_m)

    if "上个月" in q or "上月" in q:
        prev_y, prev_m = _shift_months(today.year, today.month, -1)
        return _month_range(prev_y, prev_m)

    if "本月" in q or "这个月" in q:
        return date(today.year, today.month, 1), today

    if "去年" in q:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)

    if "今年" in q or "本年" in q:
        return date(today.year, 1, 1), today

    if "昨天" in q or "昨日" in q:
        yday = today - timedelta(days=1)
        return yday, yday

    if "今天" in q or "今日" in q:
        return today, today

    # ---- 8. 单月：2026年8月（遇到 2026年13月 等非法月份直接 return None，防止落入下方单年分支） ----
    if m := re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月", q):
        return _safe_month_range(int(m.group(1)), int(m.group(2)))

    # ---- 9. 单年：2026年（排除带"以后/之后/以前/之前"的单边开放表达，留给 LLM 输出单边日期） ----
    if m := re.search(r"(\d{4})\s*年(?!\s*(?:以|之)?(?:后|前|以来))", q):
        y = int(m.group(1))
        if 1970 <= y <= 2100:
            return date(y, 1, 1), date(y, 12, 31)
        return None

    return None


# ---------------------------------------------------------------
# 指标加载：数据库为准，代码里的 METRICS 只作兜底
# 这样加指标只要往 metrics 表插一行，不用改代码、不用发版
# ---------------------------------------------------------------
METRICS_CACHE_TTL_SECONDS = 60.0
_cache: dict = {"at": 0.0, "list": [], "by_code": {}, "source": "empty"}


def clear_metrics_cache() -> None:
    """手动清空指标缓存（用于热更新、测试或强制重载）。"""
    _cache.update(at=0.0, list=[], by_code={}, source="empty")


def get_metrics_cache_info() -> dict:
    """返回缓存元信息，便于观测当前是否命中 DB 缓存。"""
    now = time.time()
    age = round(now - _cache["at"], 2) if _cache["at"] else None
    return {
        "source": _cache["source"],
        "count": len(_cache["list"]),
        "age_seconds": age,
        "ttl_seconds": METRICS_CACHE_TTL_SECONDS,
    }


def _row_to_metric(row) -> Metric:
    def _json(value) -> list:
        if value is None:
            return []
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return []
        return list(value)

    code = row["code"]
    name = row["name"]
    domain = row["domain"]
    name_norm = normalize_alias_text(name)
    seen_alias: set[str] = set()
    aliases: list[str] = []
    for raw in _json(row["aliases"]):
        text = str(raw or "").strip()
        norm = normalize_alias_text(text)
        if not norm or norm == name_norm or norm in seen_alias:
            continue
        seen_alias.add(norm)
        aliases.append(text)

    # 兼容未建 required_params 列的旧库表：优先读行内列，其次读代码内置定义，最后按 domain 是否有时间列推导
    if "required_params" in row.keys() and row["required_params"] is not None:
        required_params = [str(p) for p in _json(row["required_params"]) if p]
    elif code in METRIC_BY_CODE:
        required_params = list(METRIC_BY_CODE[code].required_params)
    else:
        required_params = default_required_params(domain)

    return Metric(
        code=code,
        name=name,
        aliases=aliases,
        domain=domain,
        expr=row["expr"],
        unit=row["unit"] or "",
        chart_hint=row["chart_hint"] or "bar",
        description=row["description"] or "",
        allowed_dims=_json(row["allowed_dims"]),
        required_params=required_params,
    )


async def load_metrics(
    *,
    force_reload: bool = False,
) -> tuple[list[Metric], dict[str, Metric]]:
    """优先读取数据库 metrics 表并缓存 60 秒；库异常或为空时告警并回退代码内置指标（不污染缓存）。"""
    now = time.time()
    if (
        not force_reload
        and _cache["list"]
        and _cache["source"] == "db"
        and now - _cache["at"] < METRICS_CACHE_TTL_SECONDS
    ):
        return _cache["list"], _cache["by_code"]

    try:
        async with pool().acquire() as conn:
            rows = await conn.fetch(
                """SELECT code, name, aliases, domain, expr, unit, chart_hint,
                          allowed_dims, description
                   FROM metrics ORDER BY code"""
            )
        items: list[Metric] = []
        for r in rows:
            m = _row_to_metric(r)
            if m.domain not in DOMAINS:
                logger.warning("跳过 metrics 表中的非法指标 %s：未知 domain=%r", m.code, m.domain)
                continue
            bad_dims = [d for d in m.allowed_dims if d not in DIMS.get(m.domain, {})]
            if bad_dims:
                logger.warning(
                    "metrics 表中指标 %s（域=%s）含未定义维度 %s，将在运行时自动过滤",
                    m.code,
                    m.domain,
                    bad_dims,
                )
            items.append(m)

        if items:
            by_code = {m.code: m for m in items}
            _cache.update(at=now, list=items, by_code=by_code, source="db")
            return items, by_code

        logger.warning("metrics 表为空，回退代码内置指标（请先执行 python -m scripts.seed_metrics）")
    except Exception as exc:
        logger.warning("加载 metrics 表失败，回退代码内置指标：%s", exc)

    # 降级时不写 60s DB 缓存，避免数据库恢复或刚 seed 后继续读到旧兜底
    return METRICS, METRIC_BY_CODE


# match_metric_by_alias 已收拢至 app.semantic.metrics，此处保留导入兼容旧调用方


# ---------------------------------------------------------------
# 缺参数校验与追问构造（D15：缺必要参数时追问，不硬拼 SQL）
# ---------------------------------------------------------------
def check_missing_params(
    metric: Metric,
    *,
    question: str,
    dims: list[str],
    start: date | None,
    end: date | None,
    strict: bool = False,
) -> list[str]:
    """检查本次查询是否缺少指标声明的必填参数，返回缺失参数名列表。

    兼顾"D15 缺参追问"与"D24 单轮评测集"的工程策略：
    - product 域无时间列（required_params=[]），永远不缺 date；
    - 用户已给出 start 或 end（含单边区间），不缺 date；
    - 用户显式要求查全量口径（如"历史/累计/全部"），放行全量查询；
    - 非严格模式（strict=False）下，带分组维度的排名/分布问题（如"各区域的销售额排名"、
      "销量前 10 的商品"）默认按全量统计放行；
    - 无时间、无全量词、无维度的裸问（如"销售额是多少？"、"订单数多少？"），或在 strict=True
      模式下任何无时间且无全量词的查询，返回 ["date"] 触发反问。
    """
    missing: list[str] = []
    domain = DOMAINS.get(metric.domain, {})
    has_time_col = bool(domain.get("time_col"))

    if "date" in metric.required_params and has_time_col:
        has_date = start is not None or end is not None
        explicit_all_time = bool(_ALL_TIME_RE.search(question or ""))
        if not has_date and not explicit_all_time:
            if strict or not dims:
                missing.append("date")

    return missing


def build_clarify_question(metric: Metric, missing: list[str]) -> str:
    """根据缺失参数构造确定性、零额外 token 成本的礼貌追问句。"""
    if "date" in missing:
        return (
            f"请问您想查询「{metric.name}」哪段时间的数据？"
            f"（例如：上个月、近3个月、2026年8月，或回复“全部历史”）"
        )
    return f"查询「{metric.name}」缺少必要参数（{', '.join(missing)}），请补充说明。"


# ---------------------------------------------------------------
# SQL 确定性编译（把结构化槽位翻译为安全、规范的 PostgreSQL SELECT）
# ---------------------------------------------------------------
def _parse_safe_limit(raw: Any, *, default: int) -> int:
    """容错解析 LLM 输出的 limit（防 "all"/"top5"/None 导致 int() 抛异常）并夹紧到 [1, MAX_COMPILE_LIMIT]。"""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, float):
        val = int(raw)
    elif isinstance(raw, str):
        m = re.search(r"\d+", raw)
        if not m:
            return default
        val = int(m.group(0))
    else:
        return default
    return max(1, min(val, MAX_COMPILE_LIMIT))


def _parse_safe_date(raw: Any) -> date | None:
    """容错解析 YYYY-MM-DD（也兼容 YYYY/MM/DD）日期字符串。"""
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _sql_quote(value: str) -> str:
    """PostgreSQL 单引号字面量安全转义（编译后还会再过一道 sqlglot AST 安检）。"""
    return "'" + value.replace("'", "''") + "'"


def compile_sql(
    metric: Metric,
    dims: list[str],
    start: date | None,
    end: date | None,
    filters: dict[str, Any] | None = None,
    limit: int | None = None,
    *,
    sort: str = "desc",
) -> str:
    """根据指标定义与结构化槽位确定性编译 PostgreSQL SELECT 语句。

    关键工程细节：
    1. 维度走白名单过滤 + 保序去重（防同名列覆盖），最多保留 3 个维度；
    2. 时间条件支持双边与单边区间，采用左闭右开 `[start, end + 1 day)`，
       兼容 DATE / TIMESTAMP 且不破坏索引；若 start > end 直接抛 ValueError；
    3. 筛选值先经过 normalize_filter_value() 做中英文规范化（如 "饮料" -> "Beverages"），
       并原生支持单值 `=` 与多值列表 `IN (...)`；
    4. 排序方向经白名单校验（asc/desc），并统一加 `NULLS LAST` 防空值霸榜；
    5. 按月份/季度看趋势且未显式指定 limit 时默认放宽到 36 行，避免截断全年 12 个月数据。
    """
    if start and end and start > end:
        raise ValueError(f"时间区间无效：开始日期 {start.isoformat()} 晚于结束日期 {end.isoformat()}")

    domain = DOMAINS[metric.domain]
    dim_map = metric.dims()

    # 1. 白名单过滤 + 保序去重（避免 LLM 重复输出同一维度导致结果列重名）
    clean_dims = list(dict.fromkeys(d for d in (dims or []) if d in dim_map))[:3]
    select_parts = [f'{dim_map[d]} AS "{d}"' for d in clean_dims]
    select_parts.append(f'{metric.expr} AS "指标值"')

    # 2. WHERE 条件：支持单边与双边时间过滤
    where: list[str] = []
    time_col = domain["time_col"]
    if time_col:
        if start is not None:
            where.append(f"{time_col} >= DATE '{start.isoformat()}'")
        if end is not None:
            where.append(f"{time_col} < DATE '{end.isoformat()}' + INTERVAL '1 day'")

    # 3. 维度筛选条件：中英值规范化 + 支持单值与多值列表 IN (...)
    for key, raw_val in (filters or {}).items():
        if key not in dim_map or raw_val is None:
            continue
        if isinstance(raw_val, (list, tuple, set)):
            normalized_list = [
                normalize_filter_value(key, str(v))
                for v in raw_val
                if v is not None and str(v).strip()
            ]
            # 保序去重，空列表则跳过
            normalized_list = list(dict.fromkeys(v for v in normalized_list if v))
            if len(normalized_list) == 1:
                where.append(f"{dim_map[key]} = {_sql_quote(normalized_list[0])}")
            elif len(normalized_list) > 1:
                quoted = ", ".join(_sql_quote(v) for v in normalized_list)
                where.append(f"{dim_map[key]} IN ({quoted})")
        else:
            normalized = normalize_filter_value(key, str(raw_val))
            if normalized:
                where.append(f"{dim_map[key]} = {_sql_quote(normalized)}")

    # 4. 拼装 SELECT / FROM / WHERE / GROUP BY / ORDER BY / LIMIT
    sql = f"SELECT {', '.join(select_parts)}\n{domain['from_sql'].strip()}"
    if where:
        sql += "\nWHERE " + "\n  AND ".join(where)

    is_time_trend = bool(clean_dims and clean_dims[0] in ("月份", "季度"))
    sort_norm = str(sort or "desc").strip().lower()
    direction = "ASC" if sort_norm in _ALLOWED_SORT and sort_norm == "asc" else "DESC"

    if clean_dims:
        sql += f"\nGROUP BY {', '.join(str(i + 1) for i in range(len(clean_dims)))}"
        if is_time_trend:
            # 时间趋势默认按时间正序展示，便于折线图从左到右绘制
            sql += "\nORDER BY 1 ASC"
        else:
            # PG 默认 DESC 为 NULLS FIRST，统一声明 NULLS LAST 防空值排在 Top1
            sql += f'\nORDER BY "指标值" {direction} NULLS LAST'

    default_lim = DEFAULT_TREND_LIMIT if is_time_trend else DEFAULT_RANK_LIMIT
    safe_limit = _parse_safe_limit(limit, default=default_lim)
    sql += f"\nLIMIT {safe_limit}"
    return sql


# ---------------------------------------------------------------
# 主入口：端到端自然语言 -> 槽位 -> 追问/编译 -> AST 校验 -> 只读执行
# ---------------------------------------------------------------
async def run(
    question: str,
    *,
    today: date | None = None,
    strict_params: bool = False,
) -> dict:
    """执行一次完整的 Text2SQL 语义查询。

    返回统一字典契约（内部捕获安全/校验/执行异常，不向调用方裸抛）：
        成功：{ok: True, sql, tables, rows, columns, chart, metric, dims, sort,
               range, plan, usage, elapsed_ms}
        追问：{ok: False, need_clarify: True, missing, clarify_question, error,
               metric, plan, usage, elapsed_ms}
        失败：{ok: False, error, sql?, plan?, usage, elapsed_ms}
    """
    t0 = time.perf_counter()
    ref_today = today or date.today()
    items, by_code = await load_metrics()

    # 1. 规则先跑：时间解析 + 指标别名提示（减轻 LLM 负担，提升稳定性）
    hint = resolve_time_hint(question, ref_today)
    hint_text = (
        f"【时间提示】已按规则解析出区间：{hint[0]} 至 {hint[1]}，请直接使用。"
        if hint
        else "【时间提示】问题中未明确时间区间，请将 start_date 和 end_date 留空字符串，不要臆造。"
    )

    alias_hit = match_metric_by_alias(question, items)
    metric_hint_text = (
        f"【指标参考】规则初步匹配到 `{alias_hit.code}`（{alias_hit.name}），请结合上下文确认是否适用。"
        if alias_hit
        else "【指标参考】未命中关键词规则，请从清单中语义选择；若无匹配请返回空字符串。"
    )

    # 2. LLM 槽位抽取（严格只出 JSON，并保留 token usage 供上层累计统计）
    usage = {"token_in": 0, "token_out": 0}
    try:
        plan, usage = await chat_json(
            SLOT_TEMPLATE.format(
                today=ref_today.isoformat(),
                catalog=catalog_text(items),
                question=question,
                metric_hint=metric_hint_text,
                time_hint=hint_text,
            ),
            system=SLOT_SYSTEM,
        )
    except Exception as exc:
        logger.warning("槽位抽取调用 LLM 失败：%s", exc)
        return {
            "ok": False,
            "error": f"语义解析失败：{exc}",
            "usage": usage,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    # 3. 确认指标：LLM 优先，为空时回退规则别名命中
    code = str(plan.get("metric_code") or "").strip()
    if not code and alias_hit:
        code = alias_hit.code

    if not code or code not in by_code:
        return {
            "ok": False,
            "error": "没有找到能回答该问题的指标。当前指标体系覆盖销售额、订单量、折扣、履约与库存等经营指标。",
            "plan": plan,
            "usage": usage,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    metric = by_code[code]

    # 4. 容错解析槽位字段（防御 LLM 返回非列表/非字典/脏类型）
    raw_dims = plan.get("dims")
    dims = [str(d).strip() for d in raw_dims if d] if isinstance(raw_dims, list) else []
    valid_dims = list(dict.fromkeys(d for d in dims if d in metric.dims()))[:3]

    raw_filters = plan.get("filters")
    filters = raw_filters if isinstance(raw_filters, dict) else {}

    sort_raw = str(plan.get("sort") or "desc").strip().lower()
    sort = sort_raw if sort_raw in _ALLOWED_SORT else "desc"

    # 若规则已明确解析出双端时间，优先作为兜底；允许 LLM 输出单边时间（如"2026年6月以后"）
    start = _parse_safe_date(plan.get("start_date"))
    end = _parse_safe_date(plan.get("end_date"))
    if hint and start is None and end is None:
        start, end = hint

    # 5. D15 缺参数追问判定：必要参数缺失时不硬生成 SQL，直接反问结束本轮
    missing = check_missing_params(
        metric,
        question=question,
        dims=valid_dims,
        start=start,
        end=end,
        strict=strict_params,
    )
    if missing:
        clarify_q = build_clarify_question(metric, missing)
        return {
            "ok": False,
            "need_clarify": True,
            "missing": missing,
            "clarify_question": clarify_q,
            "error": clarify_q,
            "metric": {"code": metric.code, "name": metric.name, "unit": metric.unit},
            "dims": valid_dims,
            "plan": plan,
            "usage": usage,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    # 6. 编译 SQL + D14 AST 安全校验
    try:
        sql = compile_sql(
            metric,
            valid_dims,
            start,
            end,
            filters=filters,
            limit=plan.get("limit"),
            sort=sort,
        )
        guard = sql_guard.validate(sql)
    except (ValueError, UnsafeSQLError) as exc:
        logger.warning("SQL 编译或安全校验未通过：%s", exc)
        return {
            "ok": False,
            "error": f"查询校验未通过：{exc}",
            "plan": plan,
            "usage": usage,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    # 7. 只读连接池执行（事务内限定 8s 超时）
    try:
        async with ro_pool().acquire() as conn:
            # SET LOCAL 只在事务内生效，必须放进 transaction
            async with conn.transaction():
                await conn.execute("SET LOCAL statement_timeout = '8s'")
                records = await conn.fetch(guard.sql)
    except Exception as exc:
        logger.warning("只读库执行 SQL 失败：%s", exc)
        return {
            "ok": False,
            "error": f"数据库查询失败：{exc}",
            "sql": guard.sql,
            "plan": plan,
            "usage": usage,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    rows = [
        {k: (str(v) if v is not None else None) for k, v in dict(r).items()}
        for r in records
    ]
    columns = list(rows[0].keys()) if rows else []

    chart = metric.chart_hint
    if valid_dims and valid_dims[0] in ("月份", "季度"):
        chart = "line"
    elif valid_dims:
        chart = "bar"

    date_range: list[str | None] | None = None
    if start is not None or end is not None:
        date_range = [
            start.isoformat() if start else None,
            end.isoformat() if end else None,
        ]

    return {
        "ok": True,
        "sql": guard.sql,
        "tables": guard.tables,
        "rows": rows,
        "columns": columns,
        "chart": chart,
        "metric": {"code": metric.code, "name": metric.name, "unit": metric.unit},
        "dims": valid_dims,
        "sort": sort,
        "range": date_range,
        "plan": plan,
        "usage": usage,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def summarize_rows(result: dict, max_rows: int = 10) -> str:
    """把查询结果转成给模型看的紧凑管道符表格，比 JSON 省一半 token。"""
    if not result.get("ok"):
        return result.get("error", "查询失败")
    rows = result.get("rows") or []
    if not rows:
        return "查询执行成功，但该条件下没有数据。"

    unit = (result.get("metric") or {}).get("unit") or ""
    cols = result.get("columns") or []
    lines = [" | ".join(cols)]
    for r in rows[:max_rows]:
        cells = []
        for c in cols:
            v = r.get(c)
            if c == "指标值" and v is not None:
                try:
                    cells.append(f"{float(v):,.2f}{unit}")
                except (TypeError, ValueError):
                    cells.append(str(v))
            else:
                cells.append("" if v is None else str(v))
        lines.append(" | ".join(cells))
    if len(rows) > max_rows:
        lines.append(f"...共 {len(rows)} 行")
    return "\n".join(lines)
