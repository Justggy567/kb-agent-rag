"""
指标语义层 —— 整个 Text2SQL 准确率的来源。

核心思想（抄自 ChatBI 生产系统）：
    LLM 不写 SQL，只做两件事：① 选哪个指标  ② 填哪几个参数。
    SQL 骨架是预定义的，幻觉空间从"整条 SQL"压缩到"选错指标"。

所以这里定义三样东西：
    DOMAINS  每个分析域一条 FROM 子句（连表关系写死，模型碰不到）
    DIMS     维度中文名 -> SQL 表达式
    METRICS  指标中文名/别名 -> 聚合表达式 + 允许的维度
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SPACE_RE = re.compile(r"\s+")


def normalize_alias_text(text: str) -> str:
    """统一转小写并移除空白，消除 'GMV'/'gmv'、'SKU 数'/'sku数' 等格式差异。"""
    return _SPACE_RE.sub("", text or "").lower()

# ---------------------------------------------------------------
# 分析域
# ---------------------------------------------------------------
DOMAINS: dict[str, dict[str, str]] = {
    "order": {
        "label": "订单明细域",
        "from_sql": """
            FROM nw.orders o
            JOIN nw.order_items i ON i.order_id = o.order_id
            JOIN nw.products p     ON p.product_id = i.product_id
            JOIN nw.categories c   ON c.category_id = p.category_id
            JOIN nw.customers cu   ON cu.customer_id = o.customer_id
            LEFT JOIN nw.employees e ON e.employee_id = o.employee_id
            LEFT JOIN nw.shippers s  ON s.shipper_id = o.ship_via
        """,
        "time_col": "o.order_date",
    },
    "order_head": {
        "label": "订单主表域",
        "from_sql": """
            FROM nw.orders o
            JOIN nw.customers cu ON cu.customer_id = o.customer_id
            LEFT JOIN nw.employees e ON e.employee_id = o.employee_id
            LEFT JOIN nw.shippers s  ON s.shipper_id = o.ship_via
        """,
        "time_col": "o.order_date",
    },
    "product": {
        "label": "商品域",
        "from_sql": """
            FROM nw.products p
            JOIN nw.categories c ON c.category_id = p.category_id
        """,
        "time_col": None,
    },
}

# ---------------------------------------------------------------
# 维度
# ---------------------------------------------------------------
_COMMON_DIMS = {
    "月份": "to_char(o.order_date, 'YYYY-MM')",
    "季度": "to_char(o.order_date, 'YYYY-\"Q\"Q')",
    "客户": "cu.company_name",
    "国家": "cu.country",
    "城市": "cu.city",
    "区域": "cu.region_group",
    "员工": "coalesce(e.last_name, '未分配')",
    "承运商": "coalesce(s.company_name, '未指定')",
}

_COMMON_ORDER_DIMS = {
    "品类": "c.category_name",
    "商品": "p.product_name",
}

DIMS: dict[str, dict[str, str]] = {
    "order": {**_COMMON_DIMS, **_COMMON_ORDER_DIMS},
    "order_head": dict(_COMMON_DIMS),
    "product": {
        "品类": "c.category_name",
        "商品": "p.product_name",
        "库存状态": (
            "CASE WHEN p.discontinued = 1 THEN '已停售' "
            "WHEN p.units_in_stock = 0 THEN '缺货' "
            "WHEN p.units_in_stock < p.reorder_level THEN '低于再订货点' "
            "ELSE '正常' END"
        ),
        # 严格对齐《库存预警管理办法》第三、五、六、十五条
        "预警等级": (
            "CASE WHEN p.discontinued = 1 THEN '已停售' "
            "WHEN p.units_in_stock = 0 THEN '红色预警' "
            "WHEN p.reorder_level IS NULL OR p.reorder_level <= 0 THEN '待配置' "
            "WHEN p.units_in_stock < p.reorder_level * 0.8 THEN '红色预警' "
            "WHEN p.units_in_stock < p.reorder_level * 1.2 THEN '橙色预警' "
            "WHEN p.units_in_stock < p.reorder_level * 2.0 THEN '黄色预警' "
            "ELSE '正常' END"
        ),
    },
}


# ---------------------------------------------------------------
# 维度筛选值规范化映射（解决“用户/LLM 说中文，Northwind 底表存英文”的错位）
# ---------------------------------------------------------------
# 说明：
#   - nw.categories.category_name 和 nw.customers.country 在库里存的是英文；
#   - nw.customers.region_group / 库存状态 / 预警等级 在库里存的是中文；
#   - 查询过滤前先通过 normalize_filter_value() 归一到数据库真实值，避免查出 0 行。
DIM_VALUE_ALIASES: dict[str, dict[str, str]] = {
    "品类": {
        "beverages": "Beverages",
        "饮料": "Beverages",
        "饮品": "Beverages",
        "酒水饮料": "Beverages",
        "condiments": "Condiments",
        "调味品": "Condiments",
        "调料": "Condiments",
        "酱料": "Condiments",
        "confections": "Confections",
        "糖果": "Confections",
        "甜点": "Confections",
        "糕点": "Confections",
        "点心": "Confections",
        "dairyproducts": "Dairy Products",
        "乳制品": "Dairy Products",
        "奶制品": "Dairy Products",
        "乳品": "Dairy Products",
        "grains/cereals": "Grains/Cereals",
        "grainscereals": "Grains/Cereals",
        "谷物": "Grains/Cereals",
        "粮油": "Grains/Cereals",
        "谷物麦片": "Grains/Cereals",
        "谷物类": "Grains/Cereals",
        "meat/poultry": "Meat/Poultry",
        "meatpoultry": "Meat/Poultry",
        "肉类": "Meat/Poultry",
        "肉禽": "Meat/Poultry",
        "肉类家禽": "Meat/Poultry",
        "produce": "Produce",
        "农产品": "Produce",
        "蔬果": "Produce",
        "果蔬": "Produce",
        "生鲜蔬果": "Produce",
        "seafood": "Seafood",
        "海鲜": "Seafood",
        "水产": "Seafood",
        "海产": "Seafood",
    },
    "国家": {
        "argentina": "Argentina",
        "阿根廷": "Argentina",
        "austria": "Austria",
        "奥地利": "Austria",
        "belgium": "Belgium",
        "比利时": "Belgium",
        "brazil": "Brazil",
        "巴西": "Brazil",
        "canada": "Canada",
        "加拿大": "Canada",
        "denmark": "Denmark",
        "丹麦": "Denmark",
        "finland": "Finland",
        "芬兰": "Finland",
        "france": "France",
        "法国": "France",
        "germany": "Germany",
        "德国": "Germany",
        "ireland": "Ireland",
        "爱尔兰": "Ireland",
        "italy": "Italy",
        "意大利": "Italy",
        "mexico": "Mexico",
        "墨西哥": "Mexico",
        "norway": "Norway",
        "挪威": "Norway",
        "poland": "Poland",
        "波兰": "Poland",
        "portugal": "Portugal",
        "葡萄牙": "Portugal",
        "spain": "Spain",
        "西班牙": "Spain",
        "sweden": "Sweden",
        "瑞典": "Sweden",
        "switzerland": "Switzerland",
        "瑞士": "Switzerland",
        "uk": "UK",
        "unitedkingdom": "UK",
        "英国": "UK",
        "usa": "USA",
        "us": "USA",
        "unitedstates": "USA",
        "美国": "USA",
        "venezuela": "Venezuela",
        "委内瑞拉": "Venezuela",
    },
    "区域": {
        "华东": "华东区",
        "华东区": "华东区",
        "北美": "北美区",
        "北美区": "北美区",
        "南美": "南美区",
        "南美区": "南美区",
        "亚太": "亚太区",
        "亚太区": "亚太区",
        "其他": "其他",
    },
    "库存状态": {
        "停售": "已停售",
        "已停售": "已停售",
        "下架": "已停售",
        "缺货": "缺货",
        "无货": "缺货",
        "零库存": "缺货",
        "低于再订货点": "低于再订货点",
        "库存不足": "低于再订货点",
        "正常": "正常",
    },
    "预警等级": {
        "红色": "红色预警",
        "红警": "红色预警",
        "红色预警": "红色预警",
        "橙色": "橙色预警",
        "橙警": "橙色预警",
        "橙色预警": "橙色预警",
        "黄色": "黄色预警",
        "黄警": "黄色预警",
        "黄色预警": "黄色预警",
        "停售": "已停售",
        "已停售": "已停售",
        "待配置": "待配置",
        "正常": "正常",
    },
}

# 允许声明在 Metric.required_params 中的参数名白名单
VALID_REQUIRED_PARAMS: frozenset[str] = frozenset({"date"})


def normalize_filter_value(dim: str, value: str) -> str:
    """将筛选值规范化为数据库实际存储值（支持中英互映、忽略大小写与空白）。"""
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    alias_table = DIM_VALUE_ALIASES.get(dim)
    if not alias_table:
        return cleaned
    norm = normalize_alias_text(cleaned)
    return alias_table.get(norm, cleaned)


@dataclass(frozen=True)
class Metric:
    code: str
    name: str
    aliases: list[str]
    domain: str
    expr: str
    unit: str = ""
    chart_hint: str = "bar"
    description: str = ""
    allowed_dims: list[str] = field(default_factory=list)
    # 必填参数声明：时间序列类经营指标默认需要 "date"，商品快照域无时间列则为空列表 []
    required_params: list[str] = field(default_factory=list)

    def dims(self, requested: list[str] | None = None) -> dict[str, str]:
        """返回该指标允许的维度映射；若传入 requested，则安全过滤掉不在白名单中的维度。"""
        domain_dims = DIMS.get(self.domain, {})
        allowed = {d: domain_dims[d] for d in self.allowed_dims if d in domain_dims}
        if requested is None:
            return allowed
        return {d: allowed[d] for d in requested if d in allowed}


METRICS: list[Metric] = [
    Metric(
        code="gmv",
        name="销售额",
        aliases=["销售额", "营收", "收入", "成交额", "卖了多少钱", "交易额", "销售金额", "营业总额", "GMV"],
        domain="order",
        expr="SUM(i.line_amount)",
        unit="元",
        chart_hint="bar",
        description="订单明细成交金额之和（已扣除折扣）。口径见《数据字典》第十四条、第二十五条。",
        allowed_dims=["月份", "季度", "品类", "商品", "客户", "国家", "城市", "区域", "员工"],
        required_params=["date"],
    ),
    Metric(
        code="order_cnt",
        name="订单数",
        aliases=["订单数", "订单量", "多少单", "多少张订单", "单量", "订单笔数", "成交笔数"],
        domain="order",
        expr="COUNT(DISTINCT o.order_id)",
        unit="单",
        chart_hint="card",
        description="去重后的订单编号数量。口径见《数据字典》第二十六条。",
        allowed_dims=["月份", "季度", "品类", "客户", "国家", "城市", "区域", "员工"],
        required_params=["date"],
    ),
    Metric(
        code="customer_cnt",
        name="下单客户数",
        aliases=["客户数", "下单客户数", "多少客户", "活跃客户"],
        domain="order",
        expr="COUNT(DISTINCT o.customer_id)",
        unit="家",
        chart_hint="card",
        description="区间内产生过订单的客户去重数。",
        allowed_dims=["月份", "季度", "国家", "城市", "区域"],
        required_params=["date"],
    ),
    Metric(
        code="aov",
        name="客单价",
        aliases=["客单价", "平均订单金额", "单均金额"],
        domain="order",
        expr="SUM(i.line_amount) / NULLIF(COUNT(DISTINCT o.order_id), 0)",
        unit="元",
        chart_hint="line",
        description="销售额 ÷ 去重订单数（使用 NULLIF 防除零）。口径见《数据字典》第十六条。",
        allowed_dims=["月份", "季度", "品类", "区域", "国家"],
        required_params=["date"],
    ),
    Metric(
        code="qty",
        name="销量",
        aliases=["销量", "卖了多少件", "销售数量", "件数", "出货量"],
        domain="order",
        expr="SUM(i.quantity)",
        unit="件",
        chart_hint="bar",
        description="订单明细的购买数量合计。口径见《数据字典》第二十七条。",
        allowed_dims=["月份", "品类", "商品", "区域", "国家"],
        required_params=["date"],
    ),
    Metric(
        code="discount_rate",
        name="平均折扣率",
        aliases=["折扣率", "平均折扣", "折扣水平", "打了多少折"],
        domain="order",
        expr="SUM(i.unit_price * i.quantity * COALESCE(i.discount, 0)) / NULLIF(SUM(i.unit_price * i.quantity), 0)",
        unit="",
        chart_hint="line",
        description="按金额加权的平均折扣，取值 0~1（空折扣按 0 处理）。口径见《促销折扣审批规范》与《数据字典》第三十二条。",
        allowed_dims=["月份", "品类", "客户", "区域", "国家"],
        required_params=["date"],
    ),
    Metric(
        code="freight",
        name="运费合计",
        aliases=["运费", "物流费用", "运输成本"],
        domain="order_head",
        expr="SUM(o.freight)",
        unit="元",
        chart_hint="bar",
        description="订单头表的 Freight 字段合计（每单只算一次，需用 order_head 域避免明细放大）。口径见《数据字典》第十一条。",
        allowed_dims=["月份", "承运商", "国家", "区域"],
        required_params=["date"],
    ),
    Metric(
        code="avg_ship_days",
        name="平均发货时长",
        aliases=["发货时长", "平均发货天数", "履约时效", "多久发货"],
        domain="order_head",
        expr="AVG((o.shipped_date - o.order_date)::double precision) FILTER (WHERE o.shipped_date IS NOT NULL)",
        unit="天",
        chart_hint="line",
        description="下单到发货的自然天数，自动排除未发货订单（ShippedDate 为空）。口径见《数据字典》第三十二条。",
        allowed_dims=["月份", "承运商", "区域", "国家"],
        required_params=["date"],
    ),
    Metric(
        code="late_order_cnt",
        name="逾期订单数",
        aliases=["逾期订单", "超期订单", "延迟发货订单"],
        domain="order_head",
        expr="COUNT(*) FILTER (WHERE o.shipped_date > o.required_date)",
        unit="单",
        chart_hint="card",
        description="实际发货日期晚于要求日期的订单数。口径见《数据字典》第九条。",
        allowed_dims=["月份", "承运商", "区域", "国家", "客户"],
        required_params=["date"],
    ),
    Metric(
        code="product_cnt",
        name="商品数",
        aliases=["商品数", "商品数量", "SKU数", "多少个商品"],
        domain="product",
        expr="COUNT(*)",
        unit="个",
        chart_hint="card",
        description="商品表中的全部商品条目数（含已停售）；可结合库存状态或预警等级维度区分在售与停售。",
        allowed_dims=["品类", "库存状态", "预警等级"],
        required_params=[],
    ),
    Metric(
        code="stock_qty",
        name="库存量",
        aliases=["库存", "库存量", "现有库存", "存货"],
        domain="product",
        expr="SUM(p.units_in_stock)",
        unit="件",
        chart_hint="bar",
        description="UnitsInStock 当前可用库存合计。口径见《库存预警管理办法》。",
        allowed_dims=["品类", "商品", "库存状态", "预警等级"],
        required_params=[],
    ),
    Metric(
        code="below_reorder",
        name="低于再订货点商品数",
        aliases=["低于再订货点", "库存不足商品数", "需要补货的商品", "库存预警商品数"],
        domain="product",
        expr="COUNT(*) FILTER (WHERE p.discontinued = 0 AND p.units_in_stock < p.reorder_level)",
        unit="个",
        chart_hint="card",
        description="在售商品（discontinued=0）中库存量小于再订货点的商品数量；停售商品不参与预警，口径见《库存预警管理办法》第六条。",
        allowed_dims=["品类", "商品", "预警等级"],
        required_params=[],
    ),
]

METRIC_BY_CODE: dict[str, Metric] = {m.code: m for m in METRICS}
METRIC_BY_NAME: dict[str, Metric] = {m.name: m for m in METRICS}


def default_required_params(domain: str) -> list[str]:
    """根据分析域是否具备时间列推导默认必填参数（兼容未建 required_params 列的数据库表）。"""
    dom = DOMAINS.get(domain)
    if dom and dom.get("time_col"):
        return ["date"]
    return []


def dedupe_aliases(metric: Metric, *, include_name: bool = False) -> list[str]:
    """保序去重指标别名（按归一化文本判重），避免落库 JSONB 出现重复项。"""
    raw = [metric.name, *metric.aliases] if include_name else list(metric.aliases)
    name_norm = normalize_alias_text(metric.name)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        text = (item or "").strip()
        norm = normalize_alias_text(text)
        if not norm or norm in seen:
            continue
        if not include_name and norm == name_norm:
            continue
        seen.add(norm)
        out.append(text)
    return out


def validate_metrics(items: list[Metric] | None = None) -> list[str]:
    """校验指标定义合法性，返回错误列表（空列表表示全部通过）。"""
    metrics = METRICS if items is None else items
    errors: list[str] = []
    if not metrics:
        return ["指标列表为空"]

    seen_codes: set[str] = set()
    alias_owner: dict[str, str] = {}

    for m in metrics:
        if not (m.code or "").strip():
            errors.append(f"存在空 code 的指标：{m.name!r}")
            continue
        if m.code in seen_codes:
            errors.append(f"指标 code 重复：{m.code}")
        seen_codes.add(m.code)

        if not (m.name or "").strip():
            errors.append(f"指标 {m.code} 缺少 name")
        if not (m.expr or "").strip():
            errors.append(f"指标 {m.code} 缺少 expr")

        if m.domain not in DOMAINS:
            errors.append(f"指标 {m.code} 引用了不存在的 domain={m.domain!r}")
        else:
            valid_dims = DIMS.get(m.domain, {})
            bad_dims = [d for d in m.allowed_dims if d not in valid_dims]
            if bad_dims:
                errors.append(
                    f"指标 {m.code}（域={m.domain}）包含未定义维度：{bad_dims}"
                )
            bad_params = [p for p in m.required_params if p not in VALID_REQUIRED_PARAMS]
            if bad_params:
                errors.append(f"指标 {m.code} 包含未知 required_params：{bad_params}")
            if "date" in m.required_params and not DOMAINS[m.domain].get("time_col"):
                errors.append(
                    f"指标 {m.code}（域={m.domain} 无时间列）不应声明 required_params=['date']"
                )

        for raw_alias in [m.name, *m.aliases]:
            norm = normalize_alias_text(raw_alias)
            if not norm:
                continue
            prev = alias_owner.get(norm)
            if prev is not None and prev != m.code:
                errors.append(
                    f"别名 {raw_alias!r}（归一化={norm!r}）同时属于 {prev} 和 {m.code}"
                )
            else:
                alias_owner[norm] = m.code

    return errors


def all_aliases(items: list[Metric] | None = None) -> dict[str, str]:
    """归一化别名 -> 指标 code，按别名长度降序排列（优先命中更具体的长别名）。"""
    metrics = METRICS if items is None else items
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in metrics:
        for raw_alias in [m.name, *m.aliases]:
            norm = normalize_alias_text(raw_alias)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            pairs.append((norm, m.code))
    # Python sort 稳定：同长度按 metrics 声明顺序保留，长别名排在前面
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return dict(pairs)


def match_metric_by_alias(
    question: str,
    items: list[Metric] | None = None,
) -> Metric | None:
    """零 token 规则匹配：大小写与空白无关，且按最长别名优先命中。"""
    norm_q = normalize_alias_text(question)
    if not norm_q:
        return None
    metrics = METRICS if items is None else items
    by_code = {m.code: m for m in metrics}
    for norm_alias, code in all_aliases(metrics).items():
        if norm_alias in norm_q:
            return by_code.get(code)
    return None


def catalog_text(items: list[Metric] | None = None) -> str:
    """塞给 LLM 的指标清单。列清楚域与可用维度，模型才不会乱填。"""
    lines = []
    for m in items or METRICS:
        lines.append(
            f"- {m.code} | {m.name} | 域={m.domain} | 维度={','.join(m.allowed_dims)} | {m.description}"
        )
    return "\n".join(lines)
