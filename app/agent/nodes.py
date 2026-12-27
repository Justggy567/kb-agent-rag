"""图里的每个节点。每个节点只做一件事，返回要合并进 State 的增量（Delta）。"""
from __future__ import annotations

import logging
import re
import time
from datetime import date

from app.agent import prompts
from app.agent.state import (
    AfterRetrieveBranch,
    AgentState,
    ExpandSource,
    GradeAction,
    GradeRecord,
    GradeResult,
    Route,
    RouteSource,
    Turn,
)
from app.agent.tools import metric_tool
from app.config import settings
from app.llm import chat
from app.rag.ask import REFUSAL_ANSWER, build_citations, should_refuse, verify_citations
from app.rag.retriever import retrieve as rag_retrieve
from app.semantic.metrics import match_metric_by_alias

logger = logging.getLogger(__name__)

# 合法四分类路由集合，用于路由节点输出清洗与条件边兜底
_VALID_ROUTES: set[str] = {"kb", "sql", "both", "direct"}

# 路由标签首尾常见噪声字符（标点、中英文引号、Markdown 星号/反引号、冒号等）
_ROUTE_EDGE_STRIP_CHARS = " \t\r\n`'\"“”‘’「」『』【】[]()（）*#：:。.,，!！?？;；-"

# 使用英文负向环视 (?<![a-z]) / (?![a-z]) 替代 \b：
# Python3 正则默认 Unicode，中文也属于 \w，导致 "分类是sql。" 中 \b 失效；
# 改用负向环视既能识别紧贴中文的标签，又不会误把 "mysql"/"bidirectional" 里的子串切出来
_ROUTE_TOKEN_RE = re.compile(r"(?<![a-z])(kb|sql|both|direct)(?![a-z])", re.IGNORECASE)

# 去除空白与常见标点，用于纯闲聊的整句锚定匹配
_DIRECT_STRIP_RE = re.compile(r"[\s,，.。!！?？~～、;；:：'\"“”‘’()（）]+")

# 纯闲聊/寒暄/感谢/自我介绍整句正则（必须整句命中，严禁子串匹配，防 "你好，查下上月销售额" 被误杀）
_DIRECT_EXACT_RE = re.compile(
    r"^(?:"
    r"(?:你好|您好|哈喽|嗨|hello|hi|hey|早上好|早安|上午好|中午好|下午好|晚上好|在吗|在不在)"
    r"(?:呀|啊|哦|嘛|呢)?|"
    r"(?:(?:明白了|知道了|懂了|好的|收到|ok|okay)?(?:非常|十分|太|多)?"
    r"(?:谢谢|感谢)(?:你|您)?(?:呀|啊|哦|啦|了)?)|"
    r"(?:thanks?|thankyou|明白了|知道了|懂了|好的|收到|ok|okay)(?:呀|啊|哦|啦|了)?|"
    r"(?:再见|拜拜|回见|回头见|下次见|bye|goodbye|886)(?:呀|啦)?|"
    r"(?:(?:你好|您好)?(?:请问)?(?:你是谁|你叫什么(?:名字)?|介绍一下你自己|"
    r"你能(?:帮我)?做什么|你会做什么|你有什么功能|怎么使用你|怎么用你))"
    r")$",
    re.IGNORECASE,
)

# 知识库制度/标准/口径/审批/能力边界特征
_KB_SIGNAL_RE = re.compile(
    r"第[一二三四五六七八九十百零〇0-9]+[条款章节]|"
    r"规定|规范|制度|流程|细则|手册|数据字典|"
    r"审批|由谁审批|分几档|阈值|标准|口径|门槛|判定条件|分级|"
    r"怎么划分|如何划分|按什么.{0,6}划分|用哪个单价|怎么算|如何计算|计算公式|计算方式|"
    r"退货窗口|窗口期|无理由退货|退货政策|退货申请|"
    r"红色预警|橙色预警|黄色预警|库存预警|预警分级|"
    r"超标|达标|合规|还能受理|不予受理|能算出|能不能算"
)

# 显式“按某规范/标准去查数”引导词（排除“按什么标准/根据哪条标准”这类纯制度发问）
_BOTH_PREFIX_RE = re.compile(
    r"(?:按|按照|依据|根据|参照)(?!什么|哪).{0,14}(?:标准|规范|制度|规则|阈值|口径|分级|时效)"
)

# 显式“实际数值与标准/阈值对照”问法（如“有没有超过审批阈值”、“是否达标”）
_BOTH_COMPARE_RE = re.compile(
    r"(?:有没有|是否|有无|有没有达到|是否达到|是否超过|有没有超过|超没超|超过了).{0,10}"
    r"(?:阈值|标准|规范|门槛|窗口|上限|下限|预警|红线)|"
    r"(?:是否达标|是否超标|达不达标|超不超标)"
)

# 数据库实体/记录实例枚举词（必须查业务表行数据才能回答；有意排除“哪个部门/由谁审批”等制度问法）
_DATA_ENTITY_ENUM_RE = re.compile(
    r"哪些(?:订单|商品|产品|客户|承运商|品类|区域|国家|城市|员工)|"
    r"哪个(?:区域|品类|国家|城市|客户|商品|产品|承运商|员工)|"
    r"哪几个(?:区域|品类|国家|城市|客户|商品|承运商)|"
    r"有几家|几家(?:客户|承运商|公司)?|"
    r"多少张(?:订单)?|多少单|多少笔|多少个?(?:订单|商品|客户)|"
    r"有多少(?:商品|订单|客户|逾期|超期)|"
    r"分别(?:是|为)多少|实际(?:值|是|为|多少)"
)

# 统计聚合 / 排名 / 趋势特征（注意：单独出现“最高/最长”可能问规则如“最长退货窗口”，不可单独触发 both）
_DATA_STAT_RE = re.compile(
    r"top\s*\d+|前\s*[0-9一二两三四五六七八九十]+\s*[名个家条位]?|"
    r"排名前|排名|趋势|分布|占比|环比|同比|"
    r"最高|最低|最多|最少|最长|最短|平均|合计|总计|总额|一共多少",
    re.IGNORECASE,
)

# 补充实时快照类时间词（其余完整时间表达式直接复用 D15 的 metric_tool.resolve_time_hint）
_NOW_TIME_RE = re.compile(r"当前|现在|目前")

# 跨语义边界词：既常涉文档定义又常涉查库筛选（如“再订货点”“毛利率”），规则层不擅自短路 sql，交给 LLM 细判
_BORDERLINE_SQL_BLOCK_RE = re.compile(r"再订货点|毛利率")

# 检索重试各轮次的递进扩写提示词（避免第 1、2 次重试重复拼接同一段后缀）
_RETRY_EXPANSION_HINTS: tuple[str, ...] = (
    "依据 标准 口径 规定",
    "条款 细则 阈值 审批",
)

# 改写器常见冗余前缀（LLM 偶尔输出 "改写后的问题：..." / "检索词：..." 等说明性抬头）
_REWRITE_PREFIX_RE = re.compile(
    r"^(?:改写后的(?:完整)?问题|重写后的(?:完整)?问题|完整问题|改写结果|重写结果|"
    r"新的?检索词|扩写后的?检索词|检索词|查询词|改写|扩写|输出|问题)\s*[:：]\s*"
)

# 改写器首尾噪点引号与空白（保留句末问号/句号，仅剥离成对引号与反引号）
_REWRITE_STRIP_CHARS = " \t\r\n`'\"“”‘’「」『』"

# 改写器拒绝/元解释异常输出特征（命中则安全回退到用户原问题或规则扩写）
_REWRITE_REFUSAL_RE = re.compile(
    r"^(?:抱歉|对不起|很抱歉|无法改写|无法重写|无法扩写|请问您|我无法)"
)

# D19 both 路线部分降级时（SQL 有数但文档重试耗尽仍低分）注入到 context 的防幻觉约束
_BOTH_KB_DEGRADED_CONTEXT = (
    "（知识库经多次检索仍未命中与该问题相关的制度或标准文档。"
    "请仅客观陈述下方【数据库查询结果】中的实际业务数据，并明确告知用户知识库中未查到对应的制度标准或阈值，"
    "不要臆造标准，也不要输出任何 [n] 引用编号。）"
)


def _is_direct_chitchat(question: str) -> bool:
    """判断是否为纯寒暄/感谢/自我介绍整句（供 rewrite 零成本短路与规则快车道共享）。"""
    compact = _DIRECT_STRIP_RE.sub("", (question or "").strip())
    return bool(compact and _DIRECT_EXACT_RE.match(compact))


def _clean_rewritten(raw: str | None, fallback: str, max_len: int = 200) -> str:
    """清洗查询改写器 LLM 输出，容忍引号、Markdown 代码块、冗余前缀与多行解释。

    兜底策略：输出为空、疑似拒绝解释或异常过长（超出 max_len）时，一律安全回退到用户原问题 `fallback`。
    """
    if not raw or not isinstance(raw, str):
        return fallback

    # 1. 过滤 Markdown 代码块围栏，提取有效文本行
    lines = [
        line.strip()
        for line in raw.strip().splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]
    if not lines:
        return fallback

    # 2. 剥离第一行可能存在的 "改写后的问题：" 前缀；若第一行仅有前缀，则顺取下一行
    candidate = _REWRITE_PREFIX_RE.sub("", lines[0]).strip()
    if not candidate and len(lines) > 1:
        candidate = _REWRITE_PREFIX_RE.sub("", lines[1]).strip()

    # 3. 剥离首尾中英文引号、反引号与空白
    candidate = candidate.strip(_REWRITE_STRIP_CHARS).strip()
    if not candidate or len(candidate) > max_len or _REWRITE_REFUSAL_RE.match(candidate):
        return fallback
    return candidate


def _resolve_history(state: AgentState) -> str:
    """统一读取多轮历史文本：优先使用 Checkpointer 持久化的 `turns`，缺省时兼容外部传入的 `history`。"""
    turns = state.get("turns") or []
    if turns:
        return prompts.format_turns(
            turns,
            max_turns=settings.history_max_turns,
            max_chars=settings.history_turn_max_chars,
        )
    return (state.get("history") or "").strip()


def _emit(config: dict):
    """从运行时 config['configurable'] 取出推送回调，避免把不可序列化函数塞进 State。"""
    fn = (config.get("configurable") or {}).get("emit")
    return fn or (lambda _e: None)


def _add_usage(state: AgentState, usage: dict) -> dict:
    """累加本轮多节点消耗的 Token（因为 usage 字段未配 Reducer，属于覆盖语义）。"""
    cur = dict(state.get("usage") or {"token_in": 0, "token_out": 0})
    cur["token_in"] = cur.get("token_in", 0) + usage.get("token_in", 0)
    cur["token_out"] = cur.get("token_out", 0) + usage.get("token_out", 0)
    return cur


def _add_timing(state: AgentState, node_name: str, elapsed_ms: int) -> dict:
    """按节点累计耗时（ms）；同一节点因重试多次执行时累加，不覆盖前一次耗时。"""
    cur = dict(state.get("timings") or {})
    cur[node_name] = cur.get(node_name, 0) + elapsed_ms
    return cur


# ---------------------------------------------------------------
async def rewrite(state: AgentState, config: dict) -> dict:
    """首轮指代消解节点：结合 Checkpointer 持久化的多轮记忆，把省略主语/时间的提问改写为独立完整问题。

    设计细节：
    1. 优先读取 `state["turns"]`（由 AsyncPostgresSaver 按 thread_id 跨轮恢复），缺省时兼容外部传入 `history`；
    2. 首轮无历史，或纯寒暄/感谢整句直接 0ms / 0 Token 短路，不调用改写 LLM；
    3. 注入 `today` 与上轮实际查询时间区间，并用 `_clean_rewritten()` 做脏输出兜底保护；
    4. 检索失败时的查询扩写已拆到独立节点 `expand_query`，本节点每轮只跑一次。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    query = state["query"]
    history = _resolve_history(state)

    rewritten = query
    usage = {"token_in": 0, "token_out": 0}

    if history and not _is_direct_chitchat(query):
        try:
            text, usage = await chat(
                prompts.REWRITE_TEMPLATE.format(
                    today=date.today().isoformat(),
                    history=history,
                    question=query,
                ),
                system=prompts.REWRITE_SYSTEM,
                temperature=0,
            )
            rewritten = _clean_rewritten(text, fallback=query)
        except Exception as exc:
            logger.warning("多轮改写 LLM 调用失败（%s），回退使用原始提问", type(exc).__name__)
            rewritten = query

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit(
        {
            "type": "step",
            "name": "rewrite",
            "ms": elapsed_ms,
            "rewritten": rewritten,
            "changed": rewritten != query,
        }
    )
    return {
        "history": history,
        "rewritten": rewritten,
        # D19：首轮检索词初始值等于规范问句；后续重试仅修改 retrieval_query，确保 rewritten 始终干净
        "retrieval_query": rewritten,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "rewrite", elapsed_ms),
        "trace": ["rewrite"],
    }


# ---------------------------------------------------------------
def _rule_expand_query(base: str, retry: int, tried_queries: set[str] | None = None) -> str:
    """确定性规则扩写：按重试轮次递进追加不同维度的制度检索提示词，确保每次重试查询词互不重复。"""
    clean_base = (base or "").strip()
    tried = tried_queries or set()
    idx = min(max(retry, 1) - 1, len(_RETRY_EXPANSION_HINTS) - 1)
    hint = _RETRY_EXPANSION_HINTS[idx]
    candidate = clean_base if hint in clean_base else f"{clean_base} {hint}".strip()

    # 若恰好与历史已试查询重合，则依次尝试另一组提示词，避免空转浪费一次检索
    if candidate in tried:
        for alt_hint in _RETRY_EXPANSION_HINTS:
            alt = clean_base if alt_hint in clean_base else f"{clean_base} {alt_hint}".strip()
            if alt not in tried:
                return alt
    return candidate


def _clean_expanded_query(
    raw: str | None,
    *,
    tried_queries: set[str],
    max_len: int = 120,
) -> str | None:
    """清洗自反思扩写 LLM 输出；若为空、过长、拒绝输出或与已尝试过的检索词重复，则返回 None 触发规则回退。"""
    cleaned = _clean_rewritten(raw, fallback="", max_len=max_len)
    if not cleaned:
        return None
    normalized_tried = {re.sub(r"\s+", " ", q.strip()) for q in tried_queries if q}
    normalized_cur = re.sub(r"\s+", " ", cleaned.strip())
    if normalized_cur in normalized_tried:
        return None
    return cleaned


async def expand_query(state: AgentState, config: dict) -> dict:
    """重试自反思查询扩写节点（仅由 grade 重试分支触发，之后直接进入 retrieve）。

    D19 架构升级要点：
    1. **语义与检索解耦**：只更新 `retrieval_query`，绝不覆写 `rewritten`，避免扩写噪声污染最终回答与 Checkpointer 记忆；
    2. **不回流 rewrite / route_node**：省掉重复路由 Token，并防止 `both` 路线在扩写后漂移成 `kb`；
    3. **支持 hybrid / llm / rule 三种策略**：
       - `hybrid`（默认）：第 1 次重试调用 LLM 结合上一轮低分诊断做自反思术语改写，第 2 次起走规则递进兜底，兼顾召回质量与延迟；
       - `llm`：每轮重试均尝试 LLM 自反思改写，失败或重复时自动回退规则扩写；
       - `rule`：纯规则递进追加提示词，零 Token、适合离线测试与极速降级。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    retry = max(int(state.get("retry", 1)), 1)

    # 原始规范问题保持纯净；prev_query 是上一轮实际送去检索的查询词
    orig_question = (state.get("rewritten") or state["query"]).strip()
    prev_query = (state.get("retrieval_query") or orig_question).strip()
    grade_history = list(state.get("grade_history") or [])
    tried_queries = {orig_question, prev_query} | {
        str(rec.get("query") or "").strip() for rec in grade_history if rec.get("query")
    }

    strategy = (settings.expand_strategy or "hybrid").strip().lower()
    if strategy not in ("hybrid", "llm", "rule"):
        strategy = "hybrid"

    use_llm = strategy == "llm" or (strategy == "hybrid" and retry == 1)
    usage = {"token_in": 0, "token_out": 0}
    expand_source: ExpandSource = "rule"
    expanded = ""

    if use_llm:
        last_record = grade_history[-1] if grade_history else {}
        prev_score = float(last_record.get("top_score", 0.0))
        prev_sources_list = last_record.get("top_sources") or []
        prev_sources = "、".join(prev_sources_list) if prev_sources_list else "（未命中任何片段）"
        try:
            text, usage = await chat(
                prompts.EXPAND_QUERY_TEMPLATE.format(
                    question=orig_question,
                    prev_query=prev_query,
                    prev_score=prev_score,
                    threshold=settings.grade_threshold,
                    prev_sources=prev_sources,
                ),
                system=prompts.EXPAND_QUERY_SYSTEM,
                temperature=0.2,
                max_tokens=settings.expand_max_tokens,
            )
            cleaned = _clean_expanded_query(text, tried_queries=tried_queries)
            if cleaned:
                expanded = cleaned
                expand_source = "llm"
            else:
                logger.warning("自反思扩写输出无效或重复（%r），降级走规则扩写", text)
                expanded = _rule_expand_query(prev_query, retry, tried_queries)
                expand_source = "fallback"
        except Exception as exc:
            logger.warning("自反思扩写 LLM 调用失败（%s），降级走规则扩写", type(exc).__name__)
            expanded = _rule_expand_query(prev_query, retry, tried_queries)
            expand_source = "fallback"
    else:
        # 规则模式或 hybrid 第 2 次重试：以原问题/上轮检索词递进扩写，避免重复并控制延迟
        base_for_rule = prev_query if strategy == "rule" else orig_question
        expanded = _rule_expand_query(base_for_rule, retry, tried_queries)
        expand_source = "rule"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit(
        {
            "type": "step",
            "name": "expand_query",
            "retry": retry,
            "source": expand_source,
            "query": expanded,
            "ms": elapsed_ms,
        }
    )
    return {
        "retrieval_query": expanded,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "expand_query", elapsed_ms),
        "trace": ["expand_query"],
    }


# ---------------------------------------------------------------
def _clean_route(raw: str | None) -> Route | None:
    """清洗 LLM 返回的四分类路由标签，容忍标点、引号、Markdown 与前缀说明。

    设计取舍：
    1. 去首尾噪点后精确命中白名单，O(1) 返回；
    2. 若夹杂说明文字（如 "分类是sql。"、"**both**"），用英文边界正则提取所有合法标签：
       - 去重后恰好只有 1 个标签 -> 采信；
       - 命中 0 个或多个互斥标签（如 "不是 kb 而是 sql"）-> 视为存在歧义，返回 None 走兜底策略。
    """
    if not raw or not isinstance(raw, str):
        return None

    stripped = raw.strip().strip(_ROUTE_EDGE_STRIP_CHARS).lower()
    if stripped in _VALID_ROUTES:
        return stripped  # type: ignore[return-value]

    matches = {m.group(1).lower() for m in _ROUTE_TOKEN_RE.finditer(raw)}
    if len(matches) == 1:
        return next(iter(matches))  # type: ignore[return-value]
    return None


def _extract_route_signals(question: str) -> dict[str, bool]:
    """抽取问题的制度信号、数据查询信号与双意图信号（供规则快车道与启发式兜底共享）。"""
    return {
        "kb": bool(_KB_SIGNAL_RE.search(question)),
        "both_prefix": bool(_BOTH_PREFIX_RE.search(question)),
        "both_compare": bool(_BOTH_COMPARE_RE.search(question)),
        "entity_enum": bool(_DATA_ENTITY_ENUM_RE.search(question)),
        "stat": bool(_DATA_STAT_RE.search(question)),
        # 直接复用 D13 语义层指标别名表与 D15 时间解析器，避免在路由层重复维护第二套词表
        "has_metric": match_metric_by_alias(question) is not None,
        "has_time": (
            metric_tool.resolve_time_hint(question) is not None
            or bool(_NOW_TIME_RE.search(question))
        ),
        "borderline": bool(_BORDERLINE_SQL_BLOCK_RE.search(question)),
    }


def _rule_route(question: str) -> Route | None:
    """高精确率规则快车道（Precision 优先，宁可放行给 LLM 也绝不误杀）。

    返回值语义：
    - 返回 Route：100% 高置信度命中，直接 0ms / 0 Token 短路；
    - 返回 None：存在跨语义冲突、边界词或长尾表达，放行给 LLM Few-Shot 分类器判断。
    """
    q = (question or "").strip()
    if not q:
        return "direct"

    # 层 1：纯闲聊/感谢/自我介绍整句锚定短路
    if _is_direct_chitchat(q):
        return "direct"

    sig = _extract_route_signals(q)

    # 层 2：显式双意图（制度依据 + 查库实例 / 实际值与阈值对照）-> both
    has_concrete_data = sig["entity_enum"] or sig["stat"] or sig["has_metric"] or sig["has_time"]
    if sig["both_prefix"] and has_concrete_data:
        return "both"
    if sig["both_compare"] and (sig["entity_enum"] or sig["has_metric"] or sig["stat"]):
        return "both"
    if sig["kb"] and sig["entity_enum"]:
        return "both"

    # 层 3：单边高置信度纯制度问法 -> kb（无时间范围、无统计排名、无实体枚举）
    if sig["kb"] and not sig["entity_enum"] and not sig["stat"] and not sig["has_time"]:
        return "kb"

    # 遇到跨边界词（如“再订货点”“毛利率”），不擅自短路 sql，交给 LLM 结合上下文语义判断
    if sig["borderline"]:
        return None

    # 层 4：单边高置信度纯经营数据查询 -> sql（零制度特征，且具备指标/时间/统计组合）
    if not sig["kb"]:
        if sig["has_metric"] and (sig["has_time"] or sig["stat"] or sig["entity_enum"] or "多少" in q):
            return "sql"
        if sig["has_time"] and (sig["stat"] or sig["entity_enum"]):
            return "sql"

    # 其余所有模糊/交叉/长尾问题：不硬猜，交给 LLM
    return None


def _fallback_route(question: str) -> Route:
    """启发式兜底路由：仅在 LLM 异常/输出无法解析或纯规则模式未命中时启用，替代无脑硬编码 'kb'。"""
    rule_hit = _rule_route(question)
    if rule_hit is not None:
        return rule_hit

    sig = _extract_route_signals((question or "").strip())
    has_data = sig["entity_enum"] or sig["stat"] or sig["has_time"] or sig["has_metric"]
    if sig["kb"] and has_data:
        return "both"
    if has_data and not sig["kb"]:
        return "sql"
    return "kb"


# ---------------------------------------------------------------
async def route(state: AgentState, config: dict) -> dict:
    """四分类路由节点：支持 hybrid（规则先跑+LLM）/ llm（纯LLM）/ rule（纯规则）三种策略。

    执行顺序（默认 hybrid）：
    1. 规则快车道 `_rule_route()`：高置信度直接 0ms / 0 Token 短路；
    2. LLM Few-Shot 分类 + `_clean_route()` 脏输出清洗；
    3. LLM 异常或输出歧义时走 `_fallback_route()` 启发式兜底，并记录 `route_source` 便于评测观测。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    question = (state.get("rewritten") or state["query"]).strip()
    strategy = (settings.route_strategy or "hybrid").strip().lower()
    if strategy not in ("hybrid", "llm", "rule"):
        strategy = "hybrid"

    label: Route = "kb"
    source: RouteSource = "fallback"
    usage = {"token_in": 0, "token_out": 0}

    # 阶段 1：规则快车道（hybrid / rule 模式先跑；llm 模式跳过，便于做 A/B 消融对照）
    rule_hit = _rule_route(question) if strategy in ("hybrid", "rule") else None
    if rule_hit is not None:
        label = rule_hit
        source = "rule"
    elif strategy == "rule":
        label = _fallback_route(question)
        source = "fallback"
    else:
        # 阶段 2：LLM Few-Shot 分类 + `_clean_route` 容错清洗
        try:
            text, usage = await chat(
                prompts.ROUTE_TEMPLATE.format(
                    history=state.get("history") or "（无历史）",
                    question=question,
                ),
                system=prompts.ROUTE_SYSTEM,
                temperature=0,
                max_tokens=settings.route_max_tokens,
            )
            cleaned = _clean_route(text)
            if cleaned is not None:
                label = cleaned
                source = "llm"
            else:
                logger.warning("路由 LLM 输出异常无法解析：%r，降级走启发式兜底", text)
                label = _fallback_route(question)
                source = "fallback"
        except Exception as exc:
            logger.warning("路由 LLM 调用异常（%s），降级走启发式兜底", type(exc).__name__)
            label = _fallback_route(question)
            source = "fallback"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "route", "route": label, "source": source})
    return {
        "route": label,
        "route_source": source,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "route", elapsed_ms),
        "trace": ["route_node"],
    }


def route_selector(state: AgentState) -> Route:
    """条件边路由函数（纯函数，只读 state 不产生副作用）。

    精确标注返回类型 `Route`（Literal["kb", "sql", "both", "direct"]），
    确保分支返回值与 `add_conditional_edges` 映射表严格对齐。
    """
    label = state.get("route", "kb")
    if label in _VALID_ROUTES:
        return label  # type: ignore[return-value]
    return "kb"


# ---------------------------------------------------------------
async def retrieve(state: AgentState, config: dict) -> dict:
    """知识库混合检索节点（向量 + 关键词 RRF + Rerank）。

    优先使用独立的 `retrieval_query`（首轮等于 `rewritten`，重试轮为 `expand_query` 产出），
    保证检索词迭代不影响下游生成与多轮记忆里的规范问句 `rewritten`。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    question = (state.get("retrieval_query") or state.get("rewritten") or state["query"]).strip()

    try:
        items = await rag_retrieve(question, top_k=settings.retrieve_top_k)
    except Exception as exc:
        items = []
        emit({"type": "warn", "message": f"知识库检索失败：{exc}"})

    citations = build_citations(items)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "sources", "items": [{k: v for k, v in c.items() if k != "content"} for c in citations]})
    return {
        "retrieved": items,
        "citations": citations,
        "timings": _add_timing(state, "retrieve", elapsed_ms),
        "trace": ["retrieve"],
    }


# ---------------------------------------------------------------
async def text2sql(state: AgentState, config: dict) -> dict:
    """指标语义层查询节点（槽位抽取 -> AST 白名单校验 -> 只读库执行）。"""
    t0 = time.perf_counter()
    emit = _emit(config)
    question = state.get("rewritten") or state["query"]

    try:
        result = await metric_tool.run(question)
    except Exception as exc:
        result = {"ok": False, "error": f"查询执行失败：{exc}"}

    clarify_question = ""
    if result.get("ok"):
        emit({"type": "sql", "sql": result["sql"], "metric": result["metric"]})
        emit(
            {
                "type": "data",
                "chart": result["chart"],
                "columns": result["columns"],
                "rows": result["rows"][:50],
                "metric": result["metric"],
                "range": result.get("range"),
            }
        )
    elif result.get("need_clarify"):
        # 缺必要参数（如时间范围）时推送专门的 clarify 事件，由 generate 节点短路反问
        clarify_question = result.get("clarify_question") or result.get("error") or ""
        emit(
            {
                "type": "clarify",
                "question": clarify_question,
                "missing": result.get("missing") or [],
            }
        )
    else:
        emit({"type": "sql_error", "message": result.get("error", "查询失败")})

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "sql_result": result,
        "clarify_question": clarify_question,
        # 累加槽位抽取 LLM 调用的 token 用量，避免 SQL 路线评测成本漏算
        "usage": _add_usage(state, result.get("usage") or {}),
        "timings": _add_timing(state, "text2sql", elapsed_ms),
        "trace": ["text2sql"],
    }


def after_retrieve(state: AgentState) -> AfterRetrieveBranch:
    """检索后的条件边路由函数：
    - both 路线首轮（尚未查库，`sql_result is None`）：先去 `text2sql` 查业务数据；
    - kb 路线，或 both 路线重试阶段（首轮 `sql_result` 已在 State 中复用）：直接进 `merge`。
    """
    if state.get("route") == "both" and state.get("sql_result") is None:
        return "text2sql"
    return "merge"


# ---------------------------------------------------------------
async def merge(state: AgentState, config: dict) -> dict:
    """多路汇合节点（汇聚 retrieve / text2sql 的结果，统一进入 grade 评估）。"""
    return {"trace": ["merge"]}


# ---------------------------------------------------------------
async def grade(state: AgentState, config: dict) -> dict:
    """检索质量判定：分数低于阈值则触发自反思重试（expand_query → retrieve），最多 settings.max_retry 次。

    D19 关键升级：
    1. 明确区分三种质检结论（grade_result）：
       - `pass`：最高分 >= grade_threshold，检索达标；
       - `retry`：低分且未达 max_retry，清空旧 retrieved/citations 后回环重试；
       - `exhausted`：满额重试后仍低于阈值，强制跳出循环转 generate 执行拒答或部分降级（不再误报为 "pass"）。
    2. 写入 `grade_history` 与 `timings["grade"]`，记录每轮检索词、最高分、来源摘要和决策，便于自反思与评测观测。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    route_name = state.get("route", "kb")
    retry = int(state.get("retry", 0))

    if route_name in ("sql", "direct"):
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "grade_action": "pass",
            "grade_result": "pass",
            "timings": _add_timing(state, "grade", elapsed_ms),
            "trace": ["grade"],
        }

    retrieved = state.get("retrieved") or []
    top_score = max((float(c.get("score", 0.0)) for c in retrieved), default=0.0)
    threshold = float(settings.grade_threshold)
    active_query = (state.get("retrieval_query") or state.get("rewritten") or state["query"]).strip()

    # 提取前 2 条来源标签，写入反思记录（重试清空 retrieved 后，expand_query 仍能看见上轮为何偏题）
    top_sources: list[str] = []
    for item in retrieved[:2]:
        doc_name = str(item.get("doc_name") or "").strip()
        section = str(item.get("section_path") or "").strip()
        label = f"{doc_name}·{section}" if (doc_name and section) else (doc_name or section)
        if label:
            top_sources.append(label)

    history = list(state.get("grade_history") or [])

    if top_score < threshold and retry < settings.max_retry:
        result: GradeResult = "retry"
        record: GradeRecord = {
            "attempt": retry,
            "query": active_query,
            "top_score": round(top_score, 4),
            "threshold": threshold,
            "retrieved_count": len(retrieved),
            "top_sources": top_sources,
            "result": result,
        }
        history.append(record)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        emit(
            {
                "type": "step",
                "name": "grade",
                "result": result,
                "retry": retry + 1,
                "score": round(top_score, 3),
                "threshold": threshold,
                "ms": elapsed_ms,
            }
        )
        # 重试前同步清空 retrieved 与 citations，防止上一轮低质量引用残留
        return {
            "retry": retry + 1,
            "retrieved": [],
            "citations": [],
            "grade_action": "retry",
            "grade_result": result,
            "grade_history": history,
            "timings": _add_timing(state, "grade", elapsed_ms),
            "trace": ["grade"],
        }

    # 区分“真正达标（pass）”与“重试耗尽被迫放行（exhausted）”
    result = "exhausted" if top_score < threshold else "pass"
    record = {
        "attempt": retry,
        "query": active_query,
        "top_score": round(top_score, 4),
        "threshold": threshold,
        "retrieved_count": len(retrieved),
        "top_sources": top_sources,
        "result": result,
    }
    history.append(record)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit(
        {
            "type": "step",
            "name": "grade",
            "result": result,
            "retry": retry,
            "score": round(top_score, 3),
            "threshold": threshold,
            "ms": elapsed_ms,
        }
    )
    return {
        "grade_action": "pass",
        "grade_result": result,
        "grade_history": history,
        "timings": _add_timing(state, "grade", elapsed_ms),
        "trace": ["grade"],
    }


def grade_selector(state: AgentState) -> GradeAction:
    """质量评估后的条件边路由函数，精确标注 `GradeAction`（Literal["pass", "retry"]）。"""
    return "retry" if state.get("grade_action") == "retry" else "pass"


# ---------------------------------------------------------------
async def generate(state: AgentState, config: dict) -> dict:
    """最终回答生成节点（含闲聊、缺参追问、SQL 报错、低分硬拒答四类短路保护）。"""
    from app.llm import stream as llm_stream

    t0 = time.perf_counter()
    emit = _emit(config)
    route_name = state.get("route", "kb")
    sql_result = state.get("sql_result")

    # 1. 纯闲聊短路
    if route_name == "direct":
        answer = (
            "你好，我是企业知识库与经营数据助手。"
            "可以问制度规定，比如「退货窗口是多久」；"
            "也可以问经营数据，比如「上月销售额最高的是哪个品类」。"
        )
        emit({"type": "token", "text": answer})
        return {"answer": answer, "trace": ["generate"]}

    # 2. 缺必要参数追问短路（如 SQL 路线裸问"销售额是多少"未给时间区间，直接礼貌反问）
    clarify_question = (state.get("clarify_question") or "").strip()
    if route_name == "sql" and clarify_question:
        emit({"type": "step", "name": "clarify"})
        emit({"type": "token", "text": clarify_question})
        return {
            "answer": clarify_question,
            "timings": _add_timing(state, "generate", 0),
            "trace": ["generate"],
        }

    # 3. SQL 查不到东西，也没检索到文档
    if route_name == "sql" and sql_result and not sql_result.get("ok"):
        answer = sql_result.get("error") or "这个问题暂时查不到数据。"
        emit({"type": "token", "text": answer})
        return {"answer": answer, "trace": ["generate"]}

    # 4. 知识库路由的检索层硬拒答兜底：召回为空或重试后最高分仍低于阈值，直接短路，不进 LLM 防幻觉
    retrieved = state.get("retrieved") or []
    kb_degraded = False
    if route_name == "kb":
        refuse_flag, top_score = should_refuse(retrieved)
        if refuse_flag:
            emit({"type": "step", "name": "refuse", "reason": "kb_low_score", "score": round(top_score, 3)})
            emit({"type": "token", "text": REFUSAL_ANSWER})
            return {
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "timings": _add_timing(state, "generate", 0),
                "trace": ["generate"],
            }

    # 5. D19 both 路线降级保护：区分“双败硬拒答”与“SQL 成功 + 文档低分部分降级”
    sql_ok = bool(sql_result and sql_result.get("ok"))
    if route_name == "both":
        kb_refuse_flag, kb_top_score = should_refuse(retrieved)
        if kb_refuse_flag and not sql_ok:
            # 5a. 双源均未命中：若 SQL 只是缺必要参数，优先反问补参；否则直接硬拒答防幻觉
            if clarify_question:
                emit({"type": "step", "name": "clarify", "reason": "both_kb_empty_need_clarify"})
                emit({"type": "token", "text": clarify_question})
                return {
                    "answer": clarify_question,
                    "citations": [],
                    "kb_degraded": True,
                    "timings": _add_timing(state, "generate", 0),
                    "trace": ["generate"],
                }
            emit({"type": "step", "name": "refuse", "reason": "both_failed", "score": round(kb_top_score, 3)})
            emit({"type": "token", "text": REFUSAL_ANSWER})
            return {
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "kb_degraded": True,
                "timings": _add_timing(state, "generate", 0),
                "trace": ["generate"],
            }
        if kb_refuse_flag and sql_ok:
            # 5b. 部分降级：SQL 有真实数据，但文档经重试仍低分 -> 丢弃垃圾文档与引用，仅基于 SQL 回答并提示无制度依据
            kb_degraded = True
            retrieved = []
            emit(
                {
                    "type": "step",
                    "name": "degrade",
                    "reason": "kb_low_score_sql_only",
                    "score": round(kb_top_score, 3),
                }
            )

    context = _BOTH_KB_DEGRADED_CONTEXT if kb_degraded else prompts.build_context(retrieved)
    sql_block = "（无）"
    if sql_ok and sql_result:
        raw_range = sql_result.get("range")
        if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
            r_start, r_end = raw_range[0], raw_range[1]
            if r_start and r_end:
                range_text = f"{r_start} 至 {r_end}"
            elif r_start:
                range_text = f"{r_start} 起"
            elif r_end:
                range_text = f"截至 {r_end}"
            else:
                range_text = "不限"
        else:
            range_text = "不限"
        sql_block = (
            f"指标：{sql_result['metric']['name']}"
            f"（单位 {sql_result['metric']['unit'] or '-'}，"
            f"区间 {range_text}）\n"
            + metric_tool.summarize_rows(sql_result)
        )
    elif route_name == "both" and clarify_question:
        # 5c. both 路线文档达标但 SQL 缺参：先答制度规则，并在末尾提示补充查询参数
        sql_block = f"（业务数据暂未查询，缺少必要参数；请在回答完制度规则后，附带礼貌追问：{clarify_question}）"

    # 生成阶段始终读取干净的 rewritten（不含 expand_query 扩写词）
    clean_question = (state.get("rewritten") or state["query"]).strip()
    messages = [
        {"role": "system", "content": prompts.ANSWER_SYSTEM},
        {
            "role": "user",
            "content": prompts.ANSWER_TEMPLATE.format(
                history=state.get("history") or "（无）",
                context=context,
                sql_block=sql_block,
                question=clean_question,
            ),
        },
    ]

    answer_parts: list[str] = []
    usage = {"token_in": 0, "token_out": 0}
    try:
        async for chunk in llm_stream(messages):
            if "delta" in chunk:
                answer_parts.append(chunk["delta"])
                emit({"type": "token", "text": chunk["delta"]})
            elif "usage" in chunk:
                usage = chunk["usage"]
    except Exception as exc:
        msg = f"生成回答时出错：{exc}"
        emit({"type": "error", "message": msg})
        err_delta: dict = {"answer": "".join(answer_parts), "error": msg, "trace": ["generate"]}
        if kb_degraded:
            err_delta["citations"] = []
            err_delta["kb_degraded"] = True
        return err_delta

    answer = "".join(answer_parts)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "step", "name": "generate", "ms": elapsed_ms})
    out_delta: dict = {
        "answer": answer,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "generate", elapsed_ms),
        "trace": ["generate"],
    }
    if kb_degraded:
        # 同步清空 State 中的低分 citations，让下游 verify 自动清除任何潜在的幻觉编号 [1]
        out_delta["citations"] = []
        out_delta["kb_degraded"] = True
    return out_delta


# ---------------------------------------------------------------
async def verify(state: AgentState, config: dict) -> dict:
    """引用编号校验 + 本轮记忆写回（全图唯一通向 END 的出口节点）。

    两项职责：
    1. 引用编号校验：兼容全角/多编号，越界与零来源幻觉直接剔除，并保留原始 ref 防前端卡片错位；
    2. 跨轮记忆写回：无致命错误且回答非空时，将本轮结构化 Turn 追加到 `turns`（由滑动窗口 Reducer 自动裁剪到最近 6 轮），
       随后由 LangGraph Checkpointer 持久化到 PostgreSQL，供同一 thread_id 下一轮自动继承。
    """
    answer = state.get("answer") or ""
    citations = state.get("citations") or []

    # 流式场景保留原编号（renumber=False），避免正文跳字；每条保留的 citation 携带对应 ref 供前端渲染
    checked = verify_citations(answer, citations, renumber=False)
    final_answer = checked["answer"]

    if checked["dropped"]:
        _emit(config)({"type": "step", "name": "verify", "dropped": checked["dropped"]})

    delta: dict = {
        "answer": final_answer,
        "citations": checked["citations"],
        "trace": ["verify"],
    }

    # 仅在正常完成且回答非空时写入会话记忆，避免失败报错污染后续多轮改写
    if not state.get("error") and final_answer.strip():
        max_chars = max(int(settings.history_turn_max_chars), 50)
        summary = final_answer.strip()
        if len(summary) > max_chars:
            summary = summary[:max_chars].rstrip() + "…"

        sql_result = state.get("sql_result")
        sql_range: list[str | None] | None = None
        if isinstance(sql_result, dict) and sql_result.get("ok"):
            raw_range = sql_result.get("range")
            if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                sql_range = [raw_range[0], raw_range[1]]

        turn: Turn = {
            "user": state.get("query") or "",
            "rewritten": state.get("rewritten") or state.get("query") or "",
            "assistant": summary,
            "route": state.get("route") or "",
            "sql_range": sql_range,
        }
        delta["turns"] = [turn]

    return delta
