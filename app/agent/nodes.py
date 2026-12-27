"""图里的每个节点。每个节点只做一件事，返回要合并进 State 的增量（Delta）。"""
from __future__ import annotations

import time

from app.agent import prompts
from app.agent.state import AfterRetrieveBranch, AgentState, GradeAction, Route
from app.agent.tools import metric_tool
from app.config import settings
from app.llm import chat
from app.rag.ask import REFUSAL_ANSWER, build_citations, should_refuse, verify_citations
from app.rag.retriever import retrieve as rag_retrieve

# 合法四分类路由集合，用于路由节点输出清洗与条件边兜底
_VALID_ROUTES: set[str] = {"kb", "sql", "both", "direct"}

# 检索重试各轮次的递进扩写提示词（避免第 1、2 次重试重复拼接同一段后缀）
_RETRY_EXPANSION_HINTS: tuple[str, ...] = (
    "依据 标准 口径 规定",
    "条款 细则 阈值 审批",
)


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
    """首轮指代消解节点：结合多轮对话历史，把省略主语/代词的提问改写为独立完整问题。

    注意：检索失败时的查询扩写已拆到独立节点 `expand_query`，
    这样本节点每轮对话只执行一次，避免重试时重复调用指代消解 LLM。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    query = state["query"]
    history = state.get("history") or ""

    rewritten = query
    usage = {"token_in": 0, "token_out": 0}

    if history.strip():
        try:
            text, usage = await chat(
                prompts.REWRITE_TEMPLATE.format(history=history, question=query),
                system=prompts.REWRITE_SYSTEM,
                temperature=0,
            )
            rewritten = text.strip().strip('"') or query
        except Exception:
            rewritten = query

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "step", "name": "rewrite", "ms": elapsed_ms})
    return {
        "rewritten": rewritten,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "rewrite", elapsed_ms),
        "trace": ["rewrite"],
    }


# ---------------------------------------------------------------
async def expand_query(state: AgentState, config: dict) -> dict:
    """重试查询扩写节点（仅由 grade 重试分支触发，之后直接进入 retrieve）。

    设计原因（拆出独立节点、不回流到 rewrite / route_node）：
    1. 避免重试时重复消耗 rewrite 和 route_node 的 LLM Token；
    2. 避免追加制度关键词后把原本的 `both` 路线误改判成 `kb`（防止路由漂移丢弃已查好的 sql_result）；
    3. 按重试轮次递进追加不同维度的检索提示词，提升二次召回覆盖率。
    """
    t0 = time.perf_counter()
    emit = _emit(config)
    retry = max(int(state.get("retry", 1)), 1)
    base = (state.get("rewritten") or state["query"]).strip()

    # 按重试轮次挑选不同的扩写词组，避免多次重试反复追加同一段文本
    hint = _RETRY_EXPANSION_HINTS[min(retry - 1, len(_RETRY_EXPANSION_HINTS) - 1)]
    expanded = base if hint in base else f"{base} {hint}"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "step", "name": "expand_query", "retry": retry, "ms": elapsed_ms})
    return {
        "rewritten": expanded,
        "timings": _add_timing(state, "expand_query", elapsed_ms),
        "trace": ["expand_query"],
    }


# ---------------------------------------------------------------
async def route(state: AgentState, config: dict) -> dict:
    """四分类路由节点：将问题分流到 kb / sql / both / direct 四条路线。"""
    t0 = time.perf_counter()
    emit = _emit(config)
    label: Route = "kb"
    usage = {"token_in": 0, "token_out": 0}

    try:
        text, usage = await chat(
            prompts.ROUTE_TEMPLATE.format(
                history=state.get("history") or "（无历史）",
                question=state.get("rewritten") or state["query"],
            ),
            system=prompts.ROUTE_SYSTEM,
            temperature=0,
            max_tokens=8,
        )
        cleaned = text.strip().lower()
        if cleaned in _VALID_ROUTES:
            label = cleaned  # type: ignore[assignment]
    except Exception:
        label = "kb"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "route", "route": label})
    return {
        "route": label,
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
    """知识库混合检索节点（向量 + 关键词 RRF + Rerank）。"""
    t0 = time.perf_counter()
    emit = _emit(config)
    question = state.get("rewritten") or state["query"]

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
    """检索质量判定：分数太低就触发重试（走 expand_query → retrieve），最多 settings.max_retry 次。

    这是 LangGraph 相对普通 Chain 的核心价值——有环、有状态、能自反思。
    """
    emit = _emit(config)
    route_name = state.get("route", "kb")
    retry = state.get("retry", 0)

    if route_name in ("sql", "direct"):
        return {"grade_action": "pass", "trace": ["grade"]}

    retrieved = state.get("retrieved") or []
    top_score = max((float(c.get("score", 0)) for c in retrieved), default=0.0)

    if top_score < settings.grade_threshold and retry < settings.max_retry:
        emit({"type": "step", "name": "grade", "result": "retry", "score": round(top_score, 3)})
        # 重试前同步清空 retrieved 与 citations，防止上一轮低质量引用残留
        return {
            "retry": retry + 1,
            "retrieved": [],
            "citations": [],
            "grade_action": "retry",
            "trace": ["grade"],
        }

    emit({"type": "step", "name": "grade", "result": "pass", "score": round(top_score, 3)})
    return {"grade_action": "pass", "trace": ["grade"]}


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
    if route_name == "kb":
        refuse_flag, top_score = should_refuse(retrieved)
        if refuse_flag:
            emit({"type": "step", "name": "refuse", "score": round(top_score, 3)})
            emit({"type": "token", "text": REFUSAL_ANSWER})
            return {
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "timings": _add_timing(state, "generate", 0),
                "trace": ["generate"],
            }

    context = prompts.build_context(retrieved)
    sql_block = "（无）"
    if sql_result and sql_result.get("ok"):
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

    messages = [
        {"role": "system", "content": prompts.ANSWER_SYSTEM},
        {
            "role": "user",
            "content": prompts.ANSWER_TEMPLATE.format(
                history=state.get("history") or "（无）",
                context=context,
                sql_block=sql_block,
                question=state.get("rewritten") or state["query"],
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
        return {"answer": "".join(answer_parts), "error": msg, "trace": ["generate"]}

    answer = "".join(answer_parts)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    emit({"type": "step", "name": "generate", "ms": elapsed_ms})
    return {
        "answer": answer,
        "usage": _add_usage(state, usage),
        "timings": _add_timing(state, "generate", elapsed_ms),
        "trace": ["generate"],
    }


# ---------------------------------------------------------------
async def verify(state: AgentState, config: dict) -> dict:
    """引用编号校验：兼容全角/多编号，越界与零来源幻觉直接剔除，并保留原始 ref 防前端卡片错位。"""
    answer = state.get("answer") or ""
    citations = state.get("citations") or []

    # 流式场景保留原编号（renumber=False），避免正文跳字；每条保留的 citation 携带对应 ref 供前端渲染
    checked = verify_citations(answer, citations, renumber=False)

    if checked["dropped"]:
        _emit(config)({"type": "step", "name": "verify", "dropped": checked["dropped"]})

    return {
        "answer": checked["answer"],
        "citations": checked["citations"],
        "trace": ["verify"],
    }
