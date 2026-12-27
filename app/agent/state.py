"""Agent 图的共享状态定义（State）。

LangGraph 核心机制说明：
1. 未声明 Reducer 的字段默认是“覆盖更新（Last-Value）”，例如 `rewritten`、`route`；
2. 声明了 `Annotated[T, reducer_fn]` 的字段会走自定义合并函数，例如 `trace`；
3. `total=False` 允许每个节点只返回自己更新的局部字段字典（Delta Update），无需拷贝整个 State。
"""
from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from app.config import settings

# 精确路由与分支字面量类型：供条件边路由函数标注返回值，兼顾静态检查与图拓扑自文档化
Route = Literal["kb", "sql", "both", "direct"]
RouteSource = Literal["rule", "llm", "fallback"]
AfterRetrieveBranch = Literal["text2sql", "merge"]
GradeAction = Literal["pass", "retry"]
# D19：区分质检真实结论，避免满额重试仍低分时对外误报为 "pass"
GradeResult = Literal["pass", "retry", "exhausted"]
ExpandSource = Literal["llm", "rule", "fallback"]


class GradeRecord(TypedDict, total=False):
    """单次检索质量评估（grade）快照，用于追踪自反思重试全过程与评测观测。"""

    attempt: int            # 第几次检索（0=首轮，1=第1次重试，2=第2次重试）
    query: str              # 本轮实际用于检索的查询词（retrieval_query）
    top_score: float        # 本轮检索最高置信度（0~1）
    threshold: float        # 判定阈值（settings.grade_threshold）
    retrieved_count: int    # 本轮召回片段数
    top_sources: list[str]  # 本轮排名前列的来源标签，供 LLM 反思为什么偏题
    result: GradeResult     # pass（达标）/ retry（低分重试）/ exhausted（满额仍未达标）


class Turn(TypedDict, total=False):
    """单轮结构化对话记忆（由 Checkpointer 按 thread_id 跨轮持久化）。

    除原始问答外，额外保留 `rewritten` 与 `sql_range` 两个关键锚点：
    - `rewritten`：上一轮指代消解后的独立问题，方便下一轮准确继承主语与指标；
    - `sql_range`：上一轮实际查库的时间区间 [start, end]，解决连续追问（如“那上个月呢”→“哪几个品类最高”）的时间继承。
    """

    user: str
    rewritten: str
    assistant: str
    route: str
    sql_range: list[str | None] | None


def _append_or_trim_turns(
    existing: list[Turn] | None,
    update: list[Turn] | None,
) -> list[Turn]:
    """turns 字段专用滑动窗口 Reducer：自动追加并裁剪到最近 N 轮，防止长会话 Token 与 Checkpoint 膨胀。

    更新语义约定：
    - 入口 `initial_state()` **不传** `turns` 键（依赖 `total=False`）：自动继承 checkpointer 中该 thread_id 的历史；
    - 传入 `None`：保持已有记忆不变；
    - 传入 `[]`：显式清空该会话记忆（用于重置会话上下文）；
    - 传入非空 list（由 `verify` 节点在每轮结束前写入本轮 `Turn`）：追加到尾部并按 `settings.history_max_turns` 裁剪。
    """
    if update is None:
        return list(existing or [])
    if len(update) == 0:
        return []
    max_turns = max(int(settings.history_max_turns), 1)
    merged = [*(existing or []), *update]
    return merged[-max_turns:]


def _append_or_reset_trace(
    existing: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """trace 字段专用 Reducer：节点返回非空列表自动追加，新一轮传空列表 `[]` 自动清零。

    为什么不直接用 `operator.add`？
    在挂载 checkpointer（MemorySaver / AsyncPostgresSaver）的多轮会话里，
    同一 thread_id 会保留上一轮快照。若直接用 `operator.add`，下一轮入口 `initial_state()`
    传入 `"trace": []` 只会算出 `old_trace + []`，导致上一轮轨迹残留并污染本轮。
    约定：
    - 传入 `[]`：显式清空（仅用于每轮入口 `initial_state()`）
    - 传入非空 list：追加到轨迹尾部（各节点执行完毕返回 `{"trace": ["节点名"]}`）
    - 传入 `None`（或节点不返回 trace 键）：保持原轨迹不变
    """
    if update is None:
        return list(existing or [])
    if len(update) == 0:
        return []
    return [*(existing or []), *update]


class Citation(TypedDict, total=False):
    ref: int
    chunk_id: int
    doc_id: int
    doc_name: str
    page_no: int | None
    section_path: str | None
    snippet: str
    score: float


class AgentState(TypedDict, total=False):
    # ---- 输入与跨轮记忆 ----
    query: str                                          # 本轮原始问题
    history: str                                        # 渲染好的多轮历史纯文本（优先由 turns 生成，缺省时兼容外部传入）
    turns: Annotated[list[Turn], _append_or_trim_turns] # 跨轮持久化对话记忆（滑动窗口，默认最近 6 轮）

    # ---- 中间态 ----
    rewritten: str                                      # 指代消解后的规范问题（专供路由、最终回答与跨轮记忆，禁止被重试扩写污染）
    retrieval_query: str                                # 专供知识库检索与重试扩写迭代使用的查询词（与 rewritten 解耦）
    route: Route                                        # 四分类路由结果（注意：节点名不能也叫 route）
    route_source: RouteSource | Literal[""]             # 路由决策来源：rule（规则短路）/ llm / fallback（兜底）
    clarify_question: str                               # 参数不全时反问
    retrieved: list[dict]                               # 知识库召回
    sql_result: dict | None                             # 语义层查询结果
    citations: list[Citation]
    retry: int                                          # 重试次数，上限 settings.max_retry
    grade_action: GradeAction | Literal[""]             # pass / retry，给条件边分支路由使用
    grade_result: GradeResult | Literal[""]             # pass（真达标）/ retry（重试）/ exhausted（重试耗尽，转拒答或降级）
    grade_history: list[GradeRecord]                    # 每轮质检的分数、查询词与决策轨迹（D19 自反思可观测性）
    kb_degraded: bool                                   # both 路线文档满额重试仍低分时的部分降级标记

    # ---- 输出与可观测性 ----
    answer: str
    usage: dict                                         # {"token_in": n, "token_out": n}
    timings: dict                                       # 各节点累计耗时（ms），重试时按节点累加
    trace: Annotated[list[str], _append_or_reset_trace] # 节点执行轨迹，Reducer 自动追加
    error: str | None
