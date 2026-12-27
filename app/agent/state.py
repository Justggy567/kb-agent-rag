"""Agent 图的共享状态定义（State）。

LangGraph 核心机制说明：
1. 未声明 Reducer 的字段默认是“覆盖更新（Last-Value）”，例如 `rewritten`、`route`；
2. 声明了 `Annotated[T, reducer_fn]` 的字段会走自定义合并函数，例如 `trace`；
3. `total=False` 允许每个节点只返回自己更新的局部字段字典（Delta Update），无需拷贝整个 State。
"""
from __future__ import annotations

from typing import Annotated, Literal, TypedDict

# 精确路由与分支字面量类型：供条件边路由函数标注返回值，兼顾静态检查与图拓扑自文档化
Route = Literal["kb", "sql", "both", "direct"]
RouteSource = Literal["rule", "llm", "fallback"]
AfterRetrieveBranch = Literal["text2sql", "merge"]
GradeAction = Literal["pass", "retry"]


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
    # ---- 输入 ----
    query: str                                          # 本轮原始问题
    history: str                                        # 最近 3 轮对话，拼好的纯文本

    # ---- 中间态 ----
    rewritten: str                                      # 指代消解 / 重试扩写后的查询问题
    route: Route                                        # 四分类路由结果（注意：节点名不能也叫 route）
    route_source: RouteSource | Literal[""]             # 路由决策来源：rule（规则短路）/ llm / fallback（兜底）
    clarify_question: str                               # 参数不全时反问
    retrieved: list[dict]                               # 知识库召回
    sql_result: dict | None                             # 语义层查询结果
    citations: list[Citation]
    retry: int                                          # 重试次数，上限 settings.max_retry
    grade_action: GradeAction | Literal[""]             # pass / retry，给条件边用

    # ---- 输出与可观测性 ----
    answer: str
    usage: dict                                         # {"token_in": n, "token_out": n}
    timings: dict                                       # 各节点累计耗时（ms），重试时按节点累加
    trace: Annotated[list[str], _append_or_reset_trace] # 节点执行轨迹，Reducer 自动追加
    error: str | None
