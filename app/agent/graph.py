"""图的组装。只有这一张图，读懂了整个 Agent 就读懂了。

    START → rewrite → route_node ─┬─ kb ────→ retrieve ─┬─→ merge → grade ─┬─ retry → expand_query → retrieve
                                  │                     │                  └─ pass  → generate → verify → END
                                  ├─ both ──→ retrieve ─┘ (首轮再转 text2sql；重试直接复用 sql_result 进 merge)
                                  ├─ sql ───→ text2sql ──→ merge
                                  └─ direct ─────────────────────────────────→ generate → verify → END

四个值得讲的架构设计：
1. **节点名避开 State 键名**：`AgentState` 已有 `route` 字段，所以路由节点命名为 `route_node`
2. **rewrite / route / expand_query 职责解耦**：首轮指代消解与四分类路由只跑一次；重试只走 `expand_query → retrieve`，
   既不重复烧 LLM Token，也防止 `both` 路线在重试时被路由漂移成 `kb` 而丢弃已查好的 `sql_result`
3. **grade 有环自反思**：检索质量不达标能经 `expand_query` 换说法再查 —— 这是普通 Chain 做不到的
4. **verify 兜底**：模型可能引用不存在的编号，生成后统一校验，越界直接剔除
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AgentState


def build_graph(checkpointer=None):
    """构建并编译 Agent 状态图。测试拓扑时可传 `checkpointer=None` 零依赖运行。"""
    g = StateGraph(AgentState)

    # 注册节点：注意 `route_node` 不能命名为 `route`，否则与 AgentState['route'] 重名报错
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("route_node", nodes.route)
    g.add_node("expand_query", nodes.expand_query)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("text2sql", nodes.text2sql)
    g.add_node("merge", nodes.merge)
    g.add_node("grade", nodes.grade)
    g.add_node("generate", nodes.generate)
    g.add_node("verify", nodes.verify)

    # 主干入口边
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "route_node")

    # 四分类条件边：路由函数返回 Route（Literal["kb", "sql", "both", "direct"]）
    g.add_conditional_edges(
        "route_node",
        nodes.route_selector,
        {"kb": "retrieve", "sql": "text2sql", "both": "retrieve", "direct": "generate"},
    )

    # both 路线：首轮检索完制度，再转去 text2sql 查业务数据；kb 路线或重试阶段直接进 merge
    g.add_conditional_edges(
        "retrieve",
        nodes.after_retrieve,
        {"text2sql": "text2sql", "merge": "merge"},
    )
    g.add_edge("text2sql", "merge")
    g.add_edge("merge", "grade")

    # 自反思重试环：不达标走 expand_query → retrieve，不回流到 rewrite/route_node
    g.add_conditional_edges(
        "grade",
        nodes.grade_selector,
        {"retry": "expand_query", "pass": "generate"},
    )
    g.add_edge("expand_query", "retrieve")

    # 生成与校验出口边（全图唯一通向 END 的真实出口）
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)

    return g.compile(checkpointer=checkpointer)


def build_mermaid() -> str:
    """调 /api/graph 时返回，前端可以直接渲染，答辩时很好用。

    修正 LangGraph 0.3.x `pregel.draw.draw_graph()` 静态遍历的两处展示瑕疵：
    1. 含条件边的节点落在环内时，静态遍历在二次访问跳过该节点，会误补一条 `conditional=True` 指向 `__end__` 的幽灵边；
       本图唯一真实出口是无条件边 `verify --> __end__`，因此滤掉误生成的条件 `__end__` 边。
    2. `route_node` 的 `kb` 与 `both` 共用目标节点 `retrieve`，底层 dict 去重会覆盖掉 `kb` 标签；
       这里显式规整为 `kb / both`，并为 `retrieve` 的两条条件边补全可读标签。
    """
    drawable = build_graph().get_graph()

    cleaned_edges = []
    for edge in drawable.edges:
        edge_cls = type(edge)
        # 1. 过滤环内条件节点被静态遍历误加的幽灵 `__end__` 边
        if edge.target == END and edge.conditional:
            continue
        # 2. 合并被覆盖的 kb / both 分支标签
        if edge.source == "route_node" and edge.target == "retrieve":
            cleaned_edges.append(
                edge_cls(source=edge.source, target=edge.target, data="kb / both", conditional=edge.conditional)
            )
            continue
        # 3. 为 retrieve 出边补全清晰语义标签（原 path_map 键名与目标节点同名，默认无标签）
        if edge.source == "retrieve" and edge.target == "text2sql":
            cleaned_edges.append(
                edge_cls(source=edge.source, target=edge.target, data="both", conditional=edge.conditional)
            )
            continue
        if edge.source == "retrieve" and edge.target == "merge":
            cleaned_edges.append(
                edge_cls(source=edge.source, target=edge.target, data="kb / retry", conditional=edge.conditional)
            )
            continue
        cleaned_edges.append(edge)

    drawable.edges = cleaned_edges
    return drawable.draw_mermaid()
