"""问答接口：SSE 流式输出 + 会话持久化。"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app.config import settings
from app.db import pool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])

# D19：触发 LangGraph recursion_limit 安全熔断时的兜底回复（避免裸抛 500 或泄露内部堆栈）
RECURSION_FALLBACK_ANSWER = (
    "本次检索与推理步骤已达安全上限，暂未能定位足够依据。"
    "请尝试换一种更具体的问法，或补充业务关键词后重试。"
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str | None = None


class SessionCreate(BaseModel):
    title: str | None = None


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def initial_state(question: str, history: str = "", *, reset_turns: bool = False) -> dict:
    """构造单轮图入口状态：显式重置临时中间态，同时保留 Checkpointer 跨轮记忆。

    设计说明（三种状态更新语义）：
    1. 临时中间态（citations / sql_result / retrieved / retry 等）：每轮显式清零，防“新问题带着旧答案”；
    2. 单轮累加态（trace）：传入 `[]` 触发 `_append_or_reset_trace` 的显式清零分支；
    3. 跨轮记忆态（turns）：默认**不传该键**（利用 `AgentState(total=False)`），让 LangGraph 自动从
       `AsyncPostgresSaver` 继承同一 `thread_id` 上一轮持久化的滑动窗口记忆；仅在 `reset_turns=True` 时显式清空。
    """
    state: dict = {
        "query": question,
        "history": history,
        "rewritten": "",
        "retrieval_query": "",
        "route": "kb",
        "route_source": "",
        "clarify_question": "",
        "retrieved": [],
        "sql_result": None,
        "citations": [],
        "answer": "",
        "retry": 0,
        "grade_action": "",
        "grade_result": "",
        "grade_history": [],
        "kb_degraded": False,
        "error": None,
        "usage": {"token_in": 0, "token_out": 0},
        "timings": {},
        "trace": [],
    }
    if reset_turns:
        state["turns"] = []
    return state


def _parse_session_uuid(session_id: str) -> uuid.UUID:
    """校验 session_id 为合法 UUID，避免非法参数直接穿透到数据库抛 500。"""
    try:
        return uuid.UUID(session_id)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="无效的 session_id，需要标准 UUID 格式") from exc


async def _ensure_session(session_id: str | None, default_title: str) -> str:
    """确保会话记录存在于 `sessions` 表（幂等建会话，供流式与非流式接口共用）。"""
    title = (default_title or "新会话")[:20]
    if not session_id:
        async with pool().acquire() as conn:
            sid = await conn.fetchval(
                "INSERT INTO sessions (title) VALUES ($1) RETURNING id",
                title,
            )
        return str(sid)

    uid = _parse_session_uuid(session_id)
    async with pool().acquire() as conn:
        await conn.execute(
            "INSERT INTO sessions (id, title) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING",
            uid,
            title,
        )
    return str(uid)


async def _load_history(session_id: str, limit: int | None = None) -> str:
    """从业务 `messages` 表加载最近 N 轮对话文本（作为 Checkpointer 无快照时的兜底恢复源）。

    默认拉取 `settings.history_max_turns * 2` 条消息（6 轮 = 12 条），并按 `(created_at DESC, id DESC)` 稳定排序。
    """
    effective_limit = limit if limit is not None else max(int(settings.history_max_turns), 1) * 2
    max_chars = max(int(settings.history_turn_max_chars), 50)
    uid = _parse_session_uuid(session_id)

    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """SELECT role, content FROM messages
               WHERE session_id = $1
               ORDER BY created_at DESC, id DESC
               LIMIT $2""",
            uid,
            effective_limit,
        )
    rows = list(reversed(rows))
    if not rows:
        return ""
    name = {"user": "用户", "assistant": "助手"}
    lines: list[str] = []
    for r in rows:
        text = (r["content"] or "").strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        lines.append(f"{name.get(r['role'], r['role'])}：{text}")
    return "\n".join(lines)


async def _load_fallback_history(graph, session_id: str) -> str:
    """优先信赖 Checkpointer 持久化的 `turns`；仅当该 thread 尚无 checkpoint 记忆时，才回源查 `messages` 表。

    这样正常走 PostgreSQL Checkpointer 时无需重复查库，而在本地降级 MemorySaver 重启或访问旧会话时仍能无缝衔接。
    """
    try:
        snapshot = await graph.aget_state({"configurable": {"thread_id": session_id}})
        if snapshot and (snapshot.values or {}).get("turns"):
            return ""
    except Exception:
        pass
    return await _load_history(session_id)


async def _save(session_id: str, role: str, content: str, **extra) -> None:
    uid = _parse_session_uuid(session_id)
    async with pool().acquire() as conn:
        await conn.execute(
            """INSERT INTO messages (session_id, role, content, citations, route,
                                     token_in, token_out, latency_ms, trace_id)
               VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9)""",
            uid,
            role,
            content,
            json.dumps(extra.get("citations")) if extra.get("citations") else None,
            extra.get("route"),
            extra.get("token_in"),
            extra.get("token_out"),
            extra.get("latency_ms"),
            extra.get("trace_id"),
        )


@router.post("/sessions")
async def create_session(payload: SessionCreate | None = None):
    title = (payload.title if payload else None) or "新会话"
    async with pool().acquire() as conn:
        sid = await conn.fetchval(
            "INSERT INTO sessions (title) VALUES ($1) RETURNING id", title
        )
    return {"session_id": str(sid), "title": title}


@router.get("/sessions/{session_id}/messages")
async def list_messages(session_id: str):
    uid = _parse_session_uuid(session_id)
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """SELECT role, content, citations, route, created_at
               FROM messages WHERE session_id = $1 ORDER BY created_at, id""",
            uid,
        )
    return {
        "items": [
            {
                "role": r["role"],
                "content": r["content"],
                "citations": r["citations"],
                "route": r["route"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
    }


@router.get("/sessions/{session_id}/memory")
async def get_session_memory(session_id: str, request: Request):
    """查看 LangGraph Checkpointer 中该会话当前持久化的滑动窗口记忆（便于调试与答辩演示）。"""
    uid = str(_parse_session_uuid(session_id))
    graph = request.app.state.graph
    ck = getattr(request.app.state, "checkpointer", None)
    snapshot = await graph.aget_state({"configurable": {"thread_id": uid}})
    values = (snapshot.values or {}) if snapshot else {}
    turns = values.get("turns") or []
    ck_id = ((snapshot.config or {}).get("configurable") or {}).get("checkpoint_id") if snapshot else None
    return {
        "session_id": uid,
        "checkpointer": type(ck).__name__ if ck is not None else "none",
        "checkpoint_id": ck_id,
        "max_turns": settings.history_max_turns,
        "turn_count": len(turns),
        "turns": turns,
    }


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request):
    """SSE 接口。事件类型：session / step / route / sources / sql / data / clarify / token / citations / error / done。"""
    graph = request.app.state.graph
    t0 = time.perf_counter()

    session_id = await _ensure_session(payload.session_id, payload.question[:20])
    fallback_history = await _load_fallback_history(graph, session_id)
    await _save(session_id, "user", payload.question)

    queue: asyncio.Queue[dict] = asyncio.Queue()

    def emit(event: dict) -> None:
        queue.put_nowait(event)

    async def run() -> dict:
        return await graph.ainvoke(
            initial_state(payload.question, fallback_history),
            config={
                "configurable": {"thread_id": session_id, "emit": emit},
                # D19：统一读取配置的 recursion_limit（默认 20，覆盖 both 8 步 + 2 轮重试 8 步 = 16 步）
                "recursion_limit": settings.graph_recursion_limit,
            },
        )

    task = asyncio.create_task(run())

    async def event_gen():
        yield _sse({"type": "session", "session_id": session_id})
        streamed_parts: list[str] = []
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.3)
                except asyncio.TimeoutError:
                    if task.done():
                        while not queue.empty():
                            queued = queue.get_nowait()
                            if queued.get("type") == "token":
                                streamed_parts.append(queued.get("text") or "")
                            yield _sse(queued)
                        break
                    if await request.is_disconnected():
                        task.cancel()
                        return
                    continue
                if event.get("type") == "token":
                    streamed_parts.append(event.get("text") or "")
                yield _sse(event)

            result = task.result()
            latency = int((time.perf_counter() - t0) * 1000)
            usage = result.get("usage") or {}

            final_answer = result.get("answer") or ""
            if final_answer != "".join(streamed_parts):
                # verify 节点剔除了越界引用或规范了全角括号时，同步修正前端已渲染的流式正文
                yield _sse({"type": "answer_final", "text": final_answer})

            citations = result.get("citations") or []
            if citations:
                yield _sse({"type": "citations", "items": citations})

            await _save(
                session_id,
                "assistant",
                final_answer,
                citations=citations,
                route=result.get("route"),
                token_in=usage.get("token_in"),
                token_out=usage.get("token_out"),
                latency_ms=latency,
            )
            yield _sse(
                {
                    "type": "done",
                    "session_id": session_id,
                    "rewritten": result.get("rewritten") or "",
                    "route": result.get("route"),
                    "route_source": result.get("route_source") or "",
                    "retry": result.get("retry", 0),
                    "grade_result": result.get("grade_result") or "",
                    "grade_history": result.get("grade_history") or [],
                    "kb_degraded": bool(result.get("kb_degraded", False)),
                    "usage": usage,
                    "timings": result.get("timings"),
                    "trace": result.get("trace") or [],
                    "latency_ms": latency,
                }
            )
        except asyncio.CancelledError:
            raise
        except GraphRecursionError:
            # D19：图执行触发 recursion_limit 安全熔断时优雅降级，不向前端暴露内部异常堆栈
            latency = int((time.perf_counter() - t0) * 1000)
            logger.warning(
                "SSE 问答触发 recursion_limit=%d 熔断（session_id=%s, question=%r）",
                settings.graph_recursion_limit,
                session_id,
                payload.question,
            )
            yield _sse(
                {
                    "type": "step",
                    "name": "recursion_limit",
                    "limit": settings.graph_recursion_limit,
                }
            )
            yield _sse({"type": "token", "text": RECURSION_FALLBACK_ANSWER})
            yield _sse(
                {
                    "type": "done",
                    "session_id": session_id,
                    "degraded": True,
                    "error": "recursion_limit_exceeded",
                    "retry": settings.max_retry,
                    "latency_ms": latency,
                }
            )
        except Exception as exc:
            yield _sse({"type": "error", "message": f"处理失败：{exc}"})
            yield _sse({"type": "done", "error": True})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",   # 没有这行，Nginx 会把流攒成一次性吐出
        },
    )


@router.post("/chat")
async def chat_once(payload: ChatRequest, request: Request):
    """非流式版本：同样持久化会话与多轮记忆，便于评测脚本与多轮 API 联调。"""
    graph = request.app.state.graph
    t0 = time.perf_counter()

    session_id = await _ensure_session(payload.session_id, payload.question[:20])
    fallback_history = await _load_fallback_history(graph, session_id)
    await _save(session_id, "user", payload.question)

    try:
        result = await graph.ainvoke(
            initial_state(payload.question, fallback_history),
            config={
                "configurable": {"thread_id": session_id},
                # D19：统一读取配置的 recursion_limit，与流式接口保持一致
                "recursion_limit": settings.graph_recursion_limit,
            },
        )
    except GraphRecursionError:
        # D19：触发安全步数熔断时优雅降级返回兜底回答，不抛 HTTP 500，也不污染会话记忆
        latency = int((time.perf_counter() - t0) * 1000)
        logger.warning(
            "非流式问答触发 recursion_limit=%d 熔断（session_id=%s, question=%r）",
            settings.graph_recursion_limit,
            session_id,
            payload.question,
        )
        return {
            "session_id": session_id,
            "rewritten": payload.question,
            "answer": RECURSION_FALLBACK_ANSWER,
            "route": "",
            "route_source": "",
            "retry": settings.max_retry,
            "grade_result": "exhausted",
            "grade_history": [],
            "kb_degraded": True,
            "degraded": True,
            "error": "recursion_limit_exceeded",
            "citations": [],
            "sql_result": None,
            "usage": {"token_in": 0, "token_out": 0},
            "timings": {},
            "trace": [],
            "latency_ms": latency,
        }

    latency = int((time.perf_counter() - t0) * 1000)
    usage = result.get("usage") or {}
    final_answer = result.get("answer") or ""
    citations = result.get("citations") or []

    await _save(
        session_id,
        "assistant",
        final_answer,
        citations=citations,
        route=result.get("route"),
        token_in=usage.get("token_in"),
        token_out=usage.get("token_out"),
        latency_ms=latency,
    )

    return {
        "session_id": session_id,
        "rewritten": result.get("rewritten") or "",
        "answer": final_answer,
        "route": result.get("route"),
        "route_source": result.get("route_source") or "",
        "retry": result.get("retry", 0),
        "grade_result": result.get("grade_result") or "",
        "grade_history": result.get("grade_history") or [],
        "kb_degraded": bool(result.get("kb_degraded", False)),
        "degraded": bool(result.get("kb_degraded", False)),
        "citations": citations,
        "sql_result": result.get("sql_result"),
        "usage": usage,
        "timings": result.get("timings"),
        "trace": result.get("trace") or [],
        "latency_ms": latency,
    }
