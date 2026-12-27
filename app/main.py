"""应用入口。

启动顺序很重要：
    DB 连接池 -> LangGraph checkpointer -> 编译图 -> 挂静态资源
checkpointer 建表失败时自动降级到内存版，保证本地能起来（重启会丢会话）。
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


from app.agent.graph import build_graph
from app.api import chat as chat_api
from app.api import documents as doc_api
from app.config import settings
from app.db import close_pool, init_pool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def ensure_windows_selector_event_loop() -> None:
    """Windows 兼容补丁：psycopg 3 异步驱动不支持 Windows 默认的 ProactorEventLoop。

    必须在创建事件循环（如 `asyncio.run()` 或 `uvicorn` 启动）之前调用；
    在 Linux / macOS（包括 Docker 容器内）为空操作。
    """
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        if not isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def create_checkpointer():
    """初始化 LangGraph Checkpointer（优先 PostgreSQL 持久化，不可用时安全降级 MemorySaver）。

    工程细节：
    1. 复用现有 PostgreSQL（不额外引入 Redis），多 worker 与进程重启后均可按 thread_id 恢复会话；
    2. Windows 下提前检测 ProactorEventLoop，立即提示并降级，避免后台连接池卡死 30 秒；
    3. `pool.open(wait=True, timeout=...)` 限时建连，任意异常均释放连接池防止资源泄漏。
    """
    from langgraph.checkpoint.memory import MemorySaver

    if sys.platform == "win32":
        loop = asyncio.get_running_loop()
        if type(loop).__name__ == "ProactorEventLoop":
            log.warning(
                "当前运行在 Windows ProactorEventLoop，psycopg 3 异步连接池不兼容，已自动降级为 MemorySaver。"
                "本地开发请使用 `python -m scripts.dev_server` 或先调用 ensure_windows_selector_event_loop()。"
            )
            return MemorySaver(), None

    ck_pool = None
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        ck_pool = AsyncConnectionPool(
            conninfo=settings.dsn,
            max_size=6,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        await ck_pool.open(wait=True, timeout=settings.checkpointer_connect_timeout)
        saver = AsyncPostgresSaver(ck_pool)
        await saver.setup()
        log.info("checkpointer: PostgreSQL（AsyncPostgresSaver，会话可跨重启恢复）")
        return saver, ck_pool
    except Exception as exc:  # noqa: BLE001
        if ck_pool is not None:
            with contextlib.suppress(Exception):
                await ck_pool.close()
        log.warning("checkpointer 初始化失败，降级为内存版 MemorySaver：%s", exc)
        return MemorySaver(), None


# 兼容旧名称引用
_make_checkpointer = create_checkpointer


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     await init_pool()
#     saver, ck_pool = await _make_checkpointer()
#     app.state.graph = build_graph(checkpointer=saver)
#     app.state.ck_pool = ck_pool
#     log.info("图已编译，服务就绪")
#     try:
#         yield
#     finally:
#         await close_pool()
#         if ck_pool is not None:
#             with contextlib.suppress(Exception):
#                 await ck_pool.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ck_pool = None

    try:
        await init_pool()

        saver, ck_pool = await create_checkpointer()

        app.state.checkpointer = saver
        app.state.graph = build_graph(
            checkpointer=saver
        )
        app.state.ck_pool = ck_pool

        # D19：启动自检，防止调大 MAX_RETRY 但忘了同步放大 GRAPH_RECURSION_LIMIT 导致合法重试被误熔断
        if settings.graph_recursion_limit < settings.min_safe_recursion_limit:
            log.warning(
                "当前 graph_recursion_limit=%d 小于 max_retry=%d 所需的安全步数（%d），"
                "满额重试可能触发 GraphRecursionError 熔断",
                settings.graph_recursion_limit,
                settings.max_retry,
                settings.min_safe_recursion_limit,
            )

        log.info("图已编译，服务就绪")

        yield

    finally:
        try:
            if ck_pool is not None:
                await ck_pool.close()
        finally:
            await close_pool()





app = FastAPI(title="企业知识库与 Agent 智能问答平台", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_api.router)
app.include_router(doc_api.router)


@app.get("/api/health")
async def health(request: Request):
    ck = getattr(request.app.state, "checkpointer", None)
    return {
        "status": "ok",
        "model": settings.deepseek_model,
        "embed": settings.embed_model,
        "checkpointer": type(ck).__name__ if ck is not None else "none",
    }


@app.get("/api/graph")
async def graph_mermaid():
    from app.agent.graph import build_mermaid

    return {"mermaid": build_mermaid()}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")
