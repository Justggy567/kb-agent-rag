"""本地开发启动脚本（解决 Windows 下 psycopg 3 异步驱动与 ProactorEventLoop 冲突）。

用法：
    python -m scripts.dev_server
    python -m scripts.dev_server --host 127.0.0.1 --port 8000

说明：
    在 Linux / Docker 容器内可以直接 `uvicorn app.main:app`；
    在 Windows 本地开发时，psycopg 3 的 AsyncConnectionPool 要求 SelectorEventLoop，
    本脚本在启动 Uvicorn 前将事件循环策略切换为 WindowsSelectorEventLoopPolicy，
    保证 `AsyncPostgresSaver` 正常连接 PostgreSQL 而不降级为内存版。
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import ensure_windows_selector_event_loop  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="本地开发启动脚本（兼容 Windows AsyncPostgresSaver）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    args = parser.parse_args()

    # 必须在创建事件循环前切换策略，让 Uvicorn 使用 SelectorEventLoop
    ensure_windows_selector_event_loop()
    config = uvicorn.Config("app.main:app", host=args.host, port=args.port, loop="asyncio")
    server = uvicorn.Server(config)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
