"""混合检索：向量 + 关键词（OR + 条号双向扩展） -> RRF 融合 -> Rerank。

为什么不是单路向量：
    用户问"第25条怎么规定的"或"UnitPrice 口径"这类带精确编号/字段名的问题，
    向量检索容易语义漂移，关键词二元组路能精准定位。两路互补，用 RRF 融合免调权重。
"""
from __future__ import annotations

import asyncio
import re
import time

from app.config import settings
from app.db import close_pool, init_pool, pool
from app.llm import embed_with_ollama
from app.rag.ingest import build_tsquery, expand_article_refs
from app.rag.rerank import rerank


def _to_pgvector(vec: list[float]) -> str:
    """将浮点列表编码为紧凑的 pgvector 字面量 '[x1,x2,...]'。"""
    return "[" + ",".join(str(x) for x in vec) + "]"


async def _vector_search(query: str, top_k: int) -> list[dict]:
    vectors = await embed_with_ollama([query])
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id, c.doc_id, d.title AS doc_name,
                   c.content, c.page_no, c.section_path,
                   1 - (c.embedding <=> $1::vector) AS vec_score
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE d.status = 'ready' AND c.embedding IS NOT NULL
            ORDER BY c.embedding <=> $1::vector
            LIMIT $2
            """,
            _to_pgvector(vectors[0]),
            top_k,
        )
    return [dict(r) for r in rows]


async def _keyword_search(query: str, top_k: int) -> list[dict]:
    """使用 OR 逻辑构造 tsquery，并靠长度归一化 ts_rank(..., 1) 按命中密度排序。

    相比 plainto_tsquery（所有词元强 AND），自然语言提问不再因为多了
    "怎么/规定的"等口语词而导致关键词路召回 0 条。
    """
    tsq = build_tsquery(query)
    if not tsq:
        return []
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id, c.doc_id, d.title AS doc_name,
                   c.content, c.page_no, c.section_path,
                   ts_rank(c.content_tsv, q, 1) AS kw_score
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id,
                 to_tsquery('simple', $1) AS q
            WHERE d.status = 'ready' AND c.content_tsv @@ q
            ORDER BY kw_score DESC
            LIMIT $2
            """,
            tsq,
            top_k,
        )
    return [dict(r) for r in rows]


def rrf_fuse(
    *ranked_lists: list[dict],
    named_lists: dict[str, list[dict]] | None = None,
    k: int | None = None,
) -> list[dict]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    两路分数量纲完全不同（余弦相似度 0~1，ts_rank 无上界），
    RRF 只看排名不看分数，天然免疫量纲问题，也不需要权重调参。
    同时保留每路原始得分（vec_score / kw_score）与来源排名（ranks），方便调试与降级评分。
    """
    rrf_k = settings.rrf_k if k is None else k
    if named_lists is not None:
        sources: list[tuple[str, list[dict]]] = list(named_lists.items())
    else:
        sources = [(f"list_{idx}", lst) for idx, lst in enumerate(ranked_lists)]

    fused: dict[int, dict] = {}
    for source_name, ranked in sources:
        for rank, item in enumerate(ranked, start=1):
            cid = item["id"]
            if cid not in fused:
                fused[cid] = {**item, "rrf": 0.0, "ranks": {}, "from": []}
            else:
                # 合并来自另一路的诊断分数与元数据（避免双路命中时丢失 kw_score / vec_score）
                for key in ("vec_score", "kw_score", "doc_name"):
                    if key in item and item[key] is not None and fused[cid].get(key) is None:
                        fused[cid][key] = item[key]
            fused[cid]["rrf"] += 1.0 / (rrf_k + rank)
            fused[cid]["ranks"][source_name] = rank
            fused[cid]["from"].append(f"{source_name}:{rank}")

    max_rrf = len(sources) / (rrf_k + 1) if sources else 1.0
    for entry in fused.values():
        entry["rrf_norm"] = entry["rrf"] / max_rrf if max_rrf > 0 else 0.0

    return sorted(
        fused.values(),
        key=lambda x: (-x["rrf"], -(float(x.get("vec_score") or 0.0)), x["id"]),
    )


def _assign_score(item: dict) -> None:
    """为下游 grade 阈值与引用展示生成量纲一致的置信度（0~1），不改变当前排序顺序。

    为什么不能直接把原始 rrf 塞给 score：
      k=60 时两路 RRF 理论满分仅 2/61 ≈ 0.0328，若直接与 grade_threshold=0.35 比较，
      关闭/降级 Rerank 时会 100% 误判为低分并触发无效重试。
      同时 RRF 仅反映相对名次、无法识别“全库都不相关”的拒答题，因此无 Rerank 时：
      - 有 vec_score 优先用余弦相似度（绝对相关度，可区分拒答题）
      - 仅关键词路命中时退回到归一化 rrf_norm
    """
    if "rerank_score" in item and item["rerank_score"] is not None:
        item["score"] = float(item["rerank_score"])
        item["score_source"] = "rerank"
    elif "vec_score" in item and item["vec_score"] is not None:
        item["score"] = max(0.0, float(item["vec_score"]))
        item["score_source"] = "vec"
    elif "rrf_norm" in item and item["rrf_norm"] is not None:
        item["score"] = float(item["rrf_norm"])
        item["score_source"] = "rrf_norm"
    else:
        item["score"] = 0.0
        item["score_source"] = "none"


async def retrieve(
    question: str,
    top_k: int | None = None,
    use_rerank: bool = True,
    vector_only: bool = False,
    rerank_backend: str | None = None,
) -> list[dict]:
    """混合检索主入口：支持用 vector_only / use_rerank / rerank_backend 做三组对照评测。"""
    top_k = top_k or settings.retrieve_top_k
    candidate_limit = max(top_k * 3, settings.rerank_max_candidates)

    if vector_only:
        fused = await _vector_search(question, candidate_limit if use_rerank else top_k)
    else:
        vec, kw = await _gather(question)
        fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})

    if use_rerank:
        top = await rerank(
            question,
            fused[:candidate_limit],
            top_n=top_k,
            backend=rerank_backend,
        )
    else:
        top = [{**c} for c in fused[:top_k]]

    # SQL 已通过 JOIN 带回 doc_name；仅在缺失时做一次兜底查询（如单测构造的假数据）
    missing_title_ids = [c["doc_id"] for c in top if not c.get("doc_name")]
    titles: dict[int, str] = {}
    if missing_title_ids:
        async with pool().acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, title FROM documents WHERE id = ANY($1::bigint[])",
                missing_title_ids,
            )
        titles = {r["id"]: r["title"] for r in rows}

    for c in top:
        if not c.get("doc_name"):
            c["doc_name"] = titles.get(c["doc_id"], f"文档{c['doc_id']}")
        _assign_score(c)
        c.setdefault("snippet", _snippet(c["content"], question))
    return top


async def _gather(question: str):
    return await asyncio.gather(
        _vector_search(question, settings.vector_top_k),
        _keyword_search(question, settings.keyword_top_k),
    )


def _snippet(content: str, question: str, width: int = 160) -> str:
    """截一段最相关的原文做引用卡片正文（自动跳过块首章节注入标签并兼容条号匹配）。"""
    body = re.sub(r"^【[^】]+】\n?", "", content)
    expanded_q = expand_article_refs(question)
    tokens = re.findall(r"第\d{1,4}[编章节条]|[\u4e00-\u9fff]{2,}|[A-Za-z0-9_.]{2,}", expanded_q)
    # 优先匹配更长、更具区分度的词元（如 "第二十五条"、"UnitPrice"）
    tokens.sort(key=len, reverse=True)

    pos = 0
    body_lower = body.lower()
    for t in tokens:
        idx = body_lower.find(t.lower())
        if idx >= 0:
            pos = max(0, idx - width // 3)
            break
    return body[pos : pos + width].replace("\n", " ").strip()


async def _cli_debug(
    question: str,
    top_k: int = 8,
    use_rerank: bool = False,
    backend: str | None = None,
) -> None:
    """D10/D11 命令行调试工具：对比打印 向量路 / 关键词路 / RRF 融合 / Rerank 精排 结果。"""
    await init_pool()
    try:
        print(f"\n问题：{question}")
        print(f"tsquery：{build_tsquery(question)}")
        vec, kw = await _gather(question)
        fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})

        def _fmt(item: dict) -> str:
            sec = item.get("section_path") or "-"
            return f"[{item.get('doc_name', item['doc_id'])} | {sec}]"

        def _print_rows(title: str, items: list[dict], show_delta: bool = False) -> None:
            print(f"\n--- {title} ---")
            for i, item in enumerate(items, 1):
                _assign_score(item)
                v_str = f"{item['vec_score']:.4f}" if item.get("vec_score") is not None else "  -   "
                k_str = f"{item['kw_score']:.4f}" if item.get("kw_score") is not None else "  -   "
                delta_str = ""
                if show_delta and item.get("pre_rerank_rank"):
                    old_rank = item["pre_rerank_rank"]
                    diff = old_rank - i
                    arrow = f"↑{diff}" if diff > 0 else (f"↓{-diff}" if diff < 0 else "=")
                    delta_str = f" (RRF#{old_rank}->{i} {arrow})"
                print(
                    f"  {i}. id={item['id']:<4} rrf={item.get('rrf', 0):.5f} "
                    f"score={item['score']:.4f}({item['score_source']}) "
                    f"vec={v_str} kw={k_str} ranks={item.get('ranks')}{delta_str}  {_fmt(item)}"
                )

        print(f"\n--- 向量路 Top 5 (共召回 {len(vec)}) ---")
        for i, item in enumerate(vec[:5], 1):
            print(f"  {i}. id={item['id']:<4} vec={item['vec_score']:.4f}  {_fmt(item)}")

        print(f"\n--- 关键词路 Top 5 (共召回 {len(kw)}) ---")
        for i, item in enumerate(kw[:5], 1):
            print(f"  {i}. id={item['id']:<4} kw={item['kw_score']:.4f}   {_fmt(item)}")

        rrf_top = [{**c} for c in fused[:top_k]]
        _print_rows(f"RRF Top {top_k} (融合池 {len(fused)} 条)", rrf_top)

        if use_rerank:
            active_backend = backend or settings.rerank_backend
            pool_limit = max(top_k * 3, settings.rerank_max_candidates)
            t0 = time.perf_counter()
            reranked = await rerank(
                question,
                fused[:pool_limit],
                top_n=top_k,
                backend=active_backend,
            )
            ms = (time.perf_counter() - t0) * 1000
            _print_rows(
                f"Rerank({active_backend}) Top {top_k} (候选池 {min(len(fused), pool_limit)} 条, {ms:.1f}ms)",
                reranked,
                show_delta=True,
            )
    finally:
        await close_pool()


if __name__ == "__main__":
    import argparse

    logging_format = "%(levelname)s %(name)s: %(message)s"
    import logging

    logging.basicConfig(level=logging.INFO, format=logging_format)

    parser = argparse.ArgumentParser(description="D10/D11 混合检索与精排对比调试")
    parser.add_argument("question", help="要检索的问题")
    parser.add_argument("-k", "--top-k", type=int, default=8)
    parser.add_argument("--rerank", action="store_true", help="同时启用 Rerank 精排")
    parser.add_argument(
        "--backend",
        choices=["bge", "llm", "none"],
        default=None,
        help="覆盖 RERANK_BACKEND（指定 bge/llm 时自动启用精排）",
    )
    args = parser.parse_args()
    enable_rerank = args.rerank or (args.backend is not None and args.backend != "none")
    asyncio.run(
        _cli_debug(
            args.question,
            top_k=args.top_k,
            use_rerank=enable_rerank,
            backend=args.backend,
        )
    )