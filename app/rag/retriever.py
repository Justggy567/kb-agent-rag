"""混合检索：向量 + 关键词（OR + 条号双向扩展） -> RRF 融合 -> Rerank。

为什么不是单路向量：
    用户问"第25条怎么规定的"或"UnitPrice 口径"这类带精确编号/字段名的问题，
    向量检索容易语义漂移，关键词二元组路能精准定位。两路互补，用 RRF 融合免调权重。
"""
from __future__ import annotations

import asyncio
import re

from app.config import settings
from app.db import pool
from app.llm import chat_json, embed_with_ollama
from app.rag.ingest import build_tsquery, expand_article_refs


async def _vector_search(query: str, top_k: int) -> list[dict]:
    vectors = await embed_with_ollama([query])
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id, c.doc_id, c.content, c.page_no, c.section_path,
                   1 - (c.embedding <=> $1::vector) AS vec_score
            FROM chunks c
            WHERE c.embedding IS NOT NULL
            ORDER BY c.embedding <=> $1::vector
            LIMIT $2
            """,
            str(vectors[0]),
            top_k,
        )
    return [dict(r) for r in rows]


async def _keyword_search(query: str, top_k: int) -> list[dict]:
    """使用 OR 逻辑构造 tsquery，并靠 ts_rank 按命中二元组密度排序。

    相比 plainto_tsquery（所有词元强 AND），自然语言提问不再因为多了
    "怎么/规定的"等口语词而导致关键词路召回 0 条。
    """
    tsq = build_tsquery(query)
    if not tsq:
        return []
    async with pool().acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id, c.doc_id, c.content, c.page_no, c.section_path,
                   ts_rank(c.content_tsv, to_tsquery('simple', $1)) AS kw_score
            FROM chunks c
            WHERE c.content_tsv @@ to_tsquery('simple', $1)
            ORDER BY kw_score DESC
            LIMIT $2
            """,
            tsq,
            top_k,
        )
    return [dict(r) for r in rows]


def rrf_fuse(*ranked_lists: list[dict], k: int | None = None) -> list[dict]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    两路分数量纲完全不同（余弦相似度 0~1，ts_rank 无上界），
    RRF 只看排名不看分数，天然免疫量纲问题，也不需要权重调参。
    """
    k = k or settings.rrf_k
    fused: dict[int, dict] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            cid = item["id"]
            if cid not in fused:
                fused[cid] = {**item, "rrf": 0.0, "from": []}
            fused[cid]["rrf"] += 1.0 / (k + rank)
            fused[cid]["from"].append(rank)

    return sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)


RERANK_PROMPT = """给下面每个候选片段与问题的相关度打分（0-10 的整数）。

10 = 直接回答了问题
5  = 部分相关，提供了背景
0  = 完全不相关

【问题】{question}

{candidates}

只输出 JSON：{{"scores": [{{"id": 片段编号, "score": 分数}}]}}"""


async def _llm_rerank(question: str, candidates: list[dict]) -> list[dict]:
    """用大模型当 cross-encoder 打分。放宽单块送审长度至 1000 字，覆盖完整法条/表格。"""
    if not candidates:
        return []
    max_to_score = max(settings.rerank_top_n * 4, len(candidates))
    listing = "\n\n".join(
        f"[{c['id']}] {c['content'][:1000]}" for c in candidates[:max_to_score]
    )
    data, _ = await chat_json(
        RERANK_PROMPT.format(question=question, candidates=listing)
    )
    score_map = {
        int(item["id"]): float(item["score"])
        for item in data.get("scores", [])
        if str(item.get("id", "")).lstrip("-").isdigit()
    }
    for c in candidates:
        raw = score_map.get(c["id"], 0.0)
        c["rerank_score"] = max(0.0, min(1.0, raw / 10.0))
    return sorted(candidates, key=lambda x: x.get("rerank_score", 0.0), reverse=True)


_BGE = None


async def _bge_rerank(question: str, candidates: list[dict]) -> list[dict]:
    """本地 cross-encoder（可选）。pip install FlagEmbedding 后自动生效。"""
    global _BGE
    if not candidates:
        return []
    if _BGE is None:
        from FlagEmbedding import FlagReranker  # noqa: PLC0415

        _BGE = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    pairs = [[question, c["content"][:1000]] for c in candidates]
    scores = _BGE.compute_score(pairs, normalize=True)
    # 兼容 FlagReranker 仅 1 条输入时直接返回 float 标量的情况
    if isinstance(scores, (int, float)):
        scores = [float(scores)]
    for c, s in zip(candidates, scores, strict=False):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


async def retrieve(
    question: str,
    top_k: int | None = None,
    use_rerank: bool = True,
    vector_only: bool = False,
) -> list[dict]:
    """评测时用 vector_only / use_rerank 两个开关做三组对照。"""
    top_k = top_k or settings.retrieve_top_k

    if vector_only:
        fused = await _vector_search(question, max(top_k * 3, 12) if use_rerank else top_k)
    else:
        vec, kw = await _gather(question)
        fused = rrf_fuse(vec, kw)

    candidates = fused[: max(top_k * 3, 12)]
    if use_rerank and settings.rerank_backend != "none":
        try:
            if settings.rerank_backend == "bge":
                candidates = await _bge_rerank(question, candidates)
            else:
                candidates = await _llm_rerank(question, candidates)
        except Exception:
            # Rerank 异常时自动降级为 RRF / 向量排序，不阻断主链路
            pass

    top = candidates[:top_k]

    # 补文档标题（引用卡片显示"出自哪份文件"）
    if top:
        ids = [c["doc_id"] for c in top]
        async with pool().acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, title FROM documents WHERE id = ANY($1::bigint[])", ids
            )
        titles = {r["id"]: r["title"] for r in rows}
        for c in top:
            c["doc_name"] = titles.get(c["doc_id"], f"文档{c['doc_id']}")
            c.setdefault("score", c.get("rerank_score", c.get("rrf", c.get("vec_score", 0.0))))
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
    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_.]{2,}", expanded_q)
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