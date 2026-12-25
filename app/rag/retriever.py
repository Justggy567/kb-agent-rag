"""混合检索：向量 + 关键词（OR + 条号双向扩展） -> RRF 融合 -> Rerank。

为什么不是单路向量：
    用户问"第25条怎么规定的"或"UnitPrice 口径"这类带精确编号/字段名的问题，
    向量检索容易语义漂移，关键词二元组路能精准定位。两路互补，用 RRF 融合免调权重。
"""
from __future__ import annotations

import asyncio
import re

from app.config import settings
from app.db import close_pool, init_pool, pool
from app.llm import chat_json, embed_with_ollama
from app.rag.ingest import build_tsquery, expand_article_refs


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
) -> list[dict]:
    """评测时用 vector_only / use_rerank 两个开关做三组对照。"""
    top_k = top_k or settings.retrieve_top_k

    if vector_only:
        fused = await _vector_search(question, max(top_k * 3, 12) if use_rerank else top_k)
    else:
        vec, kw = await _gather(question)
        fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})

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


async def _cli_debug(question: str, top_k: int = 8, use_rerank: bool = False) -> None:
    """D10 命令行调试工具：对比打印 向量路 / 关键词路 / RRF 融合 结果。"""
    await init_pool()
    try:
        print(f"\n问题：{question}")
        print(f"tsquery：{build_tsquery(question)}")
        vec, kw = await _gather(question)
        fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})

        def _fmt(item: dict) -> str:
            sec = item.get("section_path") or "-"
            return f"[{item.get('doc_name', item['doc_id'])} | {sec}]"

        print(f"\n--- 向量路 Top 5 (共召回 {len(vec)}) ---")
        for i, item in enumerate(vec[:5], 1):
            print(f"  {i}. id={item['id']:<4} vec={item['vec_score']:.4f}  {_fmt(item)}")

        print(f"\n--- 关键词路 Top 5 (共召回 {len(kw)}) ---")
        for i, item in enumerate(kw[:5], 1):
            print(f"  {i}. id={item['id']:<4} kw={item['kw_score']:.4f}   {_fmt(item)}")

        if use_rerank and settings.rerank_backend != "none":
            candidates = fused[: max(top_k * 3, 12)]
            if settings.rerank_backend == "bge":
                candidates = await _bge_rerank(question, candidates)
            else:
                candidates = await _llm_rerank(question, candidates)
            results = candidates[:top_k]
        else:
            results = fused[:top_k]

        for c in results:
            _assign_score(c)
            c.setdefault("snippet", _snippet(c["content"], question))

        label = "Rerank" if use_rerank else "RRF"
        print(f"\n--- {label} Top {top_k} (融合池 {len(fused)} 条) ---")
        for i, item in enumerate(results, 1):
            v_str = f"{item['vec_score']:.4f}" if item.get("vec_score") is not None else "  -   "
            k_str = f"{item['kw_score']:.4f}" if item.get("kw_score") is not None else "  -   "
            print(
                f"  {i}. id={item['id']:<4} rrf={item.get('rrf', 0):.5f} "
                f"score={item['score']:.4f}({item['score_source']}) "
                f"vec={v_str} kw={k_str} ranks={item.get('ranks')}  {_fmt(item)}"
            )
    finally:
        await close_pool()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="D10 混合检索对比调试")
    parser.add_argument("question", help="要检索的问题")
    parser.add_argument("-k", "--top-k", type=int, default=8)
    parser.add_argument("--rerank", action="store_true", help="同时启用 Rerank 精排")
    args = parser.parse_args()
    asyncio.run(_cli_debug(args.question, top_k=args.top_k, use_rerank=args.rerank))