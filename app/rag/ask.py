"""D12 带引用的生成 + 引用校验（RAG 闭环 · M1 里程碑）。

三层防幻觉闭环：
    1. 检索层闸门（should_refuse）：召回为空或最高归一化分数低于 grade_threshold 时直接短路拒答，不进 LLM。
    2. 生成层绑定（build_context + ANSWER_SYSTEM）：给每个片段编 1..N 序号，要求结论后严格用 [n] 标注来源。
    3. 校验层收口（verify_citations）：正则识别半角/全角/多编号引用，剔除越界及零来源幻觉编号，
       并同步裁剪 citations（支持 CLI 紧凑重编号与流式保留原 ref 两种模式），彻底杜绝正文编号与卡片错位。

CLI 用法：
    python -m app.rag.ask "A 级客户的无理由退货窗口是多少天？"
    python -m app.rag.ask "公司明年的开店计划是什么？"
    python -m app.rag.ask "折扣审批分几档？" --backend bge --stream
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from typing import Any

from app.agent import prompts
from app.config import settings
from app.db import close_pool, init_pool
from app.llm import chat as llm_chat
from app.llm import stream as llm_stream
from app.rag.retriever import retrieve as rag_retrieve

REFUSAL_ANSWER = "现有资料中未找到相关内容。"

# 兼容半角 [1]、全角 【1】、以及多编号 [1, 2] / 【1、2】 / [1; 2]；
# 负向前瞻 (?!\() 避免误伤 Markdown 链接文本恰好是数字的情况，如 [1](https://...)。
_CITE_TOKEN_RE = re.compile(r"[\[【]\s*(\d+(?:\s*[,，、;；]\s*\d+)*)\s*[\]】](?!\()")
_CITE_NUM_RE = re.compile(r"\d+")
_SPACE_BEFORE_CN_PUNCT_RE = re.compile(r"[ \t]+([，。！？；：、])")


def build_citations(retrieved: list[dict]) -> list[dict]:
    """将检索返回的 chunk 列表转换为标准 citation 结构（带 1-based 原始编号 ref）。"""
    citations: list[dict] = []
    for idx, c in enumerate(retrieved, start=1):
        content = c.get("content") or ""
        citations.append(
            {
                "ref": idx,
                "chunk_id": c.get("id"),
                "doc_id": c.get("doc_id"),
                "doc_name": c.get("doc_name") or f"文档{c.get('doc_id')}",
                "page_no": c.get("page_no"),
                "section_path": c.get("section_path"),
                "snippet": c.get("snippet") or content[:160],
                "score": round(float(c.get("score", 0.0)), 4),
                "score_source": c.get("score_source"),
            }
        )
    return citations


def should_refuse(
    retrieved: list[dict],
    threshold: float | None = None,
) -> tuple[bool, float]:
    """判断当前检索结果是否应触发硬拒答（召回为空或最高分低于阈值）。

    返回 (是否拒答, top_score)。
    """
    active_threshold = settings.grade_threshold if threshold is None else float(threshold)
    if not retrieved:
        return True, 0.0
    top_score = max((float(c.get("score", 0.0)) for c in retrieved), default=0.0)
    return top_score < active_threshold, top_score


def verify_citations(
    answer: str,
    citations: list[dict],
    *,
    renumber: bool = True,
) -> dict[str, Any]:
    """校验回答中的引用编号并同步裁剪 citations。

    参数：
        answer: 模型生成的原始回答文本
        citations: 生成前喂给模型的完整候选引用列表（1..N 对应 [1]..[N]）
        renumber:
            - True（默认，适合非流式 / CLI）：按正文首次出现顺序将有效编号重排为 [1][2]...，
              同步重写正文与裁剪后的 citations，保证 [i] 严格对应 citations[i-1]。
            - False（适合流式 SSE）：正文保留原始有效编号（不跳字），统一规范为半角 [n]；
              裁剪后的 citations 保留每条原始 "ref" 编号，供前端按 c.ref 渲染卡片，避免错位。

    特性：
        - 即使 citations 为空（n == 0），也会清除正文里模型凭空编造的 [1] / 【1】
        - 兼容全角方括号 【1】 与多编号 [1, 2] / 【1、2】
        - 浅拷贝输出 citations，不原地污染调用方数据
    """
    raw = answer or ""
    n = len(citations)
    bad: set[int] = set()
    seen_order: list[int] = []
    old_to_new: dict[int, int] = {}

    def _replace(match: re.Match[str]) -> str:
        nums = [int(x) for x in _CITE_NUM_RE.findall(match.group(1))]
        valid_in_token: list[int] = []
        for idx in nums:
            if 1 <= idx <= n:
                if idx not in valid_in_token:
                    valid_in_token.append(idx)
            else:
                bad.add(idx)

        if not valid_in_token:
            return ""

        out_tokens: list[str] = []
        for idx in valid_in_token:
            if idx not in old_to_new:
                seen_order.append(idx)
                old_to_new[idx] = len(seen_order) if renumber else idx
            out_tokens.append(f"[{old_to_new[idx]}]")
        return "".join(out_tokens)

    cleaned = _CITE_TOKEN_RE.sub(_replace, raw)
    if bad:
        # 剔除越界引用后，温和清理中文标点前残留的悬空空格（例如 "30 天 。" -> "30 天。"）
        cleaned = _SPACE_BEFORE_CN_PUNCT_RE.sub(r"\1", cleaned)

    if renumber:
        ordered_orig = seen_order
        filtered = [
            {**citations[orig_idx - 1], "ref": new_idx}
            for new_idx, orig_idx in enumerate(ordered_orig, start=1)
        ]
        used_refs = list(range(1, len(filtered) + 1))
    else:
        ordered_orig = sorted(seen_order)
        filtered = [
            {**citations[orig_idx - 1], "ref": orig_idx}
            for orig_idx in ordered_orig
        ]
        used_refs = ordered_orig

    return {
        "answer": cleaned,
        "citations": filtered,
        "used": used_refs,
        "dropped": sorted(bad),
        "changed": cleaned != raw,
    }


async def ask(
    question: str,
    *,
    top_k: int | None = None,
    threshold: float | None = None,
    use_rerank: bool = True,
    vector_only: bool = False,
    rerank_backend: str | None = None,
    temperature: float = 0.1,
    stream_output: bool = False,
    renumber: bool = True,
    on_token: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """端到端带引用 RAG 问答入口：检索精排 -> 阈值拒答 -> 上下文拼装 -> 生成 -> 引用校验。"""
    t_start = time.perf_counter()
    active_threshold = settings.grade_threshold if threshold is None else float(threshold)

    # 1. 检索 + 精排
    t_ret = time.perf_counter()
    retrieved = await rag_retrieve(
        question,
        top_k=top_k or settings.retrieve_top_k,
        use_rerank=use_rerank,
        vector_only=vector_only,
        rerank_backend=rerank_backend,
    )
    retrieve_ms = int((time.perf_counter() - t_ret) * 1000)

    all_citations = build_citations(retrieved)
    refuse_flag, top_score = should_refuse(retrieved, threshold=active_threshold)

    # 2. 检索层硬拒答闸门：低分或空召回直接短路，不进 LLM
    if refuse_flag:
        reason = "empty_retrieval" if not retrieved else "low_score"
        if on_token:
            on_token(REFUSAL_ANSWER)
        total_ms = int((time.perf_counter() - t_start) * 1000)
        return {
            "question": question,
            "answer": REFUSAL_ANSWER,
            "raw_answer": REFUSAL_ANSWER,
            "context": "（无）",
            "citations": [],
            "all_citations": all_citations,
            "refused": True,
            "refuse_reason": reason,
            "top_score": round(top_score, 4),
            "threshold": active_threshold,
            "dropped_refs": [],
            "used_refs": [],
            "usage": {"token_in": 0, "token_out": 0},
            "timings": {
                "retrieve_ms": retrieve_ms,
                "generate_ms": 0,
                "total_ms": total_ms,
            },
            "retrieved_count": len(retrieved),
        }

    # 3. 拼装带编号的上下文与 Prompt
    context = prompts.build_context(retrieved)
    user_prompt = prompts.ANSWER_TEMPLATE.format(
        history="（无）",
        context=context,
        sql_block="（无）",
        question=question,
    )

    # 4. 调用生成模型（支持同步 / 流式）
    t_gen = time.perf_counter()
    usage = {"token_in": 0, "token_out": 0}
    if stream_output:
        messages = [
            {"role": "system", "content": prompts.ANSWER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
        parts: list[str] = []
        async for chunk in llm_stream(messages, temperature=temperature):
            if "delta" in chunk:
                delta = chunk["delta"]
                parts.append(delta)
                if on_token:
                    on_token(delta)
            elif "usage" in chunk:
                usage = chunk["usage"]
        raw_answer = "".join(parts)
    else:
        raw_answer, usage = await llm_chat(
            user_prompt,
            system=prompts.ANSWER_SYSTEM,
            temperature=temperature,
        )
        if on_token:
            on_token(raw_answer)
    generate_ms = int((time.perf_counter() - t_gen) * 1000)

    # 5. 引用校验 + 同步裁剪
    verified = verify_citations(raw_answer, all_citations, renumber=renumber)
    final_answer = verified["answer"]
    final_citations = verified["citations"]

    # 如果模型基于上下文判定资料未覆盖并主动拒答，标记为 model_refusal
    model_refused = "现有资料中未找到相关内容" in final_answer and not final_citations
    total_ms = int((time.perf_counter() - t_start) * 1000)

    return {
        "question": question,
        "answer": final_answer,
        "raw_answer": raw_answer,
        "context": context,
        "citations": final_citations,
        "all_citations": all_citations,
        "refused": model_refused,
        "refuse_reason": "model_refusal" if model_refused else None,
        "top_score": round(top_score, 4),
        "threshold": active_threshold,
        "dropped_refs": verified["dropped"],
        "used_refs": verified["used"],
        "changed_by_verify": verified["changed"],
        "usage": usage,
        "timings": {
            "retrieve_ms": retrieve_ms,
            "generate_ms": generate_ms,
            "total_ms": total_ms,
        },
        "retrieved_count": len(retrieved),
    }


def _fmt_citation_line(c: dict) -> str:
    loc_parts = [c.get("doc_name") or "未知文档"]
    if c.get("page_no"):
        loc_parts.append(f"第 {c['page_no']} 页")
    if c.get("section_path"):
        loc_parts.append(c["section_path"])
    score_tag = f"{c.get('score', 0.0):.4f}"
    if c.get("score_source"):
        score_tag += f"({c['score_source']})"
    snippet = (c.get("snippet") or "").replace("\n", " ").strip()
    return (
        f"  [{c['ref']}] {' · '.join(loc_parts)} | score={score_tag} | chunk#{c.get('chunk_id')}\n"
        f"      摘要：{snippet}"
    )


async def _cli_main() -> None:
    import argparse
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="D12 带引用的 RAG 问答 CLI（M1 里程碑）")
    parser.add_argument("question", help="要提问的问题")
    parser.add_argument("-k", "--top-k", type=int, default=settings.retrieve_top_k, help="检索保留片段数")
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.grade_threshold,
        help="拒答阈值（默认读取 GRADE_THRESHOLD）",
    )
    parser.add_argument(
        "--backend",
        choices=["bge", "llm", "none"],
        default=None,
        help="覆盖精排后端（bge / llm / none）",
    )
    parser.add_argument("--no-rerank", action="store_true", help="关闭 Rerank 精排")
    parser.add_argument("--vector-only", action="store_true", help="仅使用向量检索")
    parser.add_argument("--stream", action="store_true", help="启用流式逐字输出")
    parser.add_argument("--no-renumber", action="store_true", help="不重排引用序号（保留原始 ref）")
    parser.add_argument("--show-context", action="store_true", help="打印拼装后的【参考资料】原文")
    args = parser.parse_args()

    use_rerank = not args.no_rerank and args.backend != "none"
    active_backend = args.backend or settings.rerank_backend

    await init_pool()
    try:
        print(f"\n问题：{args.question}")
        print(
            f"配置：top_k={args.top_k} | threshold={args.threshold} "
            f"| rerank={active_backend if use_rerank else 'off'} "
            f"| vector_only={args.vector_only}"
        )
        print("-" * 72)

        if args.stream:
            print("回答（流式）：", end="", flush=True)
            res = await ask(
                args.question,
                top_k=args.top_k,
                threshold=args.threshold,
                use_rerank=use_rerank,
                vector_only=args.vector_only,
                rerank_backend=args.backend,
                stream_output=True,
                renumber=not args.no_renumber,
                on_token=lambda tok: print(tok, end="", flush=True),
            )
            print()
            if res.get("changed_by_verify"):
                print("\n[引用校验已修正正文，最终版如下]")
                print(res["answer"])
        else:
            res = await ask(
                args.question,
                top_k=args.top_k,
                threshold=args.threshold,
                use_rerank=use_rerank,
                vector_only=args.vector_only,
                rerank_backend=args.backend,
                stream_output=False,
                renumber=not args.no_renumber,
            )
            print("回答：")
            print(res["answer"])

        if args.show_context and res.get("context"):
            print("\n" + "=" * 72)
            print("【拼装后的参考资料】")
            print(res["context"])

        print("\n" + "-" * 72)
        if res["refused"]:
            print(
                f"状态：已拒答（reason={res['refuse_reason']}, "
                f"top_score={res['top_score']:.4f} < threshold={res['threshold']}）"
            )
        else:
            cites = res["citations"]
            print(
                f"引用溯源（共 {len(cites)}/{res['retrieved_count']} 条被实际引用，"
                f"top_score={res['top_score']:.4f}）："
            )
            if cites:
                for c in cites:
                    print(_fmt_citation_line(c))
            else:
                print("  （回答未引用任何片段）")

        if res["dropped_refs"]:
            print(f"警告：引用校验已剔除越界编号 {res['dropped_refs']}")

        t = res["timings"]
        u = res["usage"]
        print(
            f"\n统计：retrieve={t['retrieve_ms']}ms | generate={t['generate_ms']}ms "
            f"| total={t['total_ms']}ms | token_in={u['token_in']} / token_out={u['token_out']}"
        )
    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(_cli_main())
