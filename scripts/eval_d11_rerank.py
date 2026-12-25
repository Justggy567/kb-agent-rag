"""D11 验收对比脚本：RRF vs BGE-Rerank（可选 + LLM-Rerank）全维度对比 + 降级自测。

用法：
    # 默认：跑 scripts/qa.jsonl 中全部 12 道 KB 题 + 6 道拒答题 + 4 项工程健壮性自测
    python -m scripts.eval_d11_rerank

    # 同时对比 LLM-Rerank（需已配置可用的 DEEPSEEK_API_KEY）
    python -m scripts.eval_d11_rerank --with-llm

    # 把 both 路线（含规则依据）的 8 道题也纳入对比（共 20 题）
    python -m scripts.eval_d11_rerank --include-both

    # 导出 Markdown 报告，可直接抄进 D24 评测文档
    python -m scripts.eval_d11_rerank --export-md eval_d11_rerank.md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tabulate import tabulate

# 允许直接 `python scripts/eval_d11_rerank.py` 或 `python -m scripts.eval_d11_rerank` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.db import close_pool, init_pool  # noqa: E402
from app.rag import rerank as rerank_mod  # noqa: E402
from app.rag.rerank import rerank, warmup_bge  # noqa: E402
from app.rag.retriever import _assign_score, _gather, rrf_fuse  # noqa: E402


def load_cases(path: Path) -> list[dict]:
    """读取 jsonl 测试集。"""
    cases: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def is_chunk_hit(chunk: dict, keys: list[str]) -> bool:
    """判断片段正文是否包含该题期望的关键信息。"""
    if not keys:
        return False
    text = (chunk.get("content") or "").lower()
    return all(k.lower() in text for k in keys)


def first_hit_rank(items: list[dict], keys: list[str]) -> int | None:
    """返回首个命中期望关键词的 1-based 名次；未命中返回 None。"""
    for idx, item in enumerate(items, start=1):
        if is_chunk_hit(item, keys):
            return idx
    return None


def fmt_loc(item: dict) -> str:
    """格式化片段来源位置（文档名 | 章节路径）。"""
    doc = item.get("doc_name") or f"doc#{item.get('doc_id')}"
    sec = item.get("section_path") or "-"
    return f"{doc} | {sec}"


def summarize_method(name: str, ranks: list[int | None], latencies_ms: list[float]) -> dict:
    """汇总某一路排序的 Hit@1 / Hit@3 / Hit@5 / MRR / 平均延迟。"""
    total = len(ranks) or 1
    hit1 = sum(1 for r in ranks if r is not None and r <= 1) / total
    hit3 = sum(1 for r in ranks if r is not None and r <= 3) / total
    hit5 = sum(1 for r in ranks if r is not None and r <= 5) / total
    mrr = sum((1.0 / r) if r is not None else 0.0 for r in ranks) / total
    avg_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p50_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    return {
        "方法": name,
        "Hit@1": f"{hit1:.1%}",
        "Hit@3": f"{hit3:.1%}",
        "Hit@5": f"{hit5:.1%}",
        "MRR": f"{mrr:.4f}",
        "均值延迟": f"{avg_ms:.1f}ms",
        "P50延迟": f"{p50_ms:.1f}ms",
    }


async def run_robustness_checks() -> list[tuple[str, bool, str]]:
    """D11 工程健壮性 4 项自测：单条输入、非法后端降级、LLM 空响应防归零、输入不可变。"""
    checks: list[tuple[str, bool, str]] = []
    sample = [
        {"id": 101, "doc_id": 1, "content": "A级客户无理由退货窗口为30天。", "vec_score": 0.72, "rrf": 0.031},
        {"id": 102, "doc_id": 2, "content": "库存预警分为红橙黄三级。", "vec_score": 0.45, "rrf": 0.025},
    ]

    # 1. 单条输入兼容性（防止标量 float 触发 TypeError）
    try:
        res_single = await rerank("A级客户退货窗口多久", [sample[0]], top_n=1, backend="bge")
        ok = (
            len(res_single) == 1
            and "rerank_score" in res_single[0]
            and 0.0 <= res_single[0]["rerank_score"] <= 1.0
        )
        checks.append(("单条候选输入 BGE 精排（防 float 标量坑）", ok, f"score={res_single[0].get('rerank_score'):.4f}"))
    except Exception as exc:
        checks.append(("单条候选输入 BGE 精排（防 float 标量坑）", False, f"{type(exc).__name__}: {exc}"))

    # 2. 浅拷贝隔离：不原地污染原始候选字典
    ok_immutable = "rerank_score" not in sample[0] and "pre_rerank_rank" not in sample[0]
    checks.append(("输入候选浅拷贝隔离（不原地污染）", ok_immutable, "原字典未被写入 rerank_score"))

    # 3. 非法 backend 自动降级，保留原顺序且不污染 rerank_score
    res_bad = await rerank("退货窗口", sample, top_n=2, backend="unknown_backend")
    ok_bad = (
        [c["id"] for c in res_bad] == [101, 102]
        and all("rerank_score" not in c for c in res_bad)
    )
    checks.append(("非法 backend 安全降级保留 RRF 顺序", ok_bad, f"ids={[c['id'] for c in res_bad]}"))

    # 4. 模拟 chat_json 解析失败返回 {} -> 必须触发降级而非全员 rerank_score=0.0
    with patch.object(rerank_mod, "chat_json", new=AsyncMock(return_value=({}, {"token_in": 0, "token_out": 0}))):
        res_empty = await rerank("退货窗口", sample, top_n=2, backend="llm")
    _assign_score(res_empty[0])
    ok_empty = (
        [c["id"] for c in res_empty] == [101, 102]
        and "rerank_score" not in res_empty[0]
        and res_empty[0]["score_source"] == "vec"
        and abs(res_empty[0]["score"] - 0.72) < 1e-6
    )
    checks.append((
        "LLM 返回空 JSON 时触发降级（防分数全归零误判）",
        ok_empty,
        f"score={res_empty[0]['score']:.2f}({res_empty[0]['score_source']})",
    ))
    return checks


async def main() -> None:
    parser = argparse.ArgumentParser(description="D11 Rerank 精排验收对比脚本")
    parser.add_argument("--qa", type=Path, default=Path("scripts/qa.jsonl"))
    parser.add_argument("-k", "--top-k", type=int, default=5, help="对比打印的 Top K（默认 5）")
    parser.add_argument("--candidates", type=int, default=20, help="送入 Rerank 的候选池大小（默认 20）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 道 KB 题（0 表示全部）")
    parser.add_argument("--include-both", action="store_true", help="将 both 路线题目也纳入检索对比")
    parser.add_argument("--with-llm", action="store_true", help="同时跑 LLM-Rerank 做三方对比")
    parser.add_argument("--quiet", action="store_true", help="只输出汇总表，不逐题展开 Top 5")
    parser.add_argument("--export-md", type=Path, default=None, help="将对比表导出为 Markdown 文件")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    all_cases = load_cases(args.qa)
    target_routes = {"kb", "both"} if args.include_both else {"kb"}
    kb_cases = [c for c in all_cases if c.get("route") in target_routes]
    if args.limit > 0:
        kb_cases = kb_cases[: args.limit]
    unanswerable_cases = [c for c in all_cases if c.get("route") == "unanswerable"]

    # 预热 BGE 模型并单独记录冷启动耗时，避免首题延迟失真
    t_warm = time.perf_counter()
    warmup_bge()
    warmup_ms = (time.perf_counter() - t_warm) * 1000
    print(f"BGE Reranker 预热完成（冷启动加载耗时 {warmup_ms:.0f} ms）")
    print(
        f"测试集：{len(kb_cases)} 道知识库题 + {len(unanswerable_cases)} 道拒答题 | "
        f"候选池 Top {args.candidates} -> 展示 Top {args.top_k} | "
        f"grade_threshold={settings.grade_threshold}\n"
    )

    await init_pool()
    try:
        rrf_ranks: list[int | None] = []
        bge_ranks: list[int | None] = []
        llm_ranks: list[int | None] = []

        rrf_latencies: list[float] = []
        bge_latencies: list[float] = []
        llm_latencies: list[float] = []

        per_case_rows: list[list[str]] = []
        improved_any = 0
        promoted_4_to_3 = 0
        promoted_6_to_3 = 0
        regressed = 0

        for idx, case in enumerate(kb_cases, start=1):
            q = case["q"]
            keys = case.get("keys") or []

            t0 = time.perf_counter()
            vec, kw = await _gather(q)
            fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})
            rrf_ms = (time.perf_counter() - t0) * 1000
            rrf_latencies.append(rrf_ms)

            pool_cands = fused[: args.candidates]
            r_rrf = first_hit_rank(pool_cands, keys)
            rrf_ranks.append(r_rrf)

            # BGE 精排（用完整候选池重排以便精确统计排名变化）
            t1 = time.perf_counter()
            bge_all = await rerank(q, pool_cands, top_n=len(pool_cands), backend="bge")
            bge_ms = (time.perf_counter() - t1) * 1000
            bge_latencies.append(bge_ms)
            r_bge = first_hit_rank(bge_all, keys)
            bge_ranks.append(r_bge)

            # 可选 LLM 精排
            r_llm: int | None = None
            llm_all: list[dict] = []
            if args.with_llm:
                t2 = time.perf_counter()
                llm_all = await rerank(q, pool_cands, top_n=len(pool_cands), backend="llm")
                llm_ms = (time.perf_counter() - t2) * 1000
                llm_latencies.append(llm_ms)
                r_llm = first_hit_rank(llm_all, keys)
                llm_ranks.append(r_llm)

            # 统计跃升情况
            delta_label = "="
            if r_rrf is not None and r_bge is not None:
                diff = r_rrf - r_bge
                if diff > 0:
                    improved_any += 1
                    delta_label = f"↑{diff}"
                    if r_rrf >= 4 and r_bge <= 3:
                        promoted_4_to_3 += 1
                    if r_rrf >= 6 and r_bge <= 3:
                        promoted_6_to_3 += 1
                elif diff < 0:
                    regressed += 1
                    delta_label = f"↓{-diff}"
            elif r_rrf is None and r_bge is not None:
                improved_any += 1
                delta_label = "NEW"

            row = [
                f"#{case['id']}",
                q[:28] + ("…" if len(q) > 28 else ""),
                ",".join(keys),
                f"#{r_rrf}" if r_rrf else "MISS",
                f"#{r_bge}" if r_bge else "MISS",
                delta_label,
                f"{bge_all[0].get('rerank_score', 0.0):.4f}" if bge_all else "-",
            ]
            if args.with_llm:
                row.append(f"#{r_llm}" if r_llm else "MISS")
            per_case_rows.append(row)

            if not args.quiet:
                print("=" * 88)
                print(
                    f"[{idx:02d}/{len(kb_cases)}] Q{case['id']}：{q}  "
                    f"(关键词={keys} | 命中排名: RRF #{r_rrf or '-'} -> BGE #{r_bge or '-'} [{delta_label}], {bge_ms:.1f}ms)"
                )
                print(f"  [RRF 前 {args.top_k}]")
                for rank, item in enumerate(pool_cands[: args.top_k], start=1):
                    mark = "✓" if is_chunk_hit(item, keys) else " "
                    v_s = f"{item['vec_score']:.3f}" if item.get("vec_score") is not None else "  -  "
                    print(
                        f"    {rank}. [{mark}] id={item['id']:<4} rrf={item['rrf']:.5f} "
                        f"vec={v_s} ranks={item.get('ranks')}  {fmt_loc(item)}"
                    )
                print(f"  [BGE-Rerank 前 {args.top_k}]")
                for rank, item in enumerate(bge_all[: args.top_k], start=1):
                    mark = "✓" if is_chunk_hit(item, keys) else " "
                    old_r = item.get("pre_rerank_rank", rank)
                    d = old_r - rank
                    mv = f"↑{d}" if d > 0 else (f"↓{-d}" if d < 0 else "=")
                    print(
                        f"    {rank}. [{mark}] id={item['id']:<4} rerank={item.get('rerank_score', 0.0):.4f} "
                        f"(RRF#{old_r:<2}->{rank} {mv:<3})  {fmt_loc(item)}"
                    )

        # ---- 1. 逐题排名变化总览 ----
        print("\n" + "#" * 88)
        print("一、逐题命中排名对比（RRF vs BGE-Rerank）")
        headers = ["ID", "问题", "关键词", "RRF名次", "BGE名次", "变化", "BGE Top1分"]
        if args.with_llm:
            headers.append("LLM名次")
        case_table = tabulate(per_case_rows, headers=headers, tablefmt="github")
        print(case_table)

        # ---- 2. 检索指标汇总 ----
        print("\n二、整体指标汇总")
        summary_rows = [
            summarize_method("混合检索 (RRF)", rrf_ranks, rrf_latencies),
            summarize_method("混合 + BGE-Rerank", bge_ranks, bge_latencies),
        ]
        if args.with_llm:
            summary_rows.append(summarize_method("混合 + LLM-Rerank", llm_ranks, llm_latencies))
        summary_table = tabulate(summary_rows, headers="keys", tablefmt="github")
        print(summary_table)
        print(
            f"\n排名变化统计：提升 {improved_any} 题（其中 4~20→前3: {promoted_4_to_3} 题，"
            f"6~20→前3: {promoted_6_to_3} 题）| 持平 {len(kb_cases) - improved_any - regressed} 题 | 下降 {regressed} 题"
        )

        # ---- 3. 拒答题分数区分度对比 ----
        print("\n三、拒答题（Unanswerable）Top1 分数对比（阈值 grade_threshold = %.2f）" % settings.grade_threshold)
        refuse_rows: list[list[str]] = []
        for case in unanswerable_cases:
            q = case["q"]
            vec, kw = await _gather(q)
            fused = rrf_fuse(named_lists={"vec": vec, "kw": kw})
            pool_cands = fused[: args.candidates]

            rrf_top1 = {**pool_cands[0]} if pool_cands else {}
            if rrf_top1:
                _assign_score(rrf_top1)
            rrf_s = rrf_top1.get("score", 0.0)

            bge_top = await rerank(q, pool_cands, top_n=1, backend="bge")
            bge_s = bge_top[0].get("rerank_score", 0.0) if bge_top else 0.0

            refuse_rows.append([
                f"#{case['id']}",
                q,
                f"{rrf_s:.4f} ({'通过⚠' if rrf_s >= settings.grade_threshold else '拒答✓'})",
                f"{bge_s:.4f} ({'通过⚠' if bge_s >= settings.grade_threshold else '拒答✓'})",
                fmt_loc(bge_top[0]) if bge_top else "-",
            ])
        refuse_table = tabulate(
            refuse_rows,
            headers=["ID", "拒答测试问题", "仅 RRF/Vec Top1分", "BGE-Rerank Top1分", "BGE 最接近片段"],
            tablefmt="github",
        )
        print(refuse_table)

        # ---- 4. 工程健壮性自测 ----
        print("\n四、工程健壮性与降级自测")
        checks = await run_robustness_checks()
        check_rows = [
            [name, "PASS ✓" if ok else "FAIL ✗", detail]
            for name, ok, detail in checks
        ]
        check_table = tabulate(check_rows, headers=["测试项", "结果", "详情"], tablefmt="github")
        print(check_table)

        # ---- 可选导出 Markdown ----
        if args.export_md:
            md_lines = [
                "# D11 Rerank 精排对比报告",
                "",
                f"- 时间：{datetime.now():%Y-%m-%d %H:%M}",
                f"- 模型：`{settings.rerank_model}`（冷启动 {warmup_ms:.0f}ms）",
                f"- 候选池：Top {args.candidates}，阈值：`grade_threshold = {settings.grade_threshold}`",
                "",
                "## 一、整体指标汇总",
                "",
                summary_table,
                "",
                "## 二、逐题命中排名对比",
                "",
                case_table,
                "",
                "## 三、拒答题 Top1 分数区分度",
                "",
                refuse_table,
                "",
                "## 四、工程健壮性自测",
                "",
                check_table,
                "",
            ]
            args.export_md.write_text("\n".join(md_lines), encoding="utf-8")
            print(f"\nMarkdown 对比报告已导出至：{args.export_md.resolve()}")
    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
