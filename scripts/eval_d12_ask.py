"""D12 验收脚本：带引用生成 + 引用校验 + 硬拒答兜底（4 项核心验收 + 节点回归）。

用法：
    # 默认：跑 4 项核心验收（3 道 KB 命中题 + 3 道拒答题 + 离线越界/对齐/全角/零来源/节点自测）
    python -m scripts.eval_d12_ask

    # 使用本地 BGE Cross-Encoder 精排验收
    python -m scripts.eval_d12_ask --backend bge

    # 跑完整 scripts/qa.jsonl 中的全部 12 道 KB 题 + 5 道纯资料未覆盖拒答题
    python -m scripts.eval_d12_ask --full
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path

from tabulate import tabulate

# 允许直接 `python scripts/eval_d12_ask.py` 或 `python -m scripts.eval_d12_ask` 运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import nodes, prompts  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import close_pool, init_pool  # noqa: E402
from app.rag.ask import REFUSAL_ANSWER, ask, verify_citations  # noqa: E402

_FINAL_REF_RE = re.compile(r"\[(\d+)\](?!\()")


def _extract_refs(text: str) -> list[int]:
    return sorted({int(x) for x in _FINAL_REF_RE.findall(text or "")})


def _make_fake_citations(count: int) -> list[dict]:
    return [
        {
            "ref": i,
            "chunk_id": 100 + i,
            "doc_id": i,
            "doc_name": f"制度文档{i}",
            "page_no": i,
            "section_path": f"第{i}章 > 第{i}条",
            "snippet": f"第{i}条原文摘要",
            "score": round(0.95 - i * 0.05, 4),
        }
        for i in range(1, count + 1)
    ]


def run_check3_verify_alignment() -> list[tuple[str, bool, str]]:
    """验收 3：越界编号剔除 + 索引对齐 + 全角/多编号兼容。"""
    results: list[tuple[str, bool, str]] = []

    # 3a. 手动把 citations 截成 1 条，原本的 [2][3] 必须自动删干净且不报错
    cites_1 = _make_fake_citations(1)
    raw_3a = "A 级客户退货窗口为 30 天[1]，超期需审批[2]，折扣标准见规范[3]。"
    out_3a = verify_citations(raw_3a, cites_1, renumber=True)
    ok_3a = (
        out_3a["answer"] == "A 级客户退货窗口为 30 天[1]，超期需审批，折扣标准见规范。"
        and out_3a["dropped"] == [2, 3]
        and len(out_3a["citations"]) == 1
        and out_3a["citations"][0]["ref"] == 1
        and out_3a["citations"][0]["chunk_id"] == 101
    )
    results.append((
        "3a. 截断 citations=1 时自动剔除 [2][3]",
        ok_3a,
        f"dropped={out_3a['dropped']} | ans={out_3a['answer']!r}",
    ))

    # 3b. 稀疏引用 [2][5] + 越界 [9]：对比 renumber=True（CLI）与 renumber=False（流式 SSE）
    cites_6 = _make_fake_citations(6)
    raw_3b = "第一项规则见[5]，补充条款见[2]，幻觉编号见[9]。"
    out_cli = verify_citations(raw_3b, cites_6, renumber=True)
    ok_cli = (
        out_cli["answer"] == "第一项规则见[1]，补充条款见[2]，幻觉编号见。"
        and out_cli["dropped"] == [9]
        and [c["ref"] for c in out_cli["citations"]] == [1, 2]
        and [c["chunk_id"] for c in out_cli["citations"]] == [105, 102]
    )
    results.append((
        "3b-1. 稀疏引用重编号对齐（renumber=True）",
        ok_cli,
        f"refs={[c['ref'] for c in out_cli['citations']]} chunks={[c['chunk_id'] for c in out_cli['citations']]}",
    ))

    out_sse = verify_citations(raw_3b, cites_6, renumber=False)
    ok_sse = (
        out_sse["answer"] == "第一项规则见[5]，补充条款见[2]，幻觉编号见。"
        and out_sse["dropped"] == [9]
        and [c["ref"] for c in out_sse["citations"]] == [2, 5]
        and [c["chunk_id"] for c in out_sse["citations"]] == [102, 105]
    )
    results.append((
        "3b-2. 流式保号防前端错位（renumber=False）",
        ok_sse,
        f"refs={[c['ref'] for c in out_sse['citations']]} chunks={[c['chunk_id'] for c in out_sse['citations']]}",
    ))

    # 3c. 全角 【2】、多编号 [1, 5, 8] / 【3、9】 兼容 + 不误伤 Markdown 链接 [1](url)
    cites_5 = _make_fake_citations(5)
    raw_3c = "详见条款【2】与规定[1, 5, 8]，以及【3、9】和外链[1](https://example.com)。"
    out_3c = verify_citations(raw_3c, cites_5, renumber=False)
    ok_3c = (
        out_3c["answer"] == "详见条款[2]与规定[1][5]，以及[3]和外链[1](https://example.com)。"
        and out_3c["dropped"] == [8, 9]
        and [c["ref"] for c in out_3c["citations"]] == [1, 2, 3, 5]
        and "https://example.com" in out_3c["answer"]
    )
    results.append((
        "3c. 全角【n】/多编号兼容 + 保护 Markdown 链接",
        ok_3c,
        f"dropped={out_3c['dropped']} | refs={[c['ref'] for c in out_3c['citations']]}",
    ))

    return results


async def run_check4_zero_source_and_nodes() -> list[tuple[str, bool, str]]:
    """验收 4：零来源幻觉清理 + LangGraph nodes.generate 拒答短路 + nodes.verify + build_context 回归。"""
    results: list[tuple[str, bool, str]] = []

    # 4a. citations 为空时仍必须清掉模型编造的 [1]【2】
    raw_4a = "根据内部规范，该周期为 7 天[1]【2】。"
    out_4a = verify_citations(raw_4a, [], renumber=True)
    ok_4a = (
        out_4a["answer"] == "根据内部规范，该周期为 7 天。"
        and out_4a["dropped"] == [1, 2]
        and out_4a["citations"] == []
    )
    results.append((
        "4a. 零来源（citations=[]）清理幻觉编号",
        ok_4a,
        f"dropped={out_4a['dropped']} | ans={out_4a['answer']!r}",
    ))

    # 4b. nodes.generate 低分/空检索硬拒答短路（不调用 LLM）
    events: list[dict] = []
    cfg = {"configurable": {"emit": events.append}}
    low_score_state = {
        "query": "公司明年的开店计划是什么？",
        "route": "kb",
        "retrieved": [
            {"id": 1, "doc_id": 1, "doc_name": "测试文档", "content": "无关内容", "score": 0.12}
        ],
        "citations": _make_fake_citations(1),
    }
    gen_out = await nodes.generate(low_score_state, cfg)
    ok_4b = (
        gen_out.get("answer") == REFUSAL_ANSWER
        and gen_out.get("citations") == []
        and any(e.get("type") == "step" and e.get("name") == "refuse" for e in events)
    )
    results.append((
        "4b. nodes.generate 低分 KB 硬拒答短路",
        ok_4b,
        f"answer={gen_out.get('answer')!r} | citations={len(gen_out.get('citations') or [])}",
    ))

    # 4c. nodes.verify 同步校验（流式保号 + 全角 + 越界剔除）
    verify_events: list[dict] = []
    v_state = {
        "answer": "标准见【2】，另见[9]。",
        "citations": _make_fake_citations(3),
    }
    v_out = await nodes.verify(v_state, {"configurable": {"emit": verify_events.append}})
    ok_4c = (
        v_out["answer"] == "标准见[2]，另见。"
        and len(v_out["citations"]) == 1
        and v_out["citations"][0]["ref"] == 2
        and v_out["citations"][0]["chunk_id"] == 102
        and any(e.get("name") == "verify" and e.get("dropped") == [9] for e in verify_events)
    )
    results.append((
        "4c. nodes.verify 全角+越界+ref 对齐回归",
        ok_4c,
        f"ans={v_out['answer']!r} | ref={v_out['citations'][0]['ref']}",
    ))

    # 4d. prompts.build_context 自动剥离块首重复 【章节】 前缀
    ctx = prompts.build_context([
        {
            "doc_name": "02-退货与退款判定细则",
            "page_no": 12,
            "section_path": "第三章 > 第六条 退货窗口",
            "content": "【第三章 > 第六条 退货窗口】\nA 级客户享受 30 天无理由退货。",
        }
    ])
    ok_4d = (
        ctx.startswith("[1]（来源：02-退货与退款判定细则 · 第 12 页 · 第三章 > 第六条 退货窗口）\n")
        and "【第三章 > 第六条 退货窗口】" not in ctx
        and "A 级客户享受 30 天无理由退货。" in ctx
    )
    results.append((
        "4d. build_context 格式规范且去重块首【章节】标签",
        ok_4d,
        ctx.splitlines()[0],
    ))

    return results


def _load_qa_cases(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def run_check1_kb_hits(
    cases: list[dict],
    *,
    backend: str | None,
    threshold: float,
) -> tuple[list[dict], bool]:
    """验收 1：正常 KB 问答命中期望结论 + 句中引用编号与 citations 严丝合缝。"""
    rows: list[dict] = []
    all_ok = True
    for c in cases:
        res = await ask(
            c["q"],
            rerank_backend=backend,
            threshold=threshold,
            renumber=True,
        )
        ans = res["answer"]
        cites = res["citations"]
        keys = c.get("keys") or []
        key_hit = all(k.lower() in ans.lower() for k in keys)
        refs_in_text = _extract_refs(ans)
        refs_in_cites = [x["ref"] for x in cites]
        refs_aligned = bool(cites) and refs_in_text == refs_in_cites
        has_loc = all(bool(x.get("doc_name")) and bool(x.get("section_path") or x.get("page_no")) for x in cites)
        passed = (not res["refused"]) and key_hit and refs_aligned and has_loc
        if not passed:
            all_ok = False

        top_loc = "-"
        if cites:
            first = cites[0]
            loc_detail = first.get("section_path") or f"p.{first.get('page_no')}"
            top_loc = f"{first['doc_name']} | {loc_detail}"
        rows.append(
            {
                "题号": c["id"],
                "问题": c["q"][:22],
                "结果": "PASS" if passed else "FAIL",
                "命中词": "✓" if key_hit else f"缺{keys}",
                "引用对齐": f"✓({len(cites)}条)" if refs_aligned else f"text={refs_in_text}/cites={refs_in_cites}",
                "最高分": f"{res['top_score']:.3f}",
                "首条溯源": top_loc[:34],
                "耗时": f"{res['timings']['total_ms']}ms",
            }
        )
    return rows, all_ok


async def run_check2_refusals(
    cases: list[dict],
    *,
    backend: str | None,
    threshold: float,
) -> tuple[list[dict], bool]:
    """验收 2：未覆盖问题触发拒答，无编造、无误引用。"""
    rows: list[dict] = []
    all_ok = True
    for c in cases:
        res = await ask(
            c["q"],
            rerank_backend=backend,
            threshold=threshold,
            renumber=True,
        )
        ans = res["answer"]
        cites = res["citations"]
        refused_ok = (
            res["refused"]
            and "未找到" in ans
            and len(cites) == 0
        )
        if not refused_ok:
            all_ok = False

        tok = res["usage"]["token_in"] + res["usage"]["token_out"]
        rows.append(
            {
                "题号": c["id"],
                "问题": c["q"][:24],
                "结果": "PASS" if refused_ok else "FAIL",
                "拒答方式": res["refuse_reason"] or "未拒答",
                "最高分": f"{res['top_score']:.3f}",
                "生成Token": tok,
                "回答预览": ans.replace("\n", " ")[:30],
            }
        )
    return rows, all_ok


async def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="D12 带引用生成与校验 4 项验收测试")
    parser.add_argument("--qa", type=Path, default=Path("scripts/qa.jsonl"))
    parser.add_argument("--backend", choices=["bge", "llm", "none"], default=None, help="覆盖精排后端")
    parser.add_argument("--threshold", type=float, default=settings.grade_threshold, help="拒答阈值")
    parser.add_argument("--full", action="store_true", help="跑全部 12 道 KB 题 + 5 道资料未覆盖拒答题")
    args = parser.parse_args()

    active_backend = args.backend or settings.rerank_backend
    all_cases = _load_qa_cases(args.qa)

    if args.full:
        kb_cases = [c for c in all_cases if c["route"] == "kb"]
        # 剔除 id=36（毛利率）：文档明确写了“无成本数据不得估算”，属于资料明确告知无法计算而非低分未覆盖
        refuse_cases = [c for c in all_cases if c["route"] == "unanswerable" and c["id"] != 36]
    else:
        kb_ids = {1, 4, 6}       # A级退货30天 / 折扣审批四档 / 红色库存预警0.8倍
        refuse_ids = {35, 37, 39}  # 明年开店计划 / 供应商账期 / 竞品销售额
        kb_cases = [c for c in all_cases if c["id"] in kb_ids]
        refuse_cases = [c for c in all_cases if c["id"] in refuse_ids]

    print("=" * 78)
    print(f"D12 验收测试 | rerank_backend={active_backend} | threshold={args.threshold} | mode={'full' if args.full else 'quick'}")
    print("=" * 78)

    # 离线确定性测试（验收 3 & 验收 4）
    c3 = run_check3_verify_alignment()
    c4 = await run_check4_zero_source_and_nodes()

    print("\n【验收 3 & 4 · 引用校验、索引对齐、零来源清理与节点回归】")
    unit_table = [
        {"检查项": name, "状态": "PASS" if ok else "FAIL", "详情": detail}
        for name, ok, detail in (*c3, *c4)
    ]
    print(tabulate(unit_table, headers="keys", tablefmt="github"))
    ok3 = all(ok for _, ok, _ in c3)
    ok4 = all(ok for _, ok, _ in c4)

    # 在线端到端测试（验收 1 & 验收 2）
    await init_pool()
    try:
        kb_rows, ok1 = await run_check1_kb_hits(
            kb_cases, backend=args.backend, threshold=args.threshold
        )
        refuse_rows, ok2 = await run_check2_refusals(
            refuse_cases, backend=args.backend, threshold=args.threshold
        )
    finally:
        await close_pool()

    print("\n【验收 1 · 正常命中 + 引用编号/溯源位置对齐】")
    print(tabulate(kb_rows, headers="keys", tablefmt="github"))

    print("\n【验收 2 · 未覆盖问题拒答兜底（0 编造）】")
    print(tabulate(refuse_rows, headers="keys", tablefmt="github"))

    summary = [
        ("验收 1：正常命中 + 引用溯源闭环", ok1),
        ("验收 2：未覆盖问题拒答兜底", ok2),
        ("验收 3：越界剔除 + 索引对齐 + 全角/多编号", ok3),
        ("验收 4：零来源幻觉清理 + LangGraph 节点回归", ok4),
    ]
    print("\n" + "=" * 78)
    print("总览：")
    for title, ok in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    print("=" * 78)

    if not all(ok for _, ok in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
