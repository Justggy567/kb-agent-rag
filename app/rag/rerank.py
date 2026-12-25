"""D11 Rerank 精排模块：将粗召回（RRF / 向量）的候选列表按真实相关性重排。

为什么检索需要两段式（粗召回 + 精排）：
    1. Bi-Encoder（如 bge-m3）把 query 和文档片段分开编码成独立向量，可以离线预计算并走 pgvector HNSW 索引，
       查询复杂度低，但双塔独立编码会丢失细粒度语义交互（如数字阈值、否定词、精确条款条件）。
    2. Cross-Encoder（如 bge-reranker-v2-m3）把 [query, chunk] 拼在一起过一遍 Transformer，
       每个词都能做跨句注意力交互，排序精度显著更高；但无法离线预计算，成本是 O(候选数)。
    3. 因此工程上采用“先便宜召回 ~20 条 → 再昂贵精排取 Top 6”的两段漏斗结构。

本模块设计要点：
    - 支持三种后端：bge（本地 Cross-Encoder）/ llm（大模型打分）/ none（关闭精排），可通过配置或调用参数切换
    - bge 后端优先使用环境已安装的 sentence_transformers.CrossEncoder（自动启用 CUDA / FP16），
      未安装时兼容回退到 FlagEmbedding.FlagReranker
    - 模型采用进程级单例 + 线程锁延迟加载，并通过 asyncio.to_thread 卸载到线程池，避免阻塞 FastAPI 事件循环
    - 所有后端输出的 rerank_score 统一归一化到 [0.0, 1.0]，与下游 grade_threshold=0.35 量纲对齐
    - 精排属于增强项而非强依赖：任何异常都会打 warning 日志并安全降级保留原顺序，绝不让主链路 500
    - 不原地修改调用方传入的候选字典（浅拷贝隔离），便于评测脚本对同一批 RRF 候选重复跑多组对照
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Any

from app.config import settings
from app.llm import chat_json

logger = logging.getLogger(__name__)

VALID_BACKENDS = {"bge", "llm", "none"}

# 进程级单例：避免每次请求重复加载 1~2GB 模型权重导致延迟飙升或显存 OOM
_BGE_MODEL: Any = None
_BGE_ENGINE: str | None = None  # "sentence_transformers" | "flag_embedding"
_BGE_LOCK = threading.Lock()


# ---------------------------------------------------------------
# LLM-as-Reranker 提示词
# 注意：使用 1..N 临时序号代替数据库自增 chunk_id，降低模型编错编号的概率
# ---------------------------------------------------------------
RERANK_PROMPT = """你是企业知识库检索精排器。请给下面每个候选片段与【问题】的相关度打分（0-10 的整数）。

评分标准：
10 = 直接、明确回答了问题的核心结论或具体数值/条款
7-9 = 高度相关，包含回答所需的关键规则或依据
4-6 = 部分相关，仅提供同主体下的背景或相邻条款
1-3 = 弱相关，仅出现个别相同词语，或主体/对象与问题不一致（如问题问外部/竞品数据而片段只讲本公司定义）
0 = 完全不相关

【问题】
{question}

【候选片段】
{candidates}

严格只输出 JSON 对象，格式如下（idx 必须对应候选片段方括号中的数字）：
{{"scores": [{{"idx": 1, "score": 9}}, {{"idx": 2, "score": 3}}]}}"""


def _clamp01(value: float) -> float:
    """将分数裁剪到 [0.0, 1.0]，并过滤 NaN / Inf。"""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _load_bge_model() -> tuple[Any, str]:
    """线程安全的进程级延迟加载。

    加载顺序：
    1. 优先 sentence_transformers.CrossEncoder（当前环境已安装且支持 CUDA RTX 显卡与本地缓存）
       - 先尝试 local_files_only=True，命中本地 HF 缓存时可秒级离线加载，避免联网校验卡顿
       - 本地无缓存时自动回退到联网下载
    2. 若未安装 sentence_transformers，再回退尝试 FlagEmbedding.FlagReranker
    """
    global _BGE_MODEL, _BGE_ENGINE
    if _BGE_MODEL is not None and _BGE_ENGINE is not None:
        return _BGE_MODEL, _BGE_ENGINE

    with _BGE_LOCK:
        # Double-Checked Locking：拿到锁后再检查一次，防止并发首请求重复加载模型
        if _BGE_MODEL is not None and _BGE_ENGINE is not None:
            return _BGE_MODEL, _BGE_ENGINE

        model_name = settings.rerank_model
        max_len = settings.rerank_max_length

        # 路径 A：sentence_transformers.CrossEncoder
        try:
            import torch  # noqa: PLC0415
            from sentence_transformers import CrossEncoder  # noqa: PLC0415

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_kwargs: dict[str, Any] = {}
            if device == "cuda":
                # CUDA 上用 FP16 推理，显存减半、速度更快；纯 CPU 不强开 FP16 避免告警或报错
                model_kwargs["dtype"] = torch.float16

            try:
                model = CrossEncoder(
                    model_name,
                    device=device,
                    max_length=max_len,
                    local_files_only=True,
                    model_kwargs=model_kwargs or None,
                )
            except Exception:
                # 首次运行尚未下载到本地缓存时，允许联网拉取
                model = CrossEncoder(
                    model_name,
                    device=device,
                    max_length=max_len,
                    local_files_only=False,
                    model_kwargs=model_kwargs or None,
                )

            _BGE_MODEL = model
            _BGE_ENGINE = "sentence_transformers"
            logger.info(
                "BGE Reranker 已加载: engine=%s model=%s device=%s max_length=%d",
                _BGE_ENGINE,
                model_name,
                device,
                max_len,
            )
            return _BGE_MODEL, _BGE_ENGINE
        except ModuleNotFoundError:
            logger.debug("未安装 sentence_transformers，尝试回退到 FlagEmbedding")

        # 路径 B：FlagEmbedding.FlagReranker（兼容原脚手架依赖）
        from FlagEmbedding import FlagReranker  # noqa: PLC0415

        _BGE_MODEL = FlagReranker(model_name, use_fp16=True)
        _BGE_ENGINE = "flag_embedding"
        logger.info("BGE Reranker 已加载: engine=%s model=%s", _BGE_ENGINE, model_name)
        return _BGE_MODEL, _BGE_ENGINE


def _bge_score_sync(question: str, candidates: list[dict]) -> list[float]:
    """同步执行 Cross-Encoder 前向推理（由 asyncio.to_thread 在后台线程中调用）。"""
    model, engine = _load_bge_model()
    max_chars = settings.rerank_max_chars
    # 单块送审截断用 1000 字（而非 512），避免法规条款或表格末尾的关键结论被截断
    pairs = [(question, (c.get("content") or "")[:max_chars]) for c in candidates]

    if engine == "sentence_transformers":
        import torch  # noqa: PLC0415

        batch_size = 16 if str(getattr(model, "device", "")).startswith("cuda") else 8
        # 显式指定 Sigmoid 激活函数，确保任意版本下输出严格归一化到 (0, 1)
        raw_scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            activation_fn=torch.nn.Sigmoid(),
        )
    else:
        # FlagReranker 传 list[list[str]] 且 normalize=True 时输出 Sigmoid 归一化分数
        raw_scores = model.compute_score(
            [[q, doc] for q, doc in pairs],
            normalize=True,
        )

    # 关键坑点兼容：部分版本在仅 1 条输入时会直接返回标量 float（而非 list/ndarray）
    if isinstance(raw_scores, (int, float)):
        scores = [float(raw_scores)]
    else:
        scores = [float(s) for s in raw_scores]

    if len(scores) != len(candidates):
        raise ValueError(
            f"BGE Rerank 返回分数数量不匹配: expected={len(candidates)}, got={len(scores)}"
        )
    return [_clamp01(s) for s in scores]


async def _bge_rerank(question: str, candidates: list[dict]) -> list[dict]:
    """本地 Cross-Encoder 异步精排入口：把阻塞推理卸载到线程池，不卡事件循环。"""
    scores = await asyncio.to_thread(_bge_score_sync, question, candidates)
    for c, score in zip(candidates, scores, strict=True):
        c["rerank_score"] = score
    # Python Timsort 是稳定排序：分数完全相同时自动保持原 RRF 顺序
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


async def _llm_rerank(question: str, candidates: list[dict]) -> list[dict]:
    """用大模型充当 Cross-Encoder 对候选片段批量打分（0~10 分 -> 归一化到 0~1）。

    关键容错：
    - app.llm.chat_json 在两次 JSON 解析失败时会返回空字典 {} 而不抛异常。
    - 如果这里不检查 score_map 是否为空，就会把所有候选的 rerank_score 写死成 0.0，
      导致下游 grade 节点把正常检索误判为 < 0.35 并触发无效重试！
    - 因此只要解析不到任何有效打分，必须主动抛异常让外层降级，保留原有 RRF + vec_score。
    """
    max_chars = settings.rerank_max_chars
    listing = "\n\n".join(
        f"[{idx}] {(c.get('content') or '')[:max_chars]}"
        for idx, c in enumerate(candidates, start=1)
    )

    data, _ = await chat_json(
        RERANK_PROMPT.format(question=question, candidates=listing)
    )
    raw_items = data.get("scores") if isinstance(data, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("LLM Rerank 未返回有效的 scores 列表，触发降级")

    score_map: dict[int, float] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        # 兼容模型偶尔把字段名写成 id 而不是 idx
        raw_idx = item.get("idx", item.get("id"))
        raw_score = item.get("score")
        try:
            idx = int(raw_idx)
            val = float(raw_score)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= len(candidates):
            score_map[idx] = val

    if not score_map:
        raise ValueError("LLM Rerank 返回的编号均无法匹配候选列表，触发降级")

    for idx, c in enumerate(candidates, start=1):
        # 仅当至少成功解析出一部分打分时，被模型遗漏的无关片段才按 0.0 处理
        raw = score_map.get(idx, 0.0)
        c["rerank_score"] = _clamp01(raw / 10.0)

    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


async def rerank(
    question: str,
    candidates: list[dict],
    top_n: int = 6,
    *,
    backend: str | None = None,
) -> list[dict]:
    """统一精排入口（D11 固定契约）。

    参数：
        question: 用户问题（或改写后的检索词）
        candidates: 粗召回候选列表（通常来自 RRF 融合后的前 18~20 条）
        top_n: 精排后保留的条数（默认 6）
        backend: 可选覆盖后端（"bge" / "llm" / "none"），不传则读取 settings.rerank_backend

    返回：
        精排后的候选浅拷贝列表（长度 <= top_n），每条带：
        - pre_rerank_rank: 精排前在输入列表中的 1-based 名次（便于观察排名跃升）
        - rerank_score: 归一化到 [0.0, 1.0] 的精排分（仅在精排成功时写入；关闭或降级时不写入）
    """
    if not candidates or top_n <= 0:
        return []

    active_backend = (
        settings.rerank_backend if backend is None else backend
    ).strip().lower()

    # 浅拷贝隔离：避免原地修改调用方传入的候选字典，便于对照实验重复使用同一批 RRF 候选
    working = [
        {**c, "pre_rerank_rank": idx}
        for idx, c in enumerate(candidates, start=1)
    ]

    if active_backend == "none":
        return working[:top_n]

    if active_backend not in VALID_BACKENDS:
        logger.warning(
            "未知的 rerank_backend=%r（仅支持 bge / llm / none），已降级保留原排序",
            active_backend,
        )
        return working[:top_n]

    # 限制送入精排的最大候选池，防止候选过多拖慢延迟或撑爆上下文
    pool_limit = max(top_n, settings.rerank_max_candidates)
    to_score = working[:pool_limit]

    try:
        if active_backend == "bge":
            scored = await _bge_rerank(question, to_score)
        else:
            scored = await _llm_rerank(question, to_score)
        return scored[:top_n]
    except asyncio.CancelledError:
        # 客户端主动断开/取消任务时必须向上抛出，不能吞掉
        raise
    except Exception as exc:
        # 精排异常自动降级：打 warning 方便排查，并清理任何半成品 rerank_score，保留原 RRF 顺序
        logger.warning(
            "Rerank(%s) 执行失败，已降级保留原排序: %s: %s",
            active_backend,
            type(exc).__name__,
            exc,
        )
        fallback = [{k: v for k, v in c.items() if k != "rerank_score"} for c in working[:top_n]]
        return fallback


def warmup_bge() -> None:
    """可选预热：可在服务启动时提前加载 BGE 权重，消除首个请求的冷启动延迟。"""
    _load_bge_model()
