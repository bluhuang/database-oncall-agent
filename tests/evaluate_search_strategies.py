#!/usr/bin/env python3
"""
RAG 检索策略对比评估脚本

对比 4 种检索策略在 20 条 NQ 查询上的效果：
  1. 纯向量检索 (vector)
  2. 纯 BM25 (bm25)
  3. 混合 RRF 融合 (hybrid)
  4. 混合 + 重排序 (hybrid + rerank)

指标: Hit Rate@K, MRR, NDCG@K, 延迟 (ms/query)

用法:
    python tests/evaluate_search_strategies.py --limit 20
    python tests/evaluate_search_strategies.py --rebuild --limit 30 --tag baseline_v2
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict as dd
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from tqdm import tqdm

from app.config import config, eval_config
from app.services.hybrid_search_service import hybrid_search_service
from app.services.vector_search_service import SearchResult

REPORT_DIR = Path("docs/benchmarks")

STRATEGY_CN = {
    "vector": "纯向量",
    "bm25": "纯 BM25",
    "hybrid": "混合 RRF",
    "hybrid-rerank": "混合 + 重排序",
}


def _ensure_data_loaded() -> Tuple[List[dict], List[dict]]:
    """从本地 parquet 加载 NQ 数据并返回 corpus + samples。"""
    from tests.evaluate_nq import load_nq_dataset, _load_builtin_dataset

    dataset_name = eval_config.eval_dataset
    if dataset_name == "builtin":
        corpus, _, all_samples = _load_builtin_dataset()
    else:
        data_path = "data/nq_parquet"
        corpus, _, all_samples = load_nq_dataset(data_path=data_path)

    corpus_limit = getattr(eval_config, "eval_corpus_limit", 0) or 50
    if corpus_limit and len(corpus) > corpus_limit:
        import random
        random.seed(42)
        selected = set(random.sample([d["doc_id"] for d in corpus], corpus_limit))
        corpus = [d for d in corpus if d["doc_id"] in selected]

    all_doc_ids = {d["doc_id"] for d in corpus}
    valid_samples = [s for s in all_samples if s["doc_id"] in all_doc_ids]
    return corpus, valid_samples


def _build_indexes(corpus: List[dict], force_rebuild: bool):
    """构建 Milvus 向量索引 + BM25 索引。"""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    import uuid

    from tests.evaluate_nq import setup_eval_collection, build_corpus_index

    collection_name = eval_config.eval_collection_name
    chunk_size = eval_config.eval_chunk_size
    chunk_overlap = eval_config.eval_chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    # === 分块 ===
    all_chunks: List[Document] = []
    for entry in tqdm(corpus, desc="分块"):
        text = entry.get("text", "")
        if not text or not text.strip():
            continue
        doc_id = str(entry.get("doc_id", ""))
        meta = {"source": doc_id}
        try:
            chunks = splitter.create_documents(texts=[text], metadatas=[meta])
        except Exception:
            chunks = [Document(page_content=text[:chunk_size * 2], metadata=meta)]
        all_chunks.extend(chunks)

    logger.info(f"分块完成: {len(corpus)} 篇文档 → {len(all_chunks)} 个片段")

    # === Milvus 索引 ===
    store, existing = setup_eval_collection(collection_name, drop_existing=force_rebuild)
    if existing == 0:
        build_corpus_index(corpus, store, chunk_size, chunk_overlap, concurrency=1)

    # === BM25 索引 ===
    hybrid_search_service.build_bm25_index(all_chunks)
    logger.info(f"BM25 索引构建完成: {len(all_chunks)} 个片段")

    return store


def _run_strategies(
    samples: List[dict],
    top_k: int,
    eval_store,  # langchain_milvus.Milvus 实例
) -> Dict[str, List[dict]]:
    """对每条查询分别运行 4 种策略，返回结果。"""
    strategies = {
        "vector":         dict(mode="vector",  rrf_k=60, rerank=False),
        "bm25":           dict(mode="bm25",    rrf_k=60, rerank=False),
        "hybrid":         dict(mode="hybrid",  rrf_k=60, rerank=False),
        "hybrid-rerank":  dict(mode="hybrid",  rrf_k=60, rerank=True),
    }

    all_results: Dict[str, List[dict]] = {k: [] for k in strategies}

    for sample in tqdm(samples, desc="查询评估"):
        question = sample["question"]
        target_doc = sample["doc_id"]

        for sname, sparams in strategies.items():
            t0 = time.perf_counter()
            try:
                if sparams["mode"] == "vector":
                    # 直接使用 eval store 的向量检索
                    res = _vector_search_store(eval_store, question, top_k)
                elif sparams["mode"] == "bm25":
                    res = hybrid_search_service.search(
                        query=question, top_k=top_k,
                        mode="bm25",
                        rrf_k=sparams["rrf_k"],
                        rerank=sparams["rerank"],
                    )
                else:
                    tmp = hybrid_search_service.search(
                        query=question, top_k=top_k * 3,
                        mode="vector",
                        rrf_k=sparams["rrf_k"],
                        rerank=False,
                    )
                    bm25_tmp = hybrid_search_service.search(
                        query=question, top_k=top_k * 3,
                        mode="bm25",
                        rrf_k=sparams["rrf_k"],
                        rerank=False,
                    )
                    res = _rrf([r.id for r in tmp], tmp, [r.id for r in bm25_tmp], bm25_tmp, top_k)
                    if sparams["rerank"]:
                        res = _rerank(question, res, top_k)
            except Exception as e:
                logger.warning(f"[{sname}] 搜索失败: {e}")
                res = []
            latency_ms = (time.perf_counter() - t0) * 1000

            retrieved_ids = [r.id for r in res]
            relevance = [1 if rid == target_doc else 0 for rid in retrieved_ids]

            all_results[sname].append({
                "qid": sample["qid"],
                "question": question,
                "target_doc": target_doc,
                "retrieved_ids": retrieved_ids,
                "relevance": relevance,
                "latency_ms": latency_ms,
            })

    return all_results


def _vector_search_store(store, query: str, top_k: int) -> List[SearchResult]:
    """使用 eval store 直接做向量检索。"""
    from app.services.vector_search_service import SearchResult
    hits = store.similarity_search_with_score(query, k=top_k)
    return [
        SearchResult(
            id=doc.metadata.get("source", ""),
            content=doc.page_content,
            score=float(score),
            metadata=doc.metadata,
        )
        for doc, score in hits
    ]


def _rrf(vec_ids, vec_results, bm25_ids, bm25_results, top_k, k=60):
    """简化版 RRF 融合。"""
    from app.services.vector_search_service import SearchResult
    scores = {}
    cmap = {}
    for rank, (rid, r) in enumerate(zip(vec_ids, vec_results), 1):
        scores[rid] = scores.get(rid, 0) + 1.0 / (k + rank)
        if rid not in cmap:
            cmap[rid] = r
    for rank, (rid, r) in enumerate(zip(bm25_ids, bm25_results), 1):
        scores[rid] = scores.get(rid, 0) + 1.0 / (k + rank)
        if rid not in cmap:
            cmap[rid] = r
    sorted_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [
        SearchResult(id=cid, content=cmap[cid].content, score=scores[cid], metadata=cmap[cid].metadata)
        for cid in sorted_ids
    ]


def _rerank(query: str, results: list, top_k: int):
    """重排序。"""
    from app.services.reranker_service import RerankerService
    r = RerankerService()
    return r.rerank(query, results, top_k)


def _compute_metrics(
    results: Dict[str, List[dict]],
    k_vals: List[int],
) -> Dict[str, dict]:
    """计算所有策略的检索指标。"""
    summary = {}
    for sname, entries in results.items():
        buckets: Dict[str, list] = {
            f"hit_rate@{k}": [] for k in k_vals
        }
        buckets["mrr"] = []
        for k in k_vals:
            buckets[f"ndcg@{k}"] = []
        buckets["latency_ms"] = []

        for entry in entries:
            rel = entry["relevance"]
            lat = entry["latency_ms"]
            buckets["latency_ms"].append(lat)

            for k in k_vals:
                hit = 1 if any(rel[:k]) else 0
                buckets[f"hit_rate@{k}"].append(hit)

            rr = next((1.0 / i for i, r in enumerate(rel, 1) if r == 1), 0.0)
            buckets["mrr"].append(rr)

            for k in k_vals:
                dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))
                ideal = sorted(rel, reverse=True)[:k]
                idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
                buckets[f"ndcg@{k}"].append(dcg / idcg if idcg > 0 else 0.0)

        strat_summary = {}
        for name, values in buckets.items():
            if values:
                arr = np.array(values, dtype=float)
                strat_summary[name] = {
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std()), 4),
                }
        summary[sname] = strat_summary
    return summary


def _print_table(summary: Dict[str, dict], k_vals: List[int]) -> None:
    """打印对比表格。"""
    strategies = ["vector", "bm25", "hybrid", "hybrid-rerank"]
    metrics = [f"hit_rate@{k}" for k in k_vals] + ["mrr"] + [f"ndcg@{k}" for k in k_vals] + ["latency_ms"]

    header = f"| 策略 | " + " | ".join(f"Hit@{k}" for k in k_vals) + " | MRR |" + " | ".join(f"NDCG@{k}" for k in k_vals) + " | 延迟(ms) |"
    sep = "|------|" + "|".join(["-" * 5]) * (len(k_vals)*2 + 1 + len(k_vals)) + "-----|"
    
    # Actually simpler:
    print()
    print("| 策略 |", " | ".join(m for m in metrics), "|")
    print("|------|", " | ".join("------" for _ in metrics), "|")
    for sname in strategies:
        if sname not in summary:
            continue
        cn = STRATEGY_CN.get(sname, sname)
        vals = []
        for m in metrics:
            if m in summary[sname]:
                v = summary[sname][m]["mean"]
                if "latency" in m:
                    vals.append(f"{v:.0f}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append("-")
        print(f"| {cn} |", " | ".join(vals), "|")
    print()


def main():
    p = argparse.ArgumentParser(description="RAG 检索策略对比评估")
    p.add_argument("--limit", type=int, default=20, help="查询样本数")
    p.add_argument("--rebuild", action="store_true", help="强制重建索引")
    p.add_argument("--tag", type=str, default="", help="报告标签")
    p.add_argument("--top_k", type=int, default=5, help="检索 Top-K")
    p.add_argument("--k_vals", type=str, default="1,3,5", help="评估 K 值")
    args = p.parse_args()

    limit = args.limit or eval_config.eval_limit
    top_k = args.top_k or eval_config.eval_top_k
    k_vals = [int(x.strip()) for x in args.k_vals.split(",")]
    tag = args.tag or "compare"

    logger.info("=" * 60)
    logger.info("  RAG 检索策略对比评估")
    logger.info(f"  查询数: {limit}  |  Top-K: {top_k}  |  K 值: {k_vals}")
    logger.info("=" * 60)

    corpus, all_samples = _ensure_data_loaded()
    if limit and len(all_samples) > limit:
        import random
        random.seed(42)
        samples = random.sample(all_samples, limit)
    else:
        samples = all_samples
    logger.info(f"语料库: {len(corpus)} 篇, 查询样本: {len(samples)} 条")

    store = _build_indexes(corpus, args.rebuild)
    results = _run_strategies(samples, top_k, store)
    summary = _compute_metrics(results, k_vals)

    _print_table(summary, k_vals)

    # --- JSON 报告 ---
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"strategy_compare_{ts}_{tag}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"limit": limit, "top_k": top_k, "k_vals": k_vals, "tag": tag},
            "summary": {s: {k: v for k, v in d.items()} for s, d in summary.items()},
        }, f, ensure_ascii=False, indent=2, default=str)

    # --- Markdown 报告 ---
    md_path = REPORT_DIR / f"strategy_compare_{ts}_{tag}.md"
    lines = [
        "# RAG 检索策略对比报告",
        f"**时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**标签**: `{tag}`",
        f"**查询数**: {limit}, **Top-K**: {top_k}",
        "",
        "## 整体指标",
        "",
    ]
    strategies = ["vector", "bm25", "hybrid", "hybrid-rerank"]
    metrics = [f"hit_rate@{k}" for k in k_vals] + ["mrr"] + [f"ndcg@{k}" for k in k_vals] + ["latency_ms"]
    lines.append("| 策略 | " + " | ".join(m for m in metrics) + " |")
    lines.append("|------|" + "|".join("------" for _ in metrics) + "|")
    for sname in strategies:
        if sname not in summary:
            continue
        cn = STRATEGY_CN.get(sname, sname)
        vals = []
        for m in metrics:
            if m in summary[sname]:
                v = summary[sname][m]["mean"]
                vals.append(f"{v:.0f}" if "latency" in m else f"{v:.4f}")
            else:
                vals.append("-")
        lines.append("| " + cn + " | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("---")
    lines.append("*由 `tests/evaluate_search_strategies.py` 自动生成*")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"报告: {json_path}  {md_path}")


if __name__ == "__main__":
    main()
