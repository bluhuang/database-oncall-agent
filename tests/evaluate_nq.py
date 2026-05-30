#!/usr/bin/env python3
"""
Natural Questions RAG 评估脚本

从 Hugging Face 加载 Natural Questions 数据集（原始版，包含 Wikipedia HTML 语料），
构建 Milvus 向量库 → 检索 → 生成 → 评估（检索指标 + Ragas 生成指标）。

用法:
    python tests/evaluate_nq.py --limit 50
    python tests/evaluate_nq.py --rebuild --chunk_size 1024 --chunk_overlap 100 --top_k 3
    python tests/evaluate_nq.py --limit 200 --eval_k_list 1,3,5,10 --skip_generate

评估指标:
    - 检索: Hit Rate@K, MRR
    - 生成: Faithfulness (忠实度), Answer Relevancy (答案相关性) [通过 Ragas]

配置优先级: 命令行 > .env (EVAL_*) > config.py 默认值
"""

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
from collections import defaultdict as dd
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from pymilvus import utility
from tqdm import tqdm

from app.config import config, eval_config
from app.core.milvus_client import milvus_manager
from app.services.vector_embedding_service import vector_embedding_service
from app.services.rag_agent_service import rag_agent_service

# Ragas 0.4.x 兼容补丁
import langchain_community.chat_models  # noqa: F811
import langchain_google_vertexai  # noqa: F811
import sys as _sys
_sys.modules["langchain_community.chat_models.vertexai"] = langchain_google_vertexai
langchain_community.chat_models.vertexai = langchain_google_vertexai

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
REPORT_DIR = Path("docs/benchmarks")

_METRIC_CN: Dict[str, str] = {
    "faithfulness": "忠实度 (Faithfulness)",
    "answer_relevancy": "答案相关性 (Answer Relevancy)",
    "ContextRecall": "上下文召回率 (Context Recall)",
}


# ==================== HTML → 纯文本 ====================

def html_to_text(html_content: str) -> str:
    """简易 HTML 到纯文本转换（不依赖第三方库）。"""
    if not html_content or not html_content.strip():
        return ""

    text = html_content
    # 移除 <script> / <style> 块
    text = re.sub(
        r"<(script|style)[^>]*>.*?</\1>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # 块级标签换行
    text = re.sub(
        r"</?(p|div|h[1-6]|li|tr|br|table|ul|ol|dl|section|article|header|footer|blockquote)[^>]*>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    # 移除剩余 HTML 标签
    text = re.sub(r"<[^>]+>", "", text)
    # 常见实体
    for ent, char in [
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", '"'),
        ("&#39;", "'"),
        ("&nbsp;", " "),
        ("&#160;", " "),
    ]:
        text = text.replace(ent, char)
    text = re.sub(r"&#?\w+;", " ", text)
    # 合并空白
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def extract_long_answer(html_bytes: bytes, start_byte: int, end_byte: int) -> str:
    """从 HTML 字节中按 byte 范围提取长答案文本片段。"""
    if start_byte < 0 or end_byte <= start_byte:
        return ""
    try:
        chunk = html_bytes[start_byte:end_byte]
        text = chunk.decode("utf-8", errors="replace")
        return html_to_text(text)
    except Exception:
        return ""


# ==================== 数据集加载 ====================

# 内置测试数据集（用于快速验证评估流水线）
_BUILTIN_DOCS: List[str] = [
    (
        "Machine Learning (ML) is a field of inquiry devoted to understanding "
        "and building methods that learn from data. ML algorithms build a model "
        "based on sample data, known as training data, to make predictions or "
        "decisions without being explicitly programmed. ML is a subfield of "
        "artificial intelligence. Deep learning is a subset of ML using neural "
        "networks with multiple layers."
    ),
    (
        "Python is a high-level, general-purpose programming language. Its design "
        "philosophy emphasizes code readability with indentation. Python is "
        "dynamically typed and garbage-collected. It supports multiple programming "
        "paradigms including structured, object-oriented and functional. Guido van "
        "Rossum began working on Python in the late 1980s."
    ),
    (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in "
        "Paris, France. It is named after the engineer Gustave Eiffel, whose company "
        "designed and built the tower from 1887 to 1889. Locally nicknamed La dame "
        "de fer, it was constructed as the centerpiece of the 1889 World's Fair."
    ),
    (
        "Quantum computing is a type of computation that harnesses the collective "
        "properties of quantum states such as superposition, interference, and "
        "entanglement to perform calculations. The basic unit of quantum information "
        "is the qubit. Quantum computers are believed to be able to solve certain "
        "problems faster than classical computers."
    ),
    (
        "The Amazon rainforest is a moist broadleaf tropical rainforest in the "
        "Amazon biome covering most of the Amazon basin of South America. The "
        "majority of the forest is contained within Brazil, with 60%, followed by "
        "Peru with 13%, Colombia with 10%. The Amazon represents over half of the "
        "planet's remaining rainforests."
    ),
    (
        "Kubernetes is an open-source container orchestration system for automating "
        "software deployment, scaling, and management. Originally designed by Google, "
        "it is now maintained by the Cloud Native Computing Foundation. It works "
        "with various container runtimes such as containerd and CRI-O."
    ),
    (
        "The Great Wall of China is a series of fortifications built across the "
        "historical northern borders of ancient Chinese states and Imperial China. "
        "Several walls were built from as early as the 7th century BC, with the "
        "most famous portions built by the Ming dynasty (1368-1644)."
    ),
    (
        "CRISPR (Clustered Regularly Interspaced Short Palindromic Repeats) is a "
        "family of DNA sequences found in the genomes of prokaryotic organisms. "
        "It is used in genetic engineering as a tool to modify genes by cutting DNA "
        "at specific locations. The CRISPR-Cas9 system won the 2020 Nobel Prize in "
        "Chemistry awarded to Jennifer Doudna and Emmanuelle Charpentier."
    ),
    (
        "Bitcoin is a decentralized digital currency created in 2009 by an unknown "
        "person or group using the name Satoshi Nakamoto. Transactions are verified "
        "by network nodes through cryptography and recorded in a public distributed "
        "ledger called a blockchain. Bitcoin has been criticized for its high "
        "electricity consumption."
    ),
    (
        "The Renaissance was a period in European history marking the transition "
        "from the Middle Ages to modernity covering the 15th and 16th centuries. "
        "It began in Italy and spread to the rest of Europe. Key figures include "
        "Leonardo da Vinci, Michelangelo, and Raphael. The movement emphasized "
        "humanism, art, science, and discovery."
    ),
]

_BUILTIN_QA: List[dict] = [
    {
        "question": "What is Machine Learning?",
        "doc_id": "doc_0",
        "answer": "ML is a field that builds methods learning from data to make predictions without explicit programming.",
    },
    {
        "question": "Who created the Python programming language?",
        "doc_id": "doc_1",
        "answer": "Guido van Rossum.",
    },
    {
        "question": "Who designed the Eiffel Tower?",
        "doc_id": "doc_2",
        "answer": "The company of Gustave Eiffel.",
    },
    {
        "question": "What is a qubit?",
        "doc_id": "doc_3",
        "answer": "The basic unit of quantum information.",
    },
    {
        "question": "How much of the Amazon rainforest is in Brazil?",
        "doc_id": "doc_4",
        "answer": "60%.",
    },
    {
        "question": "What is Kubernetes used for?",
        "doc_id": "doc_5",
        "answer": "Container orchestration, automating deployment, scaling, and management.",
    },
    {
        "question": "Which dynasty built the most famous parts of the Great Wall of China?",
        "doc_id": "doc_6",
        "answer": "The Ming dynasty.",
    },
    {
        "question": "Who won the 2020 Nobel Prize in Chemistry for CRISPR?",
        "doc_id": "doc_7",
        "answer": "Jennifer Doudna and Emmanuelle Charpentier.",
    },
    {
        "question": "Who created Bitcoin?",
        "doc_id": "doc_8",
        "answer": "An unknown person or group called Satoshi Nakamoto.",
    },
    {
        "question": "Where did the Renaissance begin?",
        "doc_id": "doc_9",
        "answer": "Italy.",
    },
    {
        "question": "What is deep learning?",
        "doc_id": "doc_0",
        "answer": "A subset of ML using neural networks with multiple layers.",
    },
    {
        "question": "When was the Eiffel Tower built?",
        "doc_id": "doc_2",
        "answer": "From 1887 to 1889.",
    },
]


def _load_builtin_dataset() -> Tuple[List[dict], Dict[str, str], List[dict]]:
    """加载内置测试数据集（全部文档入库）。"""
    logger.info("使用内置测试数据集（全部文档）")
    corpus = []
    for i, doc_text in enumerate(_BUILTIN_DOCS):
        corpus.append({"doc_id": f"doc_{i}", "text": doc_text})
    doc_map = {d["doc_id"]: d["text"] for d in corpus}

    samples = []
    for i, item in enumerate(_BUILTIN_QA):
        samples.append({
            "qid": f"builtin_{i}",
            "question": item["question"],
            "doc_id": item["doc_id"],
            "ground_truth": item["answer"],
            "html_hash": 0,
        })

    logger.info(f"内置数据: {len(samples)} 条样本, {len(corpus)} 篇文档")
    return corpus, doc_map, samples


def load_nq_dataset(
    data_path: str = "",
) -> Tuple[List[dict], Dict[str, str], List[dict]]:
    """加载 Natural Questions 数据集（全部样本，用于构建语料库）。

    支持两种模式：
        1. 本地 parquet 文件（--data_path dir/）
        2. HuggingFace 在线加载（需要网络）

    Returns:
        corpus: [{"doc_id": str, "text": str}, ...]   全部去重文档
        doc_map: {doc_id: html_text}                   原始文本
        samples: [{"qid": str, "question": str, "doc_id": str, "ground_truth": str}, ...]
    """
    from datasets import load_dataset

    if data_path:
        import glob
        parquet_files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
        if not parquet_files:
            raise FileNotFoundError(f"未找到 parquet 文件: {data_path}")
        logger.info(f"从本地加载 {len(parquet_files)} 个 parquet 文件: {data_path}")
        ds = load_dataset("parquet", data_files=parquet_files, split="train")
        samples, doc_index = _parse_nq_samples(ds)
        return _build_corpus_from_index(doc_index, samples)

    # 在线加载模式
    dataset_ids = [
        "natural_questions",
        "google-research-datasets/natural_questions",
    ]
    hf_endpoint = os.environ.get("HF_ENDPOINT", "")

    ds = None
    last_error = None
    for dsid in dataset_ids:
        try:
            logger.info(f"尝试加载: {dsid} (endpoint={hf_endpoint or '默认'}) ...")
            ds = load_dataset(dsid, split="train", streaming=True)
            logger.info(f"成功加载: {dsid}")
            break
        except Exception as e:
            last_error = e
            logger.warning(f"加载 {dsid} 失败: {e}")

    if ds is None:
        raise RuntimeError(
            f"无法加载 Natural Questions 数据集。\n"
            f"最后错误: {last_error}\n"
            f"提示: 国内用户需设置 HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0"
        )

    # 流式模式下读取所有可用样本
    samples, doc_index = _parse_nq_samples_iter(ds, show_progress=True)
    return _build_corpus_from_index(doc_index, samples)


def _parse_nq_samples(ds) -> Tuple[List[dict], Dict[int, dict]]:
    """解析非流式 HF Dataset 的 NQ 样本。"""
    samples: List[dict] = []
    doc_index: Dict[int, dict] = {}
    for i in tqdm(range(len(ds)), desc="解析 NQ 样本"):
        if i >= len(ds):
            break
        _parse_one_sample(ds, i, i, samples, doc_index)
    logger.info(f"NQ 数据解析完成: {len(samples)} 条样本, {len(doc_index)} 篇文档")
    return samples, doc_index


def _parse_nq_samples_iter(ds, show_progress: bool = True) -> Tuple[List[dict], Dict[int, dict]]:
    """解析流式 IterableDataset 的 NQ 样本。"""
    samples: List[dict] = []
    doc_index: Dict[int, dict] = {}
    fetch_errors = 0
    max_fetch_errors = 5
    it = tqdm(ds, desc="解析 NQ 样本") if show_progress else ds
    for i, row in enumerate(it):
        try:
            _parse_one_sample(ds, i, i, samples, doc_index, row=row)
        except Exception as e:
            fetch_errors += 1
            logger.warning(f"样本 {i} 解析失败: {e}")
            if fetch_errors >= max_fetch_errors:
                logger.warning(f"连续 {fetch_errors} 次失败，停止加载")
                break
    logger.info(f"NQ 数据解析完成: {len(samples)} 条样本, {len(doc_index)} 篇文档")
    return samples, doc_index


def _parse_one_sample(
    ds, idx: int, global_idx: int,
    samples: List[dict], doc_index: Dict[int, dict],
    row: Optional[dict] = None,
) -> None:
    """解析单个 NQ 样本并添加到列表中。"""
    if row is None:
        row = ds[idx]
    doc_info = row.get("document", {})
    if isinstance(doc_info, dict):
        html_bytes = doc_info.get("html", b"")
    else:
        html_bytes = b""
    if isinstance(html_bytes, str):
        html_bytes = html_bytes.encode("utf-8")
    html_text = html_bytes.decode("utf-8", errors="replace") if html_bytes else ""
    html_hash = hash(html_text)
    if html_hash not in doc_index:
        doc_id = f"nqdoc_{len(doc_index):06d}"
        doc_index[html_hash] = {"doc_id": doc_id, "html_bytes": html_bytes}
    doc_id = doc_index[html_hash]["doc_id"]
    question_info = row.get("question", {})
    question = ""
    if isinstance(question_info, dict):
        question = question_info.get("text", "")
    if not question:
        return
    annotations = row.get("annotations") or row.get("annotation") or []
    ground_truth = ""
    if isinstance(annotations, list) and len(annotations) > 0:
        ann = annotations[0]
        if isinstance(ann, dict):
            la = ann.get("long_answer", {})
            if isinstance(la, dict):
                start_b = la.get("start_byte", -1)
                end_b = la.get("end_byte", -1)
                if start_b >= 0 and end_b > start_b:
                    ground_truth = extract_long_answer(html_bytes, start_b, end_b)
    samples.append({
        "qid": f"nq_{global_idx}",
        "question": question,
        "doc_id": doc_id,
        "ground_truth": ground_truth,
        "html_hash": html_hash,
    })


def _build_corpus_from_index(
    doc_index: Dict[int, dict], samples: List[dict],
) -> Tuple[List[dict], Dict[str, str], List[dict]]:
    """从 doc_index 构建 corpus 和 doc_map。"""
    corpus = []
    doc_map = {}
    for hh, info in doc_index.items():
        text = html_to_text(info["html_bytes"].decode("utf-8", errors="replace"))
        if text:
            corpus.append({"doc_id": info["doc_id"], "text": text})
            doc_map[info["doc_id"]] = info["html_bytes"].decode("utf-8", errors="replace")
    logger.info(f"语料库构建完成: {len(corpus)} 篇文档")
    return corpus, doc_map, samples


def _hf_network_ok() -> bool:
    """检查 HuggingFace 网络连接是否稳定。镜像用户自动跳过 shuffle。"""
    return not os.environ.get("HF_ENDPOINT", "")


# ==================== Milvus 评估 Collection ====================

def setup_eval_collection(collection_name: str, drop_existing: bool = False):
    """创建独立的评估用 Milvus collection。

    Returns:
        store: langchain_milvus.Milvus 实例
        existing_count: 已存在的实体数（0 表示空集合）
    """
    from langchain_milvus import Milvus

    milvus_manager.connect()

    existing_count = 0
    if utility.has_collection(collection_name):
        from pymilvus import Collection as PymilvusCollection
        try:
            col = PymilvusCollection(collection_name)
            col.load()
            existing_count = col.num_entities
            col.release()
        except Exception:
            existing_count = 0

    if drop_existing and utility.has_collection(collection_name):
        logger.info(f"删除旧 collection: {collection_name}")
        from pymilvus import Collection as PymilvusCollection
        col = PymilvusCollection(collection_name)
        col.release()
        utility.drop_collection(collection_name)
        existing_count = 0

    connection_args = {"host": config.milvus_host, "port": config.milvus_port}
    store = Milvus(
        embedding_function=vector_embedding_service,
        collection_name=collection_name,
        connection_args=connection_args,
        auto_id=False,
        drop_old=drop_existing,
        text_field="content",
        vector_field="vector",
        primary_field="id",
        metadata_field="metadata",
    )
    logger.info(
        f"评估 collection '{collection_name}' 就绪"
        f"{f' (已有 {existing_count} 个实体)' if existing_count else ''}"
    )
    return store, existing_count


# ==================== 分块与索引 ====================

def build_corpus_index(
    corpus: List[dict],
    store,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int = 10,
    concurrency: int = 8,
) -> int:
    """将 corpus 分块并并发插入 Milvus。

    先对所有文档分块（CPU 密集型），再使用线程池并发调用 embedding API，
    以突破 DashScope 单请求串行等待的瓶颈。
    """
    # ---- 第一步：分块（CPU 密集，单线程即可） ----
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    all_batches: List[Tuple[List[Document], List[str]]] = []
    current_docs: List[Document] = []
    current_ids: List[str] = []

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
        for chunk in chunks:
            current_docs.append(chunk)
            current_ids.append(str(uuid.uuid4()))
            if len(current_docs) >= batch_size:
                all_batches.append((list(current_docs), list(current_ids)))
                current_docs.clear()
                current_ids.clear()
    if current_docs:
        all_batches.append((list(current_docs), list(current_ids)))

    logger.info(
        f"分块完成: {len(corpus)} 篇文档 → "
        f"{sum(len(b[0]) for b in all_batches)} 个片段 "
        f"({len(all_batches)} 个批次, 并发 {concurrency})"
    )

    # ---- 第二步：并发调用 embedding + insert ----
    from concurrent.futures import ThreadPoolExecutor, as_completed

    total_chunks = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(_insert_batch, store, docs, ids): i
            for i, (docs, ids) in enumerate(all_batches)
        }
        pbar = tqdm(total=len(futures), desc="嵌入+索引")
        for future in as_completed(futures):
            try:
                n = future.result()
                total_chunks += n
            except Exception as e:
                failed += 1
                logger.warning(f"批次 {futures[future]} 失败: {e}")
            pbar.update(1)
        pbar.close()

    if failed:
        logger.warning(f"{failed}/{len(all_batches)} 个批次失败")

    from pymilvus import Collection
    col = Collection(store.collection_name)
    col.flush()
    logger.info(f"索引完成: {total_chunks} 个片段")
    return total_chunks


def _insert_batch(store, docs: List[Document], ids: List[str]) -> int:
    """插入一个批次到 Milvus（供线程池调用）。"""
    store.add_documents(docs, ids=ids)
    return len(docs)


# ==================== 检索 ====================

def search_queries(store, samples: List[dict], top_k: int) -> List[dict]:
    """对每条样本的 question 执行检索。"""
    results = []
    for sample in tqdm(samples, desc="检索"):
        question = sample["question"]
        try:
            hits = store.similarity_search_with_score(question, k=top_k)
        except Exception as e:
            logger.warning(f"检索失败 qid={sample['qid']}: {e}")
            hits = []

        entry = {
            "qid": sample["qid"],
            "question": question,
            "doc_id": sample["doc_id"],
            "hits": [],
        }
        for doc, score in hits:
            entry["hits"].append({
                "doc_id": doc.metadata.get("source", ""),
                "score": float(score),
                "content": doc.page_content,
            })
        results.append(entry)
    return results


# ==================== 答案生成 ====================

def generate_answers(
    samples: List[dict],
    search_results: List[dict],
    model: str,
    skip: bool = False,
) -> List[dict]:
    """对每条样本生成答案。"""
    if skip:
        logger.info("跳过答案生成")
        return []

    qid_to_contexts: Dict[str, List[str]] = {}
    for r in search_results:
        qid_to_contexts[r["qid"]] = [h["content"] for h in r["hits"]]

    results = []
    for sample in tqdm(samples, desc="生成答案"):
        qid = sample["qid"]
        question = sample["question"]
        contexts = qid_to_contexts.get(qid, [])
        try:
            answer = rag_agent_service.generate_from_context(
                question, contexts, model=model,
            )
        except Exception as e:
            logger.warning(f"生成失败 qid={qid}: {e}")
            answer = ""
        results.append({
            "qid": qid,
            "answer": answer,
            "contexts": contexts,
        })
    return results


# ==================== 检索指标计算 ====================

def compute_retrieval_metrics(
    search_results: List[dict],
    k_values: List[int],
) -> dict:
    """计算 Hit Rate@K 和 MRR。"""
    buckets: Dict[str, list] = {f"hit_rate@{k}": [] for k in k_values}
    buckets["mrr"] = []

    for result in search_results:
        target_doc_id = result["doc_id"]
        retrieved_ids = [h["doc_id"] for h in result["hits"]]

        relevance = [1 if did == target_doc_id else 0 for did in retrieved_ids]

        for k in k_values:
            hit = 1 if any(relevance[:k]) else 0
            buckets[f"hit_rate@{k}"].append(hit)

        first_rank = next(
            (rank for rank, rel in enumerate(relevance, 1) if rel == 1),
            None,
        )
        buckets["mrr"].append(1.0 / first_rank if first_rank else 0.0)

    summary = {}
    for name, values in buckets.items():
        if values:
            arr = np.array(values, dtype=float)
            summary[name] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std()), 4),
                "count": len(values),
            }
    return summary


# ==================== Ragas 生成指标 ====================

def compute_ragas_metrics(
    gen_results: List[dict],
    questions_map: Dict[str, str],
    ground_truth_map: Dict[str, str],
    judge_model: str,
    max_context_chars: int,
) -> dict:
    """使用 Ragas 计算 Faithfulness 和 Answer Relevancy。"""
    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import Faithfulness, AnswerRelevancy

    questions, contexts_list, answers, gts = [], [], [], []
    for r in gen_results:
        qid = r["qid"]
        question = questions_map.get(qid, "")
        if not question:
            continue
        ctx = (
            [c[:max_context_chars] for c in r["contexts"]]
            if max_context_chars > 0
            else r["contexts"]
        )
        questions.append(question)
        contexts_list.append(ctx)
        answers.append(r["answer"])
        gts.append(ground_truth_map.get(qid, ""))

    if not questions:
        logger.warning("无有效生成结果，跳过 Ragas 评估")
        return {}

    eval_ds = Dataset.from_dict({
        "question": questions,
        "contexts": contexts_list,
        "answer": answers,
        "ground_truth": gts,
    })

    _llm_api_key = config.llm_api_key or config.dashscope_api_key
    _llm_base_url = config.llm_base_url or DASHSCOPE_BASE_URL
    llm = ChatOpenAI(
        model=judge_model,
        api_key=_llm_api_key,
        base_url=_llm_base_url,
        temperature=0,
        timeout=900,
        max_retries=2,
    )

    from app.services.vector_embedding_service import DashScopeEmbeddings
    _emb_api_key = config.embedding_api_key or config.dashscope_api_key
    embeddings = DashScopeEmbeddings(
        api_key=_emb_api_key,
        model=config.embedding_model,
        base_url=config.embedding_base_url,
        dimensions=1024,
    )

    result = ragas_evaluate(
        dataset=eval_ds,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=llm,
        embeddings=embeddings,
    )

    df = result.to_pandas()
    summary = {}
    for col in df.columns:
        if col in ("question", "contexts", "answer", "ground_truth"):
            continue
        series = df[col].dropna()
        if len(series) == 0:
            continue
        try:
            series = series.astype(float)
        except (ValueError, TypeError):
            continue
        summary[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "count": int(len(series)),
        }
    return summary


# ==================== 报告生成 ====================

def save_reports(
    retrieval: dict,
    ragas: dict,
    config_info: dict,
    output_dir: Path,
    error_samples: List[dict],
) -> Tuple[Path, Path]:
    """保存 JSON 和 Markdown 报告。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = config_info.get("tag", "")
    tag_suffix = f"_{tag}" if tag else ""
    base = f"nq_eval_{ts}{tag_suffix}"

    # JSON
    json_path = output_dir / f"{base}.json"
    full_report = {
        "generated_at": datetime.now().isoformat(),
        "config": config_info,
        "retrieval_metrics": retrieval,
        "ragas_metrics": ragas,
        "errors": error_samples,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2, default=str)

    # Markdown
    md_path = output_dir / f"{base}.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    k_vals = config_info.get("k_values", [])

    lines = [
        "# Natural Questions RAG 评估报告",
        "",
        f"**生成时间**: {now}",
        f"**标签**: `{tag}`" if tag else "",
        "",
        "## 配置参数",
        "",
        "| 参数 | 值 |",
        "|------|-----|",
        f"| 数据集 | {config_info.get('dataset_display', config_info.get('dataset', '-'))} |",
        f"| 样本数 | {config_info.get('limit', '-')} |",
        f"| 分片大小 | {config_info.get('chunk_size', '-')} |",
        f"| 分片重叠 | {config_info.get('chunk_overlap', '-')} |",
        f"| 检索 top_k | {config_info.get('top_k', '-')} |",
        f"| 指标 K 值 | {k_vals} |",
        f"| 生成模型 | {config_info.get('generate_model', '-')} |",
        f"| 评判模型 | {config_info.get('judge_model', '-')} |",
        f"| Context 截断 | {config_info.get('max_context_chars', '-')} |",
        f"| Collection | {config_info.get('collection_name', '-')} |",
        "",
        "## 检索指标",
        "",
        "| 指标 | 均值 | 标准差 |",
        "|------|------|--------|",
    ]
    for name, vals in retrieval.items():
        lines.append(
            f"| {name} | {vals.get('mean', 0):.4f} | {vals.get('std', 0):.4f} |"
        )

    lines.extend([
        "",
        "## 生成指标 (Ragas)",
        "",
        "| 指标 | 均值 | 标准差 |",
        "|------|------|--------|",
    ])
    if ragas:
        for name, vals in ragas.items():
            cn = _METRIC_CN.get(name, name)
            lines.append(
                f"| {cn} | {vals.get('mean', 0):.4f} | {vals.get('std', 0):.4f} |"
            )
    else:
        lines.append("| (无有效指标) | - | - |")

    if error_samples:
        lines.extend([
            "",
            "## 错误样本",
            "",
            f"共 {len(error_samples)} 条错误，前 5 条如下：",
            "",
        ])
        for err in error_samples[:5]:
            lines.append(
                f"- **[{err.get('index', '-')}]** "
                f"{err.get('question', '')[:80]}... — `{err.get('error', '')}`"
            )

    lines.extend([
        "",
        "---",
        "",
        "*由 `tests/evaluate_nq.py` 自动生成*",
    ])

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"报告已保存: {json_path}  {md_path}")
    return json_path, md_path


def print_summary(retrieval: dict, ragas: dict, config_info: dict) -> None:
    """打印终端汇总。"""
    dataset_display = config_info.get("dataset_display", config_info.get("dataset", ""))
    print()
    print("=" * 62)
    print(f"  {dataset_display} RAG 评估报告")
    print("=" * 62)
    print(f"  样本数:  {config_info.get('limit', '-')}")
    print(f"  top_k:   {config_info.get('top_k', '-')}")
    print(f"  分片:    {config_info.get('chunk_size', '-')}/"
          f"{config_info.get('chunk_overlap', '-')}")
    print("-" * 62)
    print("  [检索指标]")
    for name, vals in retrieval.items():
        print(f"    {name:<16s} {vals.get('mean', 0):.4f} ± {vals.get('std', 0):.4f}")
    if ragas:
        print("  [生成指标 (Ragas)]")
        for name, vals in ragas.items():
            cn = _METRIC_CN.get(name, name)
            print(f"    {cn:<24s} {vals.get('mean', 0):.4f} ± {vals.get('std', 0):.4f}")
    print("-" * 62)
    if config_info.get("tag"):
        print(f"  标签: {config_info['tag']}")
    print()


# ==================== CLI 参数解析 ====================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Natural Questions RAG 评估脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 快速测试（50 条样本）
  python tests/evaluate_nq.py --limit 50

  # 完整评估，强制重建索引，自定义分块
  python tests/evaluate_nq.py --rebuild --chunk_size 1024 --chunk_overlap 100 --top_k 3

  # 仅评估检索（跳过生成和 Ragas）
  python tests/evaluate_nq.py --limit 100 --skip_generate

  # 自定义指标 K 值
  python tests/evaluate_nq.py --eval_k_list 1,3,5,10
        """,
    )
    # 数据集
    p.add_argument("--limit", type=int, default=0,
                   help="评估查询样本数（从语料库中随机采样，默认 100）")
    p.add_argument("--corpus_limit", type=int, default=0,
                   help="语料库文档数上限（0=全部加载，默认 0）")
    p.add_argument("--dataset", type=str, default="",
                   help="数据集: builtin / natural_questions (默认 natural_questions)")
    p.add_argument("--data_path", type=str, default="",
                   help="本地 parquet 目录路径（绕过 HF 下载，如 data/nq_parquet/）")
    p.add_argument("--tag", type=str, default="",
                   help="报告标签")

    # 索引
    p.add_argument("--rebuild", action="store_true",
                   help="强制重建 Milvus collection（删除旧数据）")
    p.add_argument("--chunk_size", type=int, default=0,
                   help="分块大小（默认 512）")
    p.add_argument("--chunk_overlap", type=int, default=0,
                   help="分块重叠（默认 50）")
    p.add_argument("--collection_name", type=str, default="",
                   help="Milvus collection 名称（默认 eval_nq）")

    # 检索
    p.add_argument("--top_k", type=int, default=0,
                   help="检索返回的块数（默认 5）")
    p.add_argument("--concurrency", type=int, default=8,
                   help="嵌入 API 并发数（默认 8）")
    p.add_argument("--eval_k_list", type=str, default="",
                   help="Hit Rate 的 K 值，逗号分隔（如 1,3,5）")

    # 生成
    p.add_argument("--generate_model", type=str, default="",
                   help="答案生成 LLM 模型（默认 qwen-max）")
    p.add_argument("--skip_generate", action="store_true",
                   help="跳过答案生成阶段")

    # Ragas
    p.add_argument("--judge_model", type=str, default="",
                   help="Ragas 评判 LLM 模型（默认 qwen-turbo-latest）")
    p.add_argument("--max_context_chars", type=int, default=0,
                   help="Ragas 评估时 context 截断长度（默认 400，0=不截断）")
    p.add_argument("--skip_ragas", action="store_true",
                   help="跳过 Ragas 生成评估")

    # 报告
    p.add_argument("--report_dir", type=str, default="",
                   help="报告输出目录（默认 docs/benchmarks）")

    return p.parse_args()


# ==================== 主入口 ====================

def main() -> None:
    args = parse_args()

    # 合并配置（CLI > .env > 默认值）
    tag = args.tag or eval_config.eval_report_tag
    limit = args.limit or eval_config.eval_limit
    corpus_limit = args.corpus_limit or 0
    dataset_name = args.dataset or eval_config.eval_dataset or "natural_questions"
    data_path = args.data_path or ""
    chunk_size = args.chunk_size or eval_config.eval_chunk_size
    chunk_overlap = args.chunk_overlap or eval_config.eval_chunk_overlap
    top_k = args.top_k or eval_config.eval_top_k
    k_str = args.eval_k_list or eval_config.eval_metrics_k
    k_values = [int(x.strip()) for x in k_str.split(",") if x.strip()]
    collection_name = args.collection_name or eval_config.eval_collection_name
    generate_model = args.generate_model or eval_config.eval_generate_model
    judge_model = args.judge_model or eval_config.eval_judge_model
    max_context_chars = args.max_context_chars or eval_config.eval_max_context_chars
    report_dir = Path(args.report_dir or eval_config.eval_report_dir or REPORT_DIR)

    if not k_values:
        k_values = [1, 3, 5]

    logger.info("=" * 62)
    logger.info("  Natural Questions RAG 评估开始")
    logger.info(f"  数据集:      {dataset_name}")
    logger.info(f"  语料库上限:  {corpus_limit if corpus_limit else '全部'}")
    logger.info(f"  查询样本数:  {limit}")
    if data_path:
        logger.info(f"  本地路径:    {data_path}")
    logger.info(f"  分片:        {chunk_size}/{chunk_overlap}")
    logger.info(f"  top_k:       {top_k}")
    logger.info(f"  指标 K 值:   {k_values}")
    logger.info(f"  Collection:  {collection_name}")
    logger.info(f"  生成模型:    {generate_model}")
    logger.info(f"  评判模型:    {judge_model}")
    logger.info("=" * 62)

    # ---- 1. 加载全部数据（语料库 + 所有样本） ----
    try:
        if dataset_name == "builtin":
            corpus, doc_map, all_samples = _load_builtin_dataset()
        else:
            corpus, doc_map, all_samples = load_nq_dataset(data_path=data_path)
    except Exception as e:
        logger.error(f"数据集加载失败: {e}")
        if dataset_name != "builtin":
            logger.info("提示: 可改用内置测试集快速验证 — python tests/evaluate_nq.py --dataset builtin")
        sys.exit(1)

    logger.info(f"全部数据: {len(corpus)} 篇文档, {len(all_samples)} 条样本")

    # ---- 1b. 限制语料库大小 ----
    if corpus_limit and len(corpus) > corpus_limit:
        import random
        random.seed(42)
        selected_docs = set(random.sample([d["doc_id"] for d in corpus], corpus_limit))
        corpus = [d for d in corpus if d["doc_id"] in selected_docs]
        doc_map = {k: v for k, v in doc_map.items() if k in selected_docs}
        logger.info(f"语料库限制为 {len(corpus)} 篇文档")

    # ---- 1c. 筛选可用的查询样本（只选语料库中存在的文档） ----
    all_doc_ids = {d["doc_id"] for d in corpus}
    valid_samples = [s for s in all_samples if s["doc_id"] in all_doc_ids]
    logger.info(f"可用查询样本: {len(valid_samples)} 条（对应语料库中存在的文档）")

    # ---- 1d. 随机采样查询样本 ----
    if limit and len(valid_samples) > limit:
        import random
        random.seed(42)
        samples = random.sample(valid_samples, limit)
    else:
        samples = valid_samples
    logger.info(f"评估查询样本: {len(samples)} 条")

    if not samples:
        logger.error("未筛选出可用的查询样本，退出")
        sys.exit(1)

    # ---- 2. 构建 Milvus 索引（增量：已有实体则跳过） ----
    try:
        store, existing_count = setup_eval_collection(collection_name, drop_existing=args.rebuild)
    except Exception as e:
        logger.error(f"Milvus collection 初始化失败: {e}")
        sys.exit(1)

    if existing_count == 0:
        try:
            build_corpus_index(corpus, store, chunk_size, chunk_overlap,
                               concurrency=args.concurrency)
        except Exception as e:
            logger.error(f"索引构建失败: {e}")
            sys.exit(1)
    else:
        logger.info(f"使用缓存索引（{existing_count} 个已存在的实体），跳过重新嵌入")

    # ---- 3. 检索 ----
    search_results = search_queries(store, samples, top_k)

    # ---- 4. 生成答案 ----
    gen_results = generate_answers(
        samples, search_results, generate_model, skip=args.skip_generate,
    )

    # ---- 5. 检索指标 ----
    retrieval_metrics = compute_retrieval_metrics(search_results, k_values)
    logger.info(f"检索指标计算完成: {list(retrieval_metrics.keys())}")

    # ---- 6. Ragas 生成指标 ----
    ragas_metrics: dict = {}
    if not args.skip_ragas and gen_results and not args.skip_generate:
        logger.info("正在运行 Ragas 评估（请耐心等待）...")
        questions_map = {s["qid"]: s["question"] for s in samples}
        ground_truth_map = {s["qid"]: s["ground_truth"] for s in samples}
        try:
            ragas_metrics = compute_ragas_metrics(
                gen_results, questions_map, ground_truth_map,
                judge_model, max_context_chars,
            )
        except Exception as e:
            logger.error(f"Ragas 评估失败: {e}")
    elif args.skip_generate:
        logger.info("已跳过生成阶段，无 Ragas 评估")
    elif args.skip_ragas:
        logger.info("已跳过 Ragas 评估")

    # ---- 7. 错误收集 ----
    error_samples = []
    for r in gen_results:
        if not r.get("answer"):
            sample = next((s for s in samples if s["qid"] == r["qid"]), None)
            error_samples.append({
                "index": r["qid"],
                "question": sample["question"] if sample else "",
                "error": "生成答案为空",
            })

    # ---- 8. 报告输出 ----
    dataset_display = "内置测试集" if dataset_name == "builtin" else "Natural Questions (原始版)"

    config_info = {
        "tag": tag,
        "dataset": dataset_name,
        "dataset_display": dataset_display,
        "limit": len(samples),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "k_values": k_values,
        "collection_name": collection_name,
        "generate_model": generate_model,
        "judge_model": judge_model,
        "max_context_chars": max_context_chars,
    }

    save_reports(retrieval_metrics, ragas_metrics, config_info, report_dir, error_samples)
    print_summary(retrieval_metrics, ragas_metrics, config_info)

    # 清理
    try:
        store.col.release()
    except Exception:
        pass
    logger.info("Milvus 评估 collection 已释放")
    logger.info("评估完成")


if __name__ == "__main__":
    main()
