# RAG 模块设计文档

## 概述

RAG（Retrieval-Augmented Generation）模块是本项目的核心检索增强生成引擎。它从知识库中检索相关文档片段，将检索结果作为上下文注入 LLM Prompt，生成更准确、更可靠的回答。

## 架构

```
用户查询
    │
    ├──► BM25 关键词检索 (jieba + rank_bm25)
    │     └── 基于词频的精确匹配，擅长专有名词和罕见词
    │
    ├──► 向量语义检索 (Milvus + Embedding Model)
    │     └── 基于语义相似度，擅长理解意图和同义词
    │
    ▼
RRF 融合 (Reciprocal Rank Fusion, k=60)
    └── 合并两路结果的排名，推出综合排序
        │
        ├──► [可选] Cross-Encoder 重排序
        │      └── BAAI/bge-reranker-base 精排
        │
        ▼
Top-K 文档片段 → 拼接 Prompt → LLM 生成答案
```

## 检索模式

| 模式 | `retrieval_mode` | 特点 |
|------|-----------------|------|
| 纯向量 | `vector` | 仅 Milvus 语义检索 |
| 纯 BM25 | `bm25` | 仅关键词精配 |
| 混合 | `hybrid` | RRF 融合两者，取长补短 |

## 配置参数

所有参数通过 `.env` 或 `config.py` 配置：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `retrieval_mode` | `hybrid` | 检索模式：vector / bm25 / hybrid |
| `rrf_k` | 60 | RRF 融合常数 k |
| `bm25_enabled` | True | 是否启用 BM25 索引 |
| `rerank_enabled` | True | 是否启用重排序 |
| `rerank_model` | `BAAI/bge-reranker-base` | 重排序模型 |
| `rerank_top_k` | 5 | 重排序后保留数量 |
| `rag_top_k` | 3 | 最终返回给 LLM 的片段数 |

## 模块文件

| 文件 | 职责 |
|------|------|
| `app/services/bm25_retriever.py` | BM25 检索（jieba 分词） |
| `app/services/vector_search_service.py` | Milvus 向量检索 |
| `app/services/hybrid_search_service.py` | RRF 融合 + 模式切换 |
| `app/services/reranker_service.py` | Cross-Encoder 重排序 |
| `app/services/rag_agent_service.py` | LLM 生成（调用检索 + 生成） |
| `app/services/vector_embedding_service.py` | 嵌入服务（API / 本地） |

## BM25 检索器

- **库**: `rank_bm25` (BM25Okapi)
- **分词**: `jieba.lcut()` 中文分词
- **索引**: 对每个分块的 page_content 分词 → 构建 BM25Okapi 倒排索引
- **搜索**: query 分词 → 计算 BM25 分数 → 返回 top_k

## RRF 融合公式

```
RRF(d) = Σ 1 / (k + rank_i(d))
```

其中 k=60（经典取值），rank_i(d) 是文档 d 在第 i 个检索结果中的排名。

- 若文档只出现在向量检索中：`score = 1/(60 + vec_rank)`
- 若文档只出现在 BM25 中：`score = 1/(60 + bm25_rank)`
- 若出现在两者中：score 合并加和

## 重排序

使用 BAAI/bge-reranker-base（Cross-Encoder）对混合检索结果精排：
- Cross-Encoder 同时接收 (query, chunk) 对，输出相关性分数
- 比 Embedding 模型（Bi-Encoder）更精确，因为能交叉编码 query 和 doc
- 缺点是速度较慢（CPU 推理约 8-20 秒/条），仅用于少量候选（top 10-20）

## 评估

使用 `tests/evaluate_search_strategies.py` 对比不同检索策略的效果：

```bash
# 首次运行
python tests/evaluate_search_strategies.py --limit 20 --rebuild

# 后续运行（复用索引）
python tests/evaluate_search_strategies.py --limit 30
```
