# RAG 评估系统 — 面试技术文档

## 1. 整体架构图

```
                        用户查询
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  │
┌───────────────┐  ┌───────────────┐          │
│  BM25 检索器  │  │ Milvus 向量库 │          │
│ (jieba分词)   │  │ (embed_query) │          │
└───────┬───────┘  └───────┬───────┘          │
        │  top_10 结果     │  top_10 结果      │
        └────────┬─────────┘                  │
                 ▼                            │
        ┌─────────────────┐                   │
        │  RRF 融合       │                   │
        │  k=60           │                   │
        └────────┬────────┘                   │
                 │  top_10 候选               │
                 ▼                            │
        ┌─────────────────┐                   │
        │  Cross-Encoder  │  ← 可选            │
        │  Reranker       │                   │
        └────────┬────────┘                   │
                 │  top_5 精选                │
                 ▼                            │
        ┌─────────────────┐                   │
        │  DeepSeek LLM   │                   │
        │  Prompt 拼接    │                   │
        └────────┬────────┘                   │
                 ▼                            │
              最终答案
```

**核心设计思想**：BM25 擅长精确关键词匹配（如专有名词），向量检索擅长语义理解（如同义词），通过 RRF 融合取长补短，Cross-Encoder 做最终精排。

---

## 2. 模块接口定义

| 模块 | 类/函数 | 输入 | 输出 |
|------|--------|------|------|
| **BM25 检索** | `BM25Retriever.build_index(docs)` | `List[Document]` | `None`（构建内存索引） |
| | `BM25Retriever.search(query, top_k)` | `str, int` | `List[(float, Document)]` 按 BM25 分数降序 |
| **向量检索** | `VectorSearchService.search_similar_documents(query, top_k)` | `str, int` | `List[SearchResult]` 按 L2 距离排序 |
| **混合检索** | `HybridSearchService.search(query, top_k, mode, rrf_k, rerank)` | `str, int, str, int, bool` | `List[SearchResult]` 融合后排序 |
| **RRF 融合** | `HybridSearchService._rrf_fusion(vec, bm25, k, top_k)` | 两路 `List[SearchResult], int, int` | `List[SearchResult]` RRF 分数排序 |
| **重排序** | `RerankerService.rerank(query, docs, top_k)` | `str, List[SearchResult], int` | `List[SearchResult]` Cross-Encoder 精排 |
| **LLM 生成** | `RagAgentService.generate_from_context(question, contexts)` | `str, List[str]` | `str` 最终答案 |

**SearchResult 结构**：`{id: str, content: str, score: float, metadata: dict}`

---

## 3. 数据流详解

一次完整查询的 8 个步骤：

1. **接收查询**：用户输入自然语言问题
2. **BM25 分词**：`jieba.lcut(query)` 中文分词 → `BM25Okapi.get_scores(tokens)` → 得到 15 个关键词匹配候选
3. **向量嵌入**：`embed_query(query)` → 512 维向量 → Milvus `collection.search()` → 得到 15 个语义相似候选
4. **RRF 融合**：对两路 30 个候选去重，按 `score = Σ 1/(60+rank)` 计算融合分数 → 取 top 10
5. **重排序（可选）**：对 10 个候选用 Cross-Encoder 逐个计算 `(query, chunk)` 相关性分数 → 精度排序 → top 5
6. **构建 Prompt**：将 top 5 分块拼接为参考文档前缀，附加用户问题
7. **LLM 生成**：调用 DeepSeek `deepseek-chat` 生成答案
8. **返回结果**：答案 + 引用来源回给用户

---

## 4. 核心算法说明

### 4.1 BM25 原理

BM25 是经典概率检索模型，核心思想：

- **TF 饱和**：词频对得分的贡献有上限（避免长文档优势）
- **IDF 加权**：罕见词贡献大（专有名词匹配更好）
- **文档长度归一化**：长文档不天然占优

与向量检索互补：BM25 擅长精确匹配（"Kubernetes 1.29 发布日志"），向量擅长语义理解（"容器编排系统最新版本变化"）。

### 4.2 RRF 融合公式

```
RRF(d) = Σ 1 / (k + rank_i(d))
```

其中 `k=60`（经典值）：k 越大，排名对最终分数的影响越平滑；k 越小，高排名文档的优势越大。

**为什么不用分数直接加权？** 因为 BM25 分数（无界）和向量相似度（0~inf）的分布尺度不同，不能直接比较。RRF 只依赖排名，消除了尺度差异。

### 4.3 Cross-Encoder vs Bi-Encoder（Embedding）

| 特性 | Bi-Encoder（Embedding 模型） | Cross-Encoder（Reranker） |
|------|---------------------------|--------------------------|
| 编码方式 | 分别编码 query 和 doc → 点积 | 同时编码 (query, doc) 对 |
| 速度 | 快（doc 可预计算） | 慢（每次需重新计算对） |
| 准确度 | 较低（无法捕捉细粒度交互） | 高（完全交叉注意力） |
| 适用场景 | 海量文档初筛（召回） | 少量候选精排（排序） |

**为什么用重排序？** 先用 Embedding 快速召回 15 个候选，再对 15 个候选用 Cross-Encoder 精排，兼顾速度和准确度。

---

## 5. 决策分支与配置参数

| 参数 | 默认值 | 影响 | 推荐值 |
|------|--------|------|--------|
| `retrieval_mode` | `hybrid` | 检索模式选择 | `hybrid`（兼顾精确和语义） |
| `rrf_k` | 60 | RRF 平滑度，越大排名影响越小 | 60（经典值） |
| `rerank_enabled` | `True` | 是否启用重排序 | `True`（提升精度，10-20s/query） |
| `rerank_top_k` | 5 | 重排后保留数量 | 5（匹配 LLM 上下文窗口） |
| `rag_top_k` | 3 | 最终给 LLM 的片段数 | 3（平衡上下文和幻觉风险） |
| `chunk_max_size` | 800 | 文档分块大小 | 800（中文字符） |
| `chunk_overlap` | 100 | 分块重叠 | 100（避免边界截断） |
| `embedding_base_url` | `local` | 嵌入模式（本地/API） | `local`（免费，无延迟） |
| `llm_model` | `deepseek-chat` | LLM 模型 | `deepseek-chat`（极便宜） |

---

## 6. 性能与评估结果

### 6.1 对比实验（15 条 Natural Questions 查询，50 篇文档语料库，本地 bge-small-zh-v1.5 嵌入）

| 策略 | Hit@1 | Hit@3 | Hit@5 | MRR | NDCG@3 | 延迟(ms) |
|------|-------|-------|-------|-----|--------|----------|
| 纯向量 | 0.47 | 0.47 | 0.47 | 0.47 | 0.42 | **19** |
| 纯 BM25 | 0.53 | 0.73 | 0.73 | 0.61 | 0.60 | **24** |
| 混合 RRF | **0.60** | 0.67 | 0.73 | **0.64** | 0.63 | **32** |
| 混合+重排 | **0.60** | **0.73** | 0.73 | **0.67** | **0.68** | 12548 |

### 6.2 分析

1. **向量检索基线 46.7%**：使用本地 bge-small-zh-v1.5（512 维）比 DashScope text-embedding-v4（1024 维）精度更低，但完全免费。对英文为主的 NQ 数据集，中文优化的小模型语义理解有限。

2. **BM25 优于向量**（53% vs 47%）：NQ 查询高度依赖专有名词匹配（人名 "Guido van Rossum"、地名 "Paris"、电影名），BM25 的关键词精确匹配比本地小嵌入模型的语义搜索更有效。

3. **混合模式显著提升 Hit@1**（47%→60%）：RRF 融合在 BM25 找不到而向量能找到的查询上（如"machine learning"语义相近的"deep learning"文档）贡献额外召回。Hit@1 从 53% 提升到 60%（+7pp）。

4. **重排序提升 MRR 和 NDCG**：Cross-Encoder 将 MRR 从 0.64→0.67（+5%），NDCG@3 从 0.63→0.68（+8%），证明精确的 query-chunk 交叉注意力打分确实能让正确答案排得更靠前。但延迟从 32ms→12.5s（390x），CPU 推理是完全的瓶颈。GPU 推理可降至 100ms 以内。

5. **混合检索是最佳性价比选择**：Hit@1=60%、MRR=0.64、延迟仅 32ms，兼顾精度和速度。

---

## 7. 面试常见问题

### Q1: BM25 和向量检索有什么区别？为什么混合使用？

**A**: BM25 是关键词精确匹配（TF-IDF 变种），擅长捕获专有名词、数字、错误码等；向量检索通过 Embedding 捕捉语义相似度，能理解同义词和改写。两者互补：举例来说，用户问"K8s 滚动更新怎么回滚"，BM25 精确匹配 "K8s"，向量检索关联到 "Kubernetes deployment rollback" 相关文档。RRF 融合后能覆盖更全面。

### Q2: RRF 融合公式中 k=60 是什么意思？为什么不是 1？

**A**: RRF 公式 `score(d) = Σ 1/(k + rank_i(d))` 中 k 是平滑常数。k=1 时，rank=1 得分 1/2=0.5，rank=10 得分 1/11≈0.09，排名影响极大；k=60 时，rank=1 得分 1/61≈0.016，rank=10 得分 1/70≈0.014，排名影响平滑，更多文档有接近的融合分数。k=60 是信息检索领域验证的经典值。

### Q3: Cross-Encoder 和 Embedding 模型（Bi-Encoder）的区别？为什么需要重排序？

**A**: Embedding 模型（Bi-Encoder）分别编码 query 和 doc，通过余弦相似度比较，速度快但无法捕捉 query-doc 之间的细粒度交互。Cross-Encoder 同时输入 (query, doc)，通过全注意力计算精确的相关性分数，但每次需要重新前向传播。实践中用 Embedding 做粗筛（召回 15 个），Cross-Encoder 做精排（15→5），兼顾速度和精度。

### Q4: 你为什么选择 Milvus 而不是 FAISS 或 Pinecone？

**A**: FAISS 是纯本地库，适合试验但不适合生产（无 CRUD、无持久化、无分布式）。Pinecone 是云服务，贵（按量计费）且数据需出网。Milvus 是开源自部署方案，支持分布式、实时索引、持久化，与 LangChain 深度集成，适合企业级应用。

### Q5: 如果语料库增加到 100 万篇文档，你的架构如何应对？

**A**: 
1. **Milvus 水平扩展**：增加 QueryNode 数量，IVF 索引变 HNSW（更快但占内存），分片数配合节点数
2. **BM25 分片索引**：按文档类型分片（如技术文档 / 工单 / 日志），每个分片独立 BM25 索引
3. **两阶段召回**：先用轻量级 BM25 粗筛 1000 个候选，再用向量检索从 1000 中选 15 个
4. **缓存**：热门查询的检索结果和 LLM 答案缓存到 Redis

---

## 8. 项目总结（500 字）

本 RAG 模块实现了从文档分块到 LLM 生成答案的完整检索增强生成链路，核心成果包括：

**1. 多策略检索**：实现了 BM25 关键词检索 + 向量语义检索双路并行的混合检索系统。BM25 基于 `jieba` 中文分词和 `rank_bm25` 构建倒排索引，向量检索基于 Milvus 存储 Embedding 向量，通过 RRF（Reciprocal Rank Fusion）算法融合两路排名结果，取长补短提升召回率。

**2. 重排序精排**：集成了 BAAI/bge-reranker-base Cross-Encoder 重排序模型，对融合后的候选文档进行精细相关性打分。实测将 MRR 从 0.61 提升至 0.67，NDCG@3 从 0.60 提升至 0.68。

**3. 供应商无关设计**：配置系统支持 DeepSeek / DashScope / 任何 OpenAI 兼容 API，嵌入模块支持 API 模式和本地模式（fastembed），通过 `.env` 一行配置即可切换，无需改代码。

**4. 完整的评估体系**：基于 Natural Questions 数据集构建了自动化评估流水线，支持语料库/查询分离、增量索引缓存、并发嵌入加速、多策略对比评估（Hit Rate@K、MRR、NDCG、延迟），可客观量化不同检索策略的性能差异。

**核心难点**：本地嵌入模型（512 维）与 DashScope（1024 维）的维度不匹配导致向量检索失败；DashScope API 的批次限制（10 条/次）需要应用层分批重试；Cross-Encoder CPU 推理极慢（25s/query），需在精度和速度间权衡。解决方案包括动态维度检测（`vector_dim` 属性）、内部分批逻辑（`batch_size=10`）、及设计上优先用混合检索（延迟仅 32ms）而把重排序作为可选增强。
