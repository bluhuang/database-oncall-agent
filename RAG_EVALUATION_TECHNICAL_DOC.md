# RAG 评估系统技术文档

## 概述

本系统是一个基于 **Natural Questions 数据集** 的 RAG（Retrieval-Augmented Generation）自动化评估框架。支持多供应商 LLM（DeepSeek / DashScope / 通用 OpenAI 兼容 API）、本地免费嵌入模型，能够独立评估**检索**和**生成**两个环节的质量。

### 系统架构

```
用户问题
    │
    ▼
┌──────────────────┐     ┌──────────────────┐
│   embedding      │     │   Milvus 向量库   │
│  (API / 本地)    │────▶│  (存储文档分块)   │
└──────────────────┘     └──────┬───────────┘
                                │ similarity_search
                                ▼
┌───────────────────────────────────────────┐
│    检索到的 Top-K 文档分块 (context)       │
└──────────────────┬────────────────────────┘
                   │ 拼入 Prompt
                   ▼
┌───────────────────────────────────────────┐
│   LLM (DeepSeek / DashScope) 生成答案      │
└───────────────────────────────────────────┘
```

### 评估流程

1. **数据加载**：从 HuggingFace 加载 `natural_questions` 数据集（原始版，包含 Wikipedia HTML 页面作为语料库），或从本地 parquet 文件加载
2. **语料库构建**：对所有文档的 HTML 进行纯文本提取 → 分块（RecursiveCharacterTextSplitter）→ 向量化 → 存入 Milvus
3. **检索评估**：从语料库中随机采样 N 条问题 → 对每条问题执行向量检索 → 计算 Hit Rate@K 和 MRR
4. **生成评估（可选）**：使用检索到的上下文调用 LLM 生成答案 → 通过 Ragas 框架计算 Faithfulness 和 Answer Relevancy
5. **报告输出**：控制台汇总 + JSON 报告 + Markdown 报告

---

## 项目结构

```
OnCallAgent/
├── app/
│   ├── config.py                          # 配置管理（Pydantic Settings）
│   ├── core/
│   │   └── milvus_client.py               # Milvus 连接管理
│   └── services/
│       ├── vector_embedding_service.py     # 嵌入服务（API / 本地）
│       ├── vector_search_service.py        # 向量检索服务
│       ├── vector_store_manager.py         # 向量存储管理器
│       ├── document_splitter_service.py    # 文档分块服务
│       └── rag_agent_service.py            # RAG 生成服务
├── tests/
│   └── evaluate_nq.py                     # NQ 评估脚本（核心）
├── data/
│   └── nq_parquet/                        # NQ 数据集本地缓存
├── docs/
│   └── benchmarks/                        # 评估报告输出目录
└── .env                                   # 环境变量配置
```

---

## 配置系统

### 配置优先级

命令行参数 > `.env` 环境变量 > `config.py` 默认值

### 核心配置项

#### LLM 配置（通用，兼容 OpenAI SDK）

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `LLM_BASE_URL` | — | LLM API 端点（如 `https://api.deepseek.com/v1`） |
| `LLM_API_KEY` | — | LLM API Key |
| `LLM_MODEL` | `qwen-max` | LLM 模型名（如 `deepseek-chat`） |

当 `LLM_*` 未设置时，自动 fallback 到 `DASHSCOPE_*`。

#### Embedding 配置

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `EMBEDDING_BASE_URL` | — | API 端点；设为 `"local"` 启用本地嵌入 |
| `EMBEDDING_API_KEY` | — | 嵌入 API Key |
| `EMBEDDING_MODEL` | `text-embedding-v4` | 嵌入模型名（本地模式使用 fastembed 模型） |

#### 评估配置（`EVAL_*` 前缀）

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `EVAL_LIMIT` | 100 | 评估查询样本数 |
| `EVAL_CHUNK_SIZE` | 512 | 分块大小（字符） |
| `EVAL_CHUNK_OVERLAP` | 50 | 分块重叠 |
| `EVAL_TOP_K` | 5 | 检索返回的 Top-K 块数 |
| `EVAL_METRICS_K` | "1,3,5" | Hit Rate 的 K 值列表 |
| `EVAL_COLLECTION_NAME` | "eval_nq" | Milvus 评估 collection 名称 |
| `EVAL_GENERATE_MODEL` | "qwen-max" | 答案生成模型 |
| `EVAL_JUDGE_MODEL` | "qwen-turbo-latest" | Ragas 评判模型 |

### 配置文件示例

```env
# DeepSeek LLM + 本地嵌入（推荐，几乎零成本）
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
LLM_MODEL=deepseek-chat
EMBEDDING_BASE_URL=local
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5

# 也可以全部使用 DeepSeek（注意：DeepSeek 没有嵌入 API）
# LLM_BASE_URL=https://api.deepseek.com/v1
# LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# LLM_MODEL=deepseek-chat
# EMBEDDING_BASE_URL=https://api.deepseek.com/v1
# EMBEDDING_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# EMBEDDING_MODEL=deepseek-embedding

# 或者全部使用 DashScope
# DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# DASHSCOPE_MODEL=qwen-max
# DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4
```

---

## 核心实现

### 1. 嵌入服务（`vector_embedding_service.py`）

支持两种模式：

**API 模式**：使用 OpenAI SDK 调用任意兼容的嵌入 API（DashScope text-embedding-v4 等）
- 自动内部分批（默认每批 10 条），解决 DashScope 的批次限制
- 支持指定 `dimensions` 参数

**本地模式**：使用 `fastembed` 库加载本地模型
- 无需网络，无需 API Key，完全免费
- 默认模型 `BAAI/bge-small-zh-v1.5`（512 维），约 30MB
- 语义搜索质量低于商业 API，但零成本

```python
# 自动选择模式
if config.embedding_base_url == "local":
    vector_embedding_service = LocalEmbeddings(...)
else:
    vector_embedding_service = DashScopeEmbeddings(...)
```

### 2. RAG 生成服务（`rag_agent_service.py`）

- **`generate_from_context(question, contexts)`**：输入问题和上下文，直接调用 LLM 生成答案，不触发二次检索。用于评估场景。
- **`query(question, session_id)`**：标准 RAG 流程（检索 → 生成），用于生产场景。内部调用 `generate_from_context`。

### 3. 评估脚本（`tests/evaluate_nq.py`）

#### 数据加载

- **本地 parquet 模式**（推荐）：先通过 curl 下载一个 parquet shard（约 192MB），然后从本地加载
  ```bash
  curl -L -o data/nq_parquet/train-00000-of-00287.parquet \
    "https://hf-mirror.com/datasets/google-research-datasets/natural_questions/resolve/.../train-00000-of-00287.parquet"
  python tests/evaluate_nq.py --data_path data/nq_parquet --limit 50
  ```
- **在线模式**：从 HuggingFace 直接加载（streaming），国内需设置镜像
  ```bash
  HF_ENDPOINT=https://hf-mirror.com python tests/evaluate_nq.py --limit 50
  ```

#### 语料库与查询分离

这是评估的关键设计：

```
# 错误做法（之前）：
# corpus = queries = 同一批 N 个文档 → 搜索空间太小，指标没有区分度

# 正确做法（现在）：
# 1. 加载所有文档作为语料库（全量索引）
# 2. 从语料库中随机采样 N 条作为查询
# 3. 每条查询在全部文档中检索，看能否找到自己的文档
```

```python
# 主流程
corpus, _, all_samples = load_nq_dataset(...)     # 全量加载
corpus = limit_corpus(corpus, corpus_limit)        # 可选限制语料库大小
samples = sample_queries(all_samples, corpus, N)   # 采样 N 条查询
build_corpus_index(corpus, store, ...)             # 全量建索引
search_results = search_queries(store, samples, K) # 对 N 条查询逐一搜索
metrics = compute_retrieval_metrics(...)           # 计算检索指标
```

#### 并发嵌入

为了提高索引速度，使用 `ThreadPoolExecutor` 并行调用嵌入 API：

```python
with ThreadPoolExecutor(max_workers=concurrency) as executor:
    futures = {
        executor.submit(_insert_batch, store, docs, ids): i
        for i, (docs, ids) in enumerate(all_batches)
    }
    for future in as_completed(futures):
        ...
```

并发数可通过 `--concurrency` 参数控制（默认 8）。

#### 增量索引

Milvus collection 已有数据时自动跳过嵌入步骤，加速重复评估：

```python
store, existing_count = setup_eval_collection(...)
if existing_count == 0:
    build_corpus_index(...)          # 首次运行，建索引
else:
    logger.info("使用缓存索引，跳过重新嵌入")  # 后续运行，复用
```

#### 检索指标

```python
def compute_retrieval_metrics(search_results, k_values):
    for result in search_results:
        relevance = [1 if did == target_doc_id else 0 for did in retrieved_ids]
        # Hit Rate@K: 前 K 个结果中是否有正确答案
        # MRR: 第一个正确答案排名的倒数
```

由于一个文档可能被分成多个分块，只要任意分块被命中即视为命中。

---

## 运行指南

### 环境准备

```bash
# 1. 安装依赖
pip install datasets ragas langchain-openai tqdm fastembed pymilvus langchain-milvus

# 2. 确保 Milvus 运行中（Docker）
docker compose up -d   # 或 docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest

# 3. 配置 .env（见上方配置示例）
```

### 首次运行（下载数据 + 建索引）

```bash
# 下载 NQ 数据集（仅需一次）
curl -L -o data/nq_parquet/train-00000-of-00287.parquet \
  "https://hf-mirror.com/datasets/google-research-datasets/natural_questions/resolve/e8103d566bef4154c2c12b17c6095ec5275840cc/default/train-00000-of-00287.parquet"

# 全量评估（首次需 --rebuild 建索引）
python tests/evaluate_nq.py --data_path data/nq_parquet --corpus_limit 50 --limit 30 --rebuild
```

### 后续运行（复用索引，秒级）

```bash
# 只需更换查询样本，不需要重建索引
python tests/evaluate_nq.py --data_path data/nq_parquet --limit 30
```

### 仅评估检索（跳过生成）

```bash
python tests/evaluate_nq.py --data_path data/nq_parquet --limit 50 --skip_generate
```

### 使用内置测试集快速验证

内置测试集包含 10 篇文档和 12 条 QA，无需下载：

```bash
python tests/evaluate_nq.py --dataset builtin --limit 10
```

### 命令行参数汇总

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--limit` | int | 100 | 评估查询数 |
| `--corpus_limit` | int | 0 | 语料库文档上限（0=全部） |
| `--dataset` | str | natural_questions | `builtin` 或 `natural_questions` |
| `--data_path` | str | — | 本地 parquet 目录 |
| `--rebuild` | flag | false | 强制重建索引 |
| `--chunk_size` | int | 512 | 分块大小 |
| `--chunk_overlap` | int | 50 | 分块重叠 |
| `--top_k` | int | 5 | 检索 Top-K |
| `--concurrency` | int | 8 | 并发嵌入数 |
| `--eval_k_list` | str | "1,3,5" | Hit Rate 的 K 值 |
| `--skip_generate` | flag | false | 跳过答案生成 |
| `--skip_ragas` | flag | false | 跳过 Ragas 评估 |
| `--tag` | str | — | 报告标签 |

---

## 评估指标说明

### 检索指标

| 指标 | 计算方式 | 取值范围 | 含义 |
|------|---------|---------|------|
| hit_rate@K | 前 K 个结果中是否有正确答案文档 | [0, 1] | Top-K 命中率，1 为最佳 |
| MRR | 第一个正确答案排名倒数的均值 | [0, 1] | 平均倒数排名，1 为最佳 |

注意：一个文档分成的多个分块中，只要任意分块出现在检索结果中即视为命中。

### 生成指标（Ragas）

| 指标 | 含义 | 取值范围 |
|------|------|---------|
| Faithfulness | 答案是否忠实于检索到的上下文（检测幻觉） | [0, 1]，1 为最佳 |
| Answer Relevancy | 答案是否与问题相关 | [0, 1]，1 为最佳 |

---

## 实测结果

### 测试配置

| 项目 | 值 |
|------|-----|
| 语料库 | 50 篇 Wikipedia（来自 NQ 第 0 号 shard） |
| 分块 | chunk_size=512, overlap=50 → 4557 个分块 |
| 查询样本 | 20 条（从语料库中随机采样） |
| 嵌入模型 | BAAI/bge-small-zh-v1.5（本地，512 维） |
| LLM | DeepSeek V4（deepseek-chat） |
| 检索 Top-K | 5 |

### 检索指标

```
hit_rate@1       0.5500 ± 0.4975
hit_rate@3       0.5500 ± 0.4975
hit_rate@5       0.6000 ± 0.4899
mrr              0.5625 ± 0.4865
```

### 性能

| 阶段 | 耗时 |
|------|------|
| 分块（45 docs → 4557 chunks） | <1 秒 |
| 本地嵌入 + Milvus 插入 | 75 秒 |
| 检索 20 条查询 | <1 秒 |
| **总计** | **~76 秒** |

---

## 成本对比

| 项目 | DashScope（免费额度） | DeepSeek API | 本地嵌入 + DeepSeek |
|------|-------------------|-------------|-------------------|
| **500 篇文档嵌入** | ~5 元 / ~30 分钟 | 不支持嵌入 API | **0 元 / ~10 分钟** |
| **50 条查询 LLM 生成** | ~0.5 元 | ~0.02 元 | **~0.02 元** |
| **单次评估总成本** | ~5.5 元 | — | **~0.02 元** |
| **高频使用** | 昂贵 | — | **几乎免费** |

### 为什么推荐本地嵌入？

1. **零成本** — 不需要为嵌入 API 付费
2. **无网络延迟** — 本地推理，无需等待 API 响应
3. **无限并发** — 不受 API 速率限制（DashScope 限制 10 条/次，1 QPS）
4. **无隐私问题** — 文档数据不离开本地

### 权衡

- 本地模型（bge-small-zh, 512 维）的语义理解能力弱于商业 API（text-embedding-v4, 1024 维），top-1 命中率会低 10-20%
- 如果对检索质量要求高，可换用更大的本地模型（如 `BAAI/bge-large-zh-v1.5`，需要更长时间加载）

---

## 常见问题

### Q: 为什么 eval collection 已经有数据了还要重新建索引？

使用 `--rebuild` 或 `EVAL_DROP_COLLECTION=true`。默认情况下，如果 collection 已有数据，会自动跳过嵌入步骤。

### Q: 评估结果里 hit_rate@1 和 hit_rate@3 一样？

可能是因为本地嵌入模型对这些查询的区分度不够：如果正确答案不在 Top-1，往往也不在前 3 或前 5。换用更强的嵌入模型会改善。

### Q: DeepSeek 嵌入 API 不可用？

DeepSeek 目前不提供 `/v1/embeddings` 端点。解决方案：
1. 使用本地嵌入（推荐，免费）
2. 使用 DashScope 嵌入（需充值）
3. 使用其他兼容 OpenAI 的嵌入 API

### Q: 如何增加语料库文档数？

下载更多 parquet shard：
```bash
for i in $(seq -w 0 5); do
  curl -L -o "data/nq_parquet/train-000${i}-of-00287.parquet" \
    "https://hf-mirror.com/datasets/google-research-datasets/natural_questions/resolve/.../train-000${i}-of-00287.parquet"
done
```

然后运行时不设 `--corpus_limit` 即可使用全部文档。

### Q: 批量嵌入失败（Error code: 400）

常见于 DashScope API 返回 "batch size is invalid, it should not be larger than 10"。代码已内置分批逻辑（默认 batch_size=10），如果仍有问题，请检查 API 密钥余额是否充足。

---

## 依赖清单

| 包 | 用途 |
|----|------|
| `pymilvus`, `langchain-milvus` | 向量数据库 |
| `langchain-core`, `langchain-text-splitters` | 文档分块 |
| `openai` | LLM / Embedding API 调用 |
| `fastembed` | 本地嵌入模型 |
| `datasets` | 加载 HuggingFace 数据集 |
| `ragas`, `langchain-openai` | 生成质量评估 |
| `loguru` | 日志 |
| `tqdm` | 进度条 |
| `pydantic-settings` | 配置管理 |
| `numpy` | 数值计算 |
