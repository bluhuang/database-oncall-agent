# 数据库智能 OnCall Agent

基于 AI Agent 的数据库自动化运维助手，集成知识库问答、自然语言查询和智能诊断能力。

## 背景

数据库 OnCall 值班存在以下典型痛点：

- 告警响应依赖人工，深夜被频繁打断。
- 日志、监控、告警、控制台割裂，定位问题需切换多个系统。
- 重复性排查流程（慢查询分析 → 执行计划 → 索引推荐）消耗大量时间。

本项目通过 AI Agent 技术，将数据库运维经验沉淀为可复用的知识库和自动化流程，帮助团队提升故障响应效率。

## 核心功能

| 模块 | 能力说明 |
|------|----------|
| **知识库 RAG** | 上传技术文档、历史工单，检索增强生成，回答专业问题。 |
| **对话 Agent** | 多轮对话，支持 NL2SQL（自然语言生成 SQL）并自动执行。 |
| **运维 Agent** | 接收告警，自动执行排查流程（慢查询、死锁、连接池），输出诊断报告与处理建议。 |

## 系统架构

```
用户 / 监控系统
       │
       ▼
┌──────────────┐
│  FastAPI     │  接口层（REST API + SSE）
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  LangGraph   │  Agent 编排（ReAct / Plan-Execute）
└──────┬───────┘
       │
       ├──────────────┐
       ▼              ▼
┌──────────────┐  ┌──────────────┐
│  RAG 知识库  │  │  工具集      │
│  (Milvus)    │  │  MCP / SQL   │
└──────────────┘  └──────────────┘
```

## 技术栈

- **Web 框架**：FastAPI + Uvicorn
- **AI 编排**：LangChain + LangGraph
- **向量数据库**：Milvus（Docker Compose 部署）
- **嵌入模型**：本地 `BAAI/bge-small-zh-v1.5`（fastembed） / DashScope `text-embedding-v4`
- **大语言模型**：DeepSeek `deepseek-chat` / 通义千问 `qwen-max`（可配置）
- **检索策略**：BM25 关键词 + 向量语义 + RRF 融合 + Cross-Encoder 重排序

## 快速开始

### 环境要求

- Python 3.12+
- Docker Desktop
- 阿里云百炼 API Key（[免费申请](https://bailian.console.aliyun.com/)）

### 安装与运行

1. **克隆代码**
   ```bash
   git clone https://github.com/your-username/OnCallAgent.git
   cd OnCallAgent
   ```

2. **配置环境变量**
   ```bash
   cp .env.example .env
   # 填入 LLM_API_KEY（DeepSeek 或 DashScope）
   ```

3. **启动 Milvus 向量数据库**
   ```bash
   docker compose -f vector-database.yml up -d
   ```

4. **安装依赖并启动服务**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 9900
   ```

5. **验证**
   - 访问 `http://localhost:9900/docs`
   - 调用 `GET /api/health` 确认服务正常

## 项目结构

```
OnCallAgent/
├── app/
│   ├── api/                         # HTTP 接口
│   ├── services/                    # 业务逻辑
│   │   ├── bm25_retriever.py        #   BM25 关键词检索
│   │   ├── hybrid_search_service.py #   混合检索 + RRF
│   │   ├── reranker_service.py      #   Cross-Encoder 重排序
│   │   ├── rag_agent_service.py     #   LLM 生成
│   │   ├── vector_embedding_service #   嵌入（API/本地）
│   │   └── vector_search_service.py #   Milvus 向量检索
│   ├── core/                        # 基础设施（Milvus 客户端）
│   ├── agent/                       # Agent 编排（预留）
│   ├── models/                      # Pydantic 数据模型
│   └── utils/                       # 日志等工具
├── tests/
│   ├── evaluate_nq.py               # NQ 评估脚本
│   └── evaluate_search_strategies.py# 检索策略对比
├── mcp_servers/                     # MCP 工具服务（预留）
├── vector-database.yml              # Milvus 配置
├── requirements.txt
└── .env.example
```

## 文档

- [RAG 模块详细设计](docs/RAG.md)