"""配置管理模块

使用 Pydantic Settings 实现类型安全的配置管理
"""

from typing import Dict, Any
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 应用配置
    app_name: str = "OnCallAgent"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 9900

    # DashScope 配置（备选方案，当 embedding/llm 未单独配置时 fallback 使用）
    dashscope_api_key: str = ""
    dashscope_model: str = "qwen-max"
    dashscope_embedding_model: str = "text-embedding-v4"

    # 通用 Embedding API（兼容 OpenAI SDK，支持 DashScope / DeepSeek 等）
    # 若为空则 fallback 到对应 dashscope_* / dashscope_api_key
    # 设为 "local" 可使用本地 fastembed 模型（BAAI/bge-small-zh-v1.5），完全免费
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v4"

    # 通用 LLM API（兼容 OpenAI SDK）
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen-max"

    # Milvus 配置
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_timeout: int = 10000  # 毫秒

    # RAG 配置
    rag_top_k: int = 3
    rag_model: str = "qwen-max"  # 使用快速响应模型，不带扩展思考

    # 检索策略配置
    retrieval_mode: str = "hybrid"  # vector | bm25 | hybrid
    rrf_k: int = 60  # RRF 融合参数，越大排名影响越平滑
    bm25_enabled: bool = True

    # 重排序配置
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_top_k: int = 5

    # 文档分块配置
    chunk_max_size: int = 800
    chunk_overlap: int = 100

    # MCP 服务配置（transport: stdio | sse | streamable-http）
    # 腾讯云托管 MCP 的 URL 通常含 /sse/，需使用 sse；本地 FastMCP 使用 streamable-http
    mcp_cls_transport: str = "streamable-http"
    mcp_cls_url: str = "http://localhost:8003/mcp"
    mcp_monitor_transport: str = "streamable-http"
    mcp_monitor_url: str = "http://localhost:8004/mcp"

    # Prometheus
    prometheus_base_url: str = "http://127.0.0.1:9090"
    prometheus_request_timeout: float = 10.0

    @property
    def mcp_servers(self) -> Dict[str, Dict[str, Any]]:
        """获取完整的 MCP 服务器配置"""
        return {
            "cls": {
                "transport": self.mcp_cls_transport,
                "url": self.mcp_cls_url,
            },
            "monitor": {
                "transport": self.mcp_monitor_transport,
                "url": self.mcp_monitor_url,
            }
        }


class EvalSettings(BaseSettings):
    """评估专用配置 — 所有参数均可通过 .env 或命令行覆写"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_prefix="EVAL_",
    )

    # 数据集
    eval_dataset: str = "natural_questions"
    eval_limit: int = 100
    eval_report_tag: str = ""

    # 分块参数
    eval_chunk_size: int = 512
    eval_chunk_overlap: int = 50

    # 检索参数
    eval_top_k: int = 5
    eval_metrics_k: str = "1,3,5"
    eval_collection_name: str = "eval_nq"
    eval_drop_collection: bool = False

    # 生成参数
    eval_generate_model: str = "qwen-max"

    # Ragas 评判参数
    eval_judge_model: str = "qwen-turbo-latest"
    eval_max_context_chars: int = 400

    # 报告
    eval_report_dir: str = "docs/benchmarks"

    # 兼容旧字段
    eval_task: str = ""
    eval_max_samples: int = 100
    eval_data_path: str = "data/crud_rag"


# 全局配置实例
config = Settings()
eval_config = EvalSettings()
