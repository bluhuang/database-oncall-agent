"""向量嵌入服务模块 - 基于 LangChain Embeddings 标准接口

支持两种模式：
  1. API 模式：通过 OpenAI SDK 调用远程 Embedding API（DashScope / 等）
  2. 本地模式：使用 fastembed 本地模型，完全免费，无网络依赖
"""

from typing import List

from langchain_core.embeddings import Embeddings
from loguru import logger
import numpy as np

from app.config import config


class LocalEmbeddings(Embeddings):
    """本地 Embedding 模型（使用 fastembed），完全免费"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self._model = None
        logger.info(f"本地嵌入模型初始化: {model_name}")

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        results = list(model.embed(texts))
        logger.debug(f"本地嵌入完成: {len(texts)} 条, 维度 {len(results[0])}")
        return [v.tolist() if isinstance(v, np.ndarray) else v for v in results]

    def embed_query(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("查询文本不能为空")
        model = self._get_model()
        vec = next(model.embed([text]))
        return vec.tolist() if isinstance(vec, np.ndarray) else vec


class DashScopeEmbeddings(Embeddings):
    """通用 Embedding 封装（兼容 OpenAI SDK），支持 DashScope 等 API

    若 config.embedding_base_url 设为 "local" 则自动使用 LocalEmbeddings。
    """

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-v4",
        base_url: str = "",
        dimensions: int = 1024,
        batch_size: int = 10,
    ):
        if not api_key or api_key == "your-api-key-here":
            raise ValueError("API Key 未设置")
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

        masked_key = self._mask_api_key(api_key)
        logger.info(
            f"Embeddings 初始化完成 - "
            f"模型: {model}, 维度: {dimensions}, "
            f"batch_size: {batch_size}, API Key: {masked_key}"
        )

    @staticmethod
    def _mask_api_key(api_key: str) -> str:
        if len(api_key) > 8:
            return f"{api_key[:8]}...{api_key[-4:]}"
        return "***"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        all_embeddings = []
        # 内部自动分批，兼容 DashScope 10 条/次限制
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            try:
                logger.debug(f"嵌入第 {i // self.batch_size + 1} 批, {len(batch)} 条")
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                    encoding_format="float",
                )
                all_embeddings.extend(item.embedding for item in response.data)
            except Exception as e:
                logger.error(f"嵌入失败 (第 {i // self.batch_size + 1} 批): {e}")
                raise RuntimeError(f"批量嵌入失败: {e}") from e
        logger.debug(f"批量嵌入完成, 共 {len(all_embeddings)} 条, 维度: {len(all_embeddings[0])}")
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("查询文本不能为空")
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
                dimensions=self.dimensions,
                encoding_format="float",
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"查询嵌入失败: {e}")
            raise RuntimeError(f"查询嵌入失败: {e}") from e


# 全局单例 — 本地模式 vs API 模式
if config.embedding_base_url == "local":
    vector_embedding_service: Embeddings = LocalEmbeddings(
        model_name=config.embedding_model or "BAAI/bge-small-zh-v1.5",
    )
else:
    _embedding_api_key = config.embedding_api_key or config.dashscope_api_key
    _embedding_base_url = config.embedding_base_url
    _embedding_model = config.embedding_model

    vector_embedding_service = DashScopeEmbeddings(
        api_key=_embedding_api_key,
        model=_embedding_model,
        base_url=_embedding_base_url,
        dimensions=1024,
        batch_size=10,
    )
