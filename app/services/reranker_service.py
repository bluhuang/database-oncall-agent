"""重排序服务 - 使用 BGE Cross-Encoder 对检索结果精排"""

from typing import List

from loguru import logger

from app.config import config
from app.services.vector_search_service import SearchResult


class RerankerService:
    """Cross-Encoder 重排序器（懒加载 BAAI/bge-reranker-base）"""

    def __init__(self, model_name: str = ""):
        self._model = None
        self._model_name = model_name or config.rerank_model
        logger.info(f"重排序服务就绪（模型: {self._model_name}，首次调用时自动加载）")

    def _get_model(self):
        if self._model is None:
            from FlagEmbedding import FlagReranker
            logger.info(f"正在加载重排序模型: {self._model_name} ...")
            self._model = FlagReranker(self._model_name, use_fp16=False)
            logger.info(f"重排序模型加载完成: {self._model_name}")
        return self._model

    def rerank(
        self,
        query: str,
        documents: List[SearchResult],
        top_k: int = 5,
    ) -> List[SearchResult]:
        """对检索结果重排序。

        Args:
            query: 查询文本
            documents: 待重排的 SearchResult 列表
            top_k: 保留前几条

        Returns:
            按 Cross-Encoder 分数重排后的结果
        """
        if not documents:
            return []

        pairs = [[query, d.content] for d in documents]
        model = self._get_model()
        scores = model.compute_score(pairs)

        scored = list(zip(scores, documents))
        scored.sort(key=lambda x: x[0], reverse=True)

        top_n = scored[:min(top_k, len(scored))]
        for score, doc in top_n:
            doc.score = float(score)
        logger.debug(f"重排序完成: {len(documents)} → {len(top_n)}")
        return [doc for _, doc in top_n]
