"""混合检索服务 - 向量检索 + BM25 + RRF 融合"""

from typing import Dict, List

from loguru import logger

from app.config import config
from app.services.vector_search_service import SearchResult, vector_search_service


class HybridSearchService:
    """混合检索服务，支持三种模式：
    - vector:  纯 Milvus 向量检索
    - bm25:    纯 BM25 关键词检索
    - hybrid:  RRF 融合向量 + BM25 结果
    """

    def __init__(self):
        self._bm25 = None  # 延迟初始化，避免循环导入
        self._reranker = None
        logger.info("混合检索服务初始化完成")

    def _get_bm25(self):
        if self._bm25 is None:
            from app.services.bm25_retriever import BM25Retriever
            self._bm25 = BM25Retriever()
        return self._bm25

    def _get_reranker(self):
        if self._reranker is None:
            from app.services.reranker_service import RerankerService
            self._reranker = RerankerService()
        return self._reranker

    def build_bm25_index(self, documents: List) -> None:
        """构建 BM25 索引（传入 LangChain Document 列表）。"""
        self._get_bm25().build_index(documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "",
        rrf_k: int = 60,
        rerank: bool = False,
    ) -> List[SearchResult]:
        """执行混合检索。

        Args:
            query: 查询文本
            top_k: 最终返回结果数
            mode: "vector" | "bm25" | "hybrid"（默认从 config 读取）
            rrf_k: RRF 融合参数 k
            rerank: 是否启用重排序

        Returns:
            List[SearchResult]
        """
        if not mode:
            mode = config.retrieval_mode

        if mode == "bm25":
            return self._bm25_search(query, top_k)
        elif mode == "hybrid":
            return self._hybrid_search(query, top_k, rrf_k, rerank)
        else:
            return self._vector_search(query, top_k)

    # ---- internal ----

    def _vector_search(self, query: str, top_k: int) -> List[SearchResult]:
        return vector_search_service.search_similar_documents(query, top_k=top_k)

    def _bm25_search(self, query: str, top_k: int) -> List[SearchResult]:
        bm25 = self._get_bm25()
        if not bm25.is_ready:
            logger.warning("BM25 索引未就绪，回退到向量检索")
            return self._vector_search(query, top_k)
        results = bm25.search(query, top_k)
        return [
            SearchResult(
                id=doc.metadata.get("source", ""),
                content=doc.page_content,
                score=score,
                metadata=doc.metadata,
            )
            for score, doc in results
        ]

    def _hybrid_search(
        self, query: str, top_k: int, rrf_k: int, rerank: bool
    ) -> List[SearchResult]:
        # 每路多取一些，给 RRF 融合留空间
        fetch_k = max(top_k * 3, 15)
        vec_results = self._vector_search(query, fetch_k)
        bm25_results = self._bm25_search(query, fetch_k)
        fused = self._rrf_fusion(vec_results, bm25_results, rrf_k, fetch_k)

        if rerank and config.rerank_enabled:
            return self._rerank_results(query, fused, top_k)
        return fused[:top_k]

    @staticmethod
    def _rrf_fusion(
        vec: List[SearchResult],
        bm25: List[SearchResult],
        k: int,
        top_k: int,
    ) -> List[SearchResult]:
        """Reciprocal Rank Fusion: score(d) = Σ 1/(k + rank_i(d))"""
        scores: Dict[str, float] = {}
        content_map: Dict[str, SearchResult] = {}

        for rank, r in enumerate(vec, 1):
            cid = r.id or r.content
            scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank)
            if cid not in content_map:
                content_map[cid] = r

        for rank, r in enumerate(bm25, 1):
            cid = r.id or r.content
            scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank)
            if cid not in content_map:
                content_map[cid] = r

        sorted_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        result = content_map[sorted_ids[0]]
        result.score = scores[sorted_ids[0]]
        return [
            SearchResult(
                id=cid,
                content=content_map[cid].content,
                score=scores[cid],
                metadata=content_map[cid].metadata,
            )
            for cid in sorted_ids
        ]

    def _rerank_results(
        self, query: str, results: List[SearchResult], top_k: int
    ) -> List[SearchResult]:
        reranker = self._get_reranker()
        return reranker.rerank(query, results, top_k)


# 全局单例
hybrid_search_service = HybridSearchService()
