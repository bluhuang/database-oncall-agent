"""BM25 检索器 - 基于 rank_bm25 + jieba 中文分词"""

from typing import List, Tuple

from langchain_core.documents import Document
from loguru import logger
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """BM25 关键词检索器（用于与向量检索互补）"""

    def __init__(self):
        self._corpus_tokens: List[List[str]] = []
        self._corpus_docs: List[Document] = []
        self._index: BM25Okapi | None = None
        self._loaded = False

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import jieba
        return jieba.lcut(text)

    def build_index(self, documents: List[Document]) -> None:
        """构建 BM25 倒排索引。

        Args:
            documents: LangChain Document 列表（每个分块为一个 BM25 文档）
        """
        if not documents:
            logger.warning("BM25: 文档列表为空，跳过索引构建")
            return
        self._corpus_docs = list(documents)
        self._corpus_tokens = [self._tokenize(doc.page_content) for doc in documents]
        self._index = BM25Okapi(self._corpus_tokens)
        self._loaded = True
        logger.info(f"BM25 索引构建完成: {len(documents)} 个文档")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[float, Document]]:
        """搜索最相关的 top_k 个分块。

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            [(bm25_score, Document), ...] 按分数降序排列
        """
        if not self._loaded or self._index is None:
            logger.warning("BM25: 索引未构建，返回空结果")
            return []
        query_tokens = self._tokenize(query)
        scores = self._index.get_scores(query_tokens)
        # 取 top_k
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        top_n = indexed[:min(top_k, len(indexed))]
        results = [
            (score, self._corpus_docs[idx])
            for idx, score in top_n
            if score > 0
        ]
        logger.debug(f"BM25 检索完成: query='{query[:40]}...', 结果={len(results)}")
        return results

    @property
    def is_ready(self) -> bool:
        return self._loaded and self._index is not None
