"""RAG Agent 服务 - 检索增强生成（DashScope LLM）"""

from typing import AsyncGenerator, Dict, Any, List, Optional
from openai import OpenAI
from loguru import logger

from app.config import config
from app.services.hybrid_search_service import hybrid_search_service


# DashScope OpenAI 兼容客户端
_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class RagAgentService:
    """RAG Agent 服务"""

    def __init__(self):
        self._client: Optional[OpenAI] = None
        self._sessions: Dict[str, List[Dict[str, str]]] = {}

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = config.llm_api_key or config.dashscope_api_key
            base_url = config.llm_base_url or _DASHSCOPE_BASE_URL
            if not api_key:
                raise ValueError("API Key 未设置")
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        return self._client

    def generate_from_context(
        self,
        question: str,
        contexts: List[str],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """基于给定上下文直接生成答案（不触发二次检索）

        Args:
            question: 用户问题
            contexts: 检索到的上下文文本列表
            model: LLM 模型名（默认使用 config.rag_model）
            system_prompt: 自定义系统提示词

        Returns:
            str: 生成的答案
        """
        client = self._get_client()
        model_name = model or config.rag_model
        sp = system_prompt or (
            "你是一个智能助手。请基于以下参考文档回答用户问题。"
            "如果你不确定答案，请直接说明不知道，不要编造信息。"
        )
        if contexts:
            ctx_str = "\n\n".join(
                f"[片段 {i+1}]\n{c}" for i, c in enumerate(contexts)
            )
            user_prompt = f"参考文档：\n{ctx_str}\n\n用户问题：{question}"
        else:
            user_prompt = f"未检索到相关文档。\n\n用户问题：{question}"

        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": sp},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            stream=False,
        )
        answer = resp.choices[0].message.content or ""
        logger.info(f"generate_from_context 完成, 长度={len(answer)} 字符")
        return answer

    def query(self, question: str, session_id: str = "default") -> str:
        """执行 RAG 查询并返回 LLM 生成结果"""
        logger.info(f"[会话 {session_id}] RAG 查询: {question}")

        search_results = hybrid_search_service.search(
            query=question,
            top_k=config.rag_top_k,
            mode=config.retrieval_mode,
            rrf_k=config.rrf_k,
            rerank=config.rerank_enabled,
        )

        context = "\n\n".join(
            f"[片段 {i+1}](来源: {r.metadata.get('_source', 'unknown')})\n{r.content}"
            for i, r in enumerate(search_results)
        )

        logger.info(f"[会话 {session_id}] 检索到 {len(search_results)} 个相关片段 (模式: {config.retrieval_mode})")

        contexts = [r.content for r in search_results]
        return self.generate_from_context(question, contexts)

    async def query_stream(
        self, question: str, session_id: str = "default"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """流式 RAG 查询"""
        logger.info(f"[会话 {session_id}] 流式 RAG 查询: {question}")

        search_results = hybrid_search_service.search(
            query=question,
            top_k=config.rag_top_k,
            mode=config.retrieval_mode,
            rrf_k=config.rrf_k,
            rerank=config.rerank_enabled,
        )

        context = "\n\n".join(
            f"[片段 {i+1}](来源: {r.metadata.get('_source', 'unknown')})\n{r.content}"
            for i, r in enumerate(search_results)
        )

        # 发送检索结果事件
        yield {
            "type": "search_results",
            "data": {
                "count": len(search_results),
                "results": [r.to_dict() for r in search_results],
            },
        }

        system_prompt = """你是一个数据库运维助手。请基于以下参考文档回答用户问题。
如果你不确定答案，请直接说明不知道，不要编造信息。"""
        if search_results:
            user_prompt = f"""参考文档：
{context}

用户问题：{question}"""
        else:
            user_prompt = f"""未检索到相关文档。

用户问题：{question}"""

        # 2. 流式调用 DashScope LLM
        client = self._get_client()
        stream = client.chat.completions.create(
            model=config.rag_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            stream=True,
        )

        full_answer = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_answer += delta
                yield {"type": "content", "data": delta}

        yield {
            "type": "complete",
            "data": {"answer": full_answer, "tool_calls": []},
        }
        logger.info(f"[会话 {session_id}] 流式 LLM 生成完成, 长度={len(full_answer)} 字符")

    def clear_session(self, session_id: str) -> bool:
        """清空会话历史"""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        """获取会话历史"""
        return self._sessions.get(session_id, [])


rag_agent_service = RagAgentService()
