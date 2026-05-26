"""AIOps 诊断服务"""

from typing import AsyncGenerator, Dict, Any
from loguru import logger


class AIOpsService:
    """AIOps 智能诊断服务"""

    async def diagnose(self, session_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """AIOps 诊断（桩实现）"""
        logger.warning(f"AIOps 诊断服务暂未实现完整逻辑, session_id={session_id}")
        yield {
            "type": "complete",
            "stage": "diagnosis_complete",
            "message": "诊断流程完成（桩实现，无实际诊断）",
            "diagnosis": {"status": "not_implemented"},
        }


aiops_service = AIOpsService()
