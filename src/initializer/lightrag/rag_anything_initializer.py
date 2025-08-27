"""
RAG-Anything 初始化器
专门负责 RAG-Anything 实例的创建和初始化
"""

import logging
from typing import Optional
from raganything import RAGAnything

from src.initializer.lightrag.model_initializer import ModelInitializer

logger = logging.getLogger(__name__)


class RAGAnythingInitializer:
    """RAG-Anything 初始化器类"""

    def __init__(self, config, model_initializer: ModelInitializer):
        """初始化 RAG-Anything 初始化器"""
        self.config = config
        self.model_initializer = model_initializer
        self.instance = None

    async def initialize(self, lightrag_instance) -> Optional[RAGAnything]:
        """初始化 RAG-Anything 实例"""
        try:
            logger.info("🔄 开始初始化 RAG-Anything...")

            # 直接传入参数创建 RAG-Anything 实例
            self.instance = RAGAnything(
                lightrag=lightrag_instance,
                vision_model_func=self.model_initializer.create_vision_service()
            )

            logger.info("✅ RAG-Anything 初始化成功")
            return self.instance

        except Exception as e:
            logger.error(f"❌ RAG-Anything 初始化失败: {e}")
            logger.warning("⚠️  将继续使用 LightRAG（无多模态功能）")
            return None

    async def shutdown(self) -> None:
        """关闭 RAG-Anything 实例"""
        if self.instance:
            self.instance = None
            logger.info("✅ RAG-Anything 已关闭")

    def get_instance(self) -> Optional[RAGAnything]:
        """获取 RAG-Anything 实例"""
        return self.instance