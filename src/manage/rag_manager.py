"""
RAG 系统管理器
负责协调整个 RAG 系统的初始化和管理
"""

import asyncio
import logging
from typing import Optional, Dict, Any

from raganything import RAGAnything

from lightrag.kg.shared_storage import initialize_pipeline_status

from src.config.config import Config
from src.initializer.lightrag.model_initializer import ModelInitializer
from src.initializer.lightrag.lightrag_initializer import LightRAGInitializer
from src.initializer.lightrag.rag_anything_initializer import RAGAnythingInitializer

logger = logging.getLogger(__name__)


class RAGManager:
    """RAG 系统管理器类"""

    def __init__(self, config: Optional[Config] = None):
        """初始化 RAG 管理器"""
        self.config = config or Config()
        self.model_initializer = ModelInitializer(self.config)
        self.lightrag_initializer = LightRAGInitializer(self.config, self.model_initializer)
        self.rag_anything_initializer = RAGAnythingInitializer(self.config, self.model_initializer)
        self.initialized = False

    async def initialize(self) -> bool:
        """初始化整个 RAG 系统"""
        try:
            logger.info("🚀 开始初始化 RAG 系统...")

            # 1. 初始化 LightRAG
            lightrag_instance = await self.lightrag_initializer.initialize()

            # 2. 初始化 RAG-Anything
            await self.rag_anything_initializer.initialize(lightrag_instance)

            # 3. 初始化管道状态
            await initialize_pipeline_status()

            self.initialized = True
            logger.info("✅ RAG 系统初始化完成")
            return True

        except Exception as e:
            logger.error(f"❌ RAG 系统初始化失败: {e}")
            self.initialized = False
            raise

    async def shutdown(self) -> None:
        """关闭整个 RAG 系统"""
        try:
            logger.info("🛑 正在关闭 RAG 系统...")

            # 关闭 RAG-Anything
            await self.rag_anything_initializer.shutdown()

            # 关闭 LightRAG
            await self.lightrag_initializer.shutdown()

            self.initialized = False
            logger.info("✅ RAG 系统已关闭")

        except Exception as e:
            logger.error(f"❌ RAG 系统关闭失败: {e}")

    def get_lightrag(self):
        """获取 LightRAG 实例"""
        return self.lightrag_initializer.get_instance()

    def get_rag_anything(self) -> Optional[RAGAnything]:
        """获取 RAG-Anything 实例"""
        return self.rag_anything_initializer.get_instance()

    def is_multimodal_available(self) -> bool:
        """检查多模态功能是否可用"""
        return self.rag_anything_initializer.get_instance() is not None


# 全局单例实例
_global_rag_manager: Optional[RAGManager] = None


async def get_global_rag_manager() -> RAGManager:
    """获取全局 RAG 管理器（单例）"""
    global _global_rag_manager
    if _global_rag_manager is None:
        _global_rag_manager = RAGManager()
        await _global_rag_manager.initialize()
    return _global_rag_manager


async def shutdown_global_rag_manager() -> None:
    """关闭全局 RAG 管理器"""
    global _global_rag_manager
    if _global_rag_manager:
        await _global_rag_manager.shutdown()
        _global_rag_manager = None