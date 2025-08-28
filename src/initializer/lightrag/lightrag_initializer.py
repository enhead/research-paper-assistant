"""
LightRAG 初始化器
专门负责 LightRAG 实例的创建和初始化
"""

import logging
import os

from lightrag import LightRAG

from src.initializer.lightrag.model_initializer import ModelInitializer

logger = logging.getLogger(__name__)



class LightRAGInitializer:
    """LightRAG 初始化器类"""

    def __init__(self, config, model_initializer: ModelInitializer):
        """初始化 LightRAG 初始化器"""
        self.config = config
        self.model_initializer = model_initializer
        self.instance = None

    async def initialize(self) -> LightRAG:
        """初始化 LightRAG 实例"""
        try:
            logger.info("🔄 开始初始化 LightRAG...")

            # 直接传入参数创建 LightRAG 实例
            self.instance = LightRAG(
                working_dir=self.config.working_dir,
                llm_model_func=self.model_initializer.create_llm_service(),
                embedding_func=self.model_initializer.create_embedding_service(),
                rerank_model_func=self.model_initializer.create_reranker_service(),
            )

            # 初始化存储
            await self.instance.initialize_storages()

            logger.info(f"✅ LightRAG 初始化成功 (工作目录: {self.config.working_dir})")
            return self.instance

        except Exception as e:
            logger.error(f"❌ LightRAG 初始化失败: {e}")
            raise

    async def shutdown(self) -> None:
        """关闭 LightRAG 实例"""
        if self.instance:
            try:
                await self.instance.llm_response_cache.index_done_callback()
                await self.instance.finalize_storages()
                self.instance = None
                logger.info("✅ LightRAG 已关闭")
            except Exception as e:
                logger.error(f"❌ LightRAG 关闭失败: {e}")

    def get_instance(self):
        """获取 LightRAG 实例"""
        if not self.instance:
            raise RuntimeError("LightRAG 未初始化")
        return self.instance