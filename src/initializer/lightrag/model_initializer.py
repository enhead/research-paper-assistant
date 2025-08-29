"""
lightrag相关模型初始化器，使用工厂模式创建各种模型服务
    这里原本的代码是很少有默认参数的，这些就基本的都是必须要指定的参数
"""

import logging
import numpy as np
from typing import Callable, Optional, List
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
from lightrag.rerank import custom_rerank

logger = logging.getLogger(__name__)


class ModelInitializer:
    """模型初始化器类，使用工厂模式创建模型服务"""

    def __init__(self, config):
        """初始化模型初始化器"""
        self.config = config
        logger.info("✅ 模型初始化器初始化完成")

    """
    为什么 create模型 不需要 async 修饰 
        AI说的具体我也不确定
        ✅ 工厂模式设计：create_llm_service 是一个工厂方法，其作用是创建并返回一个异步函数，它本身不需要是异步的
        ✅ 逻辑清晰：该方法只是封装了异步函数的创建过程，没有实际的 I/O 操作需要等待
        ✅ 调用简单：调用者只需要 llm_func = model_initializer.create_llm_service()，而不需要 await
    """
    def create_llm_service(self):
        async def llm_model_func(
                prompt, system_prompt=None, history_messages=[], **kwargs
        ) -> str:
            return await openai_complete_if_cache(
                self.config.llm_model_name,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=self.config.llm_api_key,
                base_url=self.config.llm_binding_host,
                **kwargs,
            )

        return llm_model_func

    def create_embedding_service(self) -> Callable:
        """创建Embedding服务"""
        logger.debug(f"创建Embedding服务: {self.config.embedding_model}")

        async def embedding_func(texts: List[str]) -> np.ndarray:
            return await openai_embed(
                texts,
                model=self.config.embedding_model,
                api_key=self.config.embedding_api_key,
                base_url=self.config.embedding_binding_host # 字符串
            )


        return EmbeddingFunc(
            embedding_dim=self.config.embedding_dim,
            #     # 这个应该是必须的
            #     # 就是向量维度需要根据你选择的模型
            max_token_size=self.config.max_embed_tokens,
            func=embedding_func
        )

    def create_reranker_service(self) -> Optional[Callable]:
        """创建Reranker服务"""
        if not self.config.reranker_enabled:
            logger.debug("Reranker服务已禁用")
            return None

        logger.debug(f"创建Reranker服务: {self.config.reranker_model}")

        async def rerank_func(query: str, documents: list, top_n: int = None, **kwargs):
            return await custom_rerank(
                query=query,
                documents=documents,
                model=self.config.reranker_model,
                base_url=self.config.reranker_host,
                api_key=self.config.reranker_api_key,
                top_n=top_n or 10,
                **kwargs
            )

        return rerank_func

    def create_vision_service(self) -> Callable:
        """创建Vision服务"""
        logger.debug(f"创建Vision服务: {self.config.vision_model}")

        from lightrag.llm.openai import openai_complete_if_cache

        async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, **kwargs):
            if image_data:
                messages = [
                    {"role": "system", "content": system_prompt} if system_prompt else None,
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                    ]}
                ]
                messages = [msg for msg in messages if msg is not None]

                return await openai_complete_if_cache(
                    self.config.vision_model,
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    api_key=self.config.vision_api_key,
                    base_url=f"{self.config.vision_host}",
                    **kwargs
                )
            else:
                return await openai_complete_if_cache(
                    self.config.llm_model_name,
                    prompt,
                    system_prompt=system_prompt,
                    history_messages=history_messages,
                    api_key="",
                    base_url=f"{self.config.llm_binding_host}",
                    **kwargs
                )

        return vision_model_func