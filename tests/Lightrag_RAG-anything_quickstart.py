# 时间 2025-8-21 16:38
import asyncio

import nest_asyncio
from raganything import RAGAnything
from lightrag import LightRAG
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
import os



# 异步问题需要加上这句，报错 asyncio RuntimeError: This event loop is already running
nest_asyncio.apply()
async def load_existing_lightrag():
    # 首先，创建或加载现有的 LightRAG 实例
    lightrag_working_dir = "./existing_lightrag_rag-anything_storage"

    # 检查是否存在之前的 LightRAG 实例
    if os.path.exists(lightrag_working_dir) and os.listdir(lightrag_working_dir):
        print("Found existing LightRAG instance, loading...")
    else:
        print("No existing LightRAG instance found, will create new one")

    # 使用 Ollama 配置创建/加载 LightRAG 实例
    lightrag_instance = LightRAG(
        working_dir=lightrag_working_dir,
        llm_model_func=ollama_model_complete,  # 使用的是ollama
        llm_model_name=os.getenv("LLM_MODEL", "qwen2.5-coder:7b"),  # 使用的LLM模型名称
        # llm_model_name="qwen2.5-coder:7b",# 直接手动设置了，按不设环境变量也没事
        summary_max_tokens=8192,
        llm_model_kwargs={
            "host": os.getenv("LLM_BINDING_HOST", "http://localhost:11434"),
            "options": {"num_ctx": 8192},
            "timeout": int(os.getenv("TIMEOUT", "1000")),
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "1024")),
            max_token_size=int(os.getenv("MAX_EMBED_TOKENS", "8192")),
            func=lambda texts: ollama_embed(
                texts,
                embed_model=os.getenv("EMBEDDING_MODEL", "bge-m3:latest"),
                host=os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434"),
            ),
        ),
    )

    # 初始化存储（如果有现有数据，这将加载现有数据）
    await lightrag_instance.initialize_storages()
    await initialize_pipeline_status()
    # 现在使用现有的 LightRAG 实例初始化 RAGAnything
    rag = RAGAnything(
        lightrag=lightrag_instance,  # 传递现有的 LightRAG 实例
        # 仅需要视觉模型用于多模态处理
        vision_model_func=lambda prompt, system_prompt=None, history_messages=[], image_data=None,
                                 **kwargs: openai_complete_if_cache(
            "llava:latest",
            "",
            system_prompt=None,
            history_messages=[],
            messages=[
                {"role": "system", "content": system_prompt} if system_prompt else None,
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                ]} if image_data else {"role": "user", "content": prompt}
            ],
            api_key="your-api-key",
            base_url="http://localhost:11434/v1",
            **kwargs,
        ) if image_data else openai_complete_if_cache(
            "qwen2.5-coder:7b",
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key="your-api-key",
            base_url="http://localhost:11434/v1",
            **kwargs,
        )
        # 注意：working_dir、llm_model_func、embedding_func 等都从 lightrag_instance 继承
    )



    # 向现有的 LightRAG 实例添加新的多模态文档
    """
    await rag.process_document_complete(
        # file_path="path/to/new/multimodal_document.pdf",
        file_path="../data/paper/大语言模型融合知识图谱的问答系统研究_张鹤译.pdf",
        output_dir="./output"
    )
    """
    # 查询现有的知识库
        # 此处不知道为什么没办法异步
    # result = await rag.query_with_multimodal(
    #     # "What data has been processed in this LightRAG instance?",
    #     "LLM是如何融合知识图谱的？",
    #     mode="hybrid"
    # )

    # 现在测试两者混用
    with open("./test_data/papers/知识图谱如何构建.txt", "r", encoding="utf-8") as f:
        await lightrag_instance.ainsert(f.read())

    result = rag.query_with_multimodal(
        # "What data has been processed in this LightRAG instance?",
        # "请用中文，关于大语言模型是如何融合知识图谱的？具体展开讲讲作者设计了哪些实验，实现了哪些代码",
        "如何构建知识图谱？",
        # mode="hybrid"
        mode="local"
    )
    print("Query result:", result)

    result = rag.query_with_multimodal(
        # "What data has been processed in this LightRAG instance?",
        "请用中文，关于大语言模型是如何融合知识图谱的？具体展开讲讲作者设计了哪些实验，实现了哪些代码",
        # "如何构建知识图谱",
        # mode="hybrid"
        mode="local"
    )
    print("Query result:", result)

if __name__ == "__main__":
    asyncio.run(load_existing_lightrag())
