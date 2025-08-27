import asyncio

from lightrag import QueryParam
from src.manage.rag_manager import RAGManager

async def main():
    rag_manager = RAGManager()
    await rag_manager.initialize()  # 启动整套 RAG

    lightrag = rag_manager.get_lightrag()
    # rag_anything = rag_manager.get_rag_anything()  # 可能为 None

    

    """
    一下内容测试成功
    # ... 在这里使用 lightrag / rag_anything ...
    # 现在简单测试下
        # Insert sample documents
    sample_docs = [
        "Reranking improves retrieval quality by re-ordering documents based on relevance.",
        "LightRAG is a powerful retrieval-augmented generation system with multiple query modes.",
        "Vector databases enable efficient similarity search in high-dimensional embedding spaces.",
        "Natural language processing has evolved with large language models and transformers.",
        "Machine learning algorithms can learn patterns from data without explicit programming.",
    ]
    await lightrag.ainsert(sample_docs)
    query = "How does reranking improve retrieval quality?"
    result_with_rerank = await lightrag.aquery(
        query,
        param=QueryParam(
            mode="naive",
            top_k=10,
            chunk_top_k=5,
            enable_rerank=True,  # Explicitly enable rerank
                # 默认是开启的
        ),
    )
    print(f"   Result length: {len(result_with_rerank)} characters")
    print(f"   Preview: {result_with_rerank[:100]}...")
    print(f"   输出下答案Reranked result:{result_with_rerank}")
    """
    await rag_manager.shutdown()  # 优雅关闭

if __name__ == "__main__":
    asyncio.run(main())