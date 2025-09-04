# 这个是用于演示的demo
    # 打通基本的流程
import asyncio

import nest_asyncio
from modelscope.models.multi_modal.videocomposer.ops import download

from lightrag.utils import logger
from src.manage.rag_manager import RAGManager
from src.util.arxiv_utils import ArxivUtils
from src.config.config import Config
from raganything import RAGAnything
    # 这个应该是一定需要引进的

# 异步问题需要加上这句，报错 asyncio RuntimeError: This event loop is already running
# nest_asyncio.apply()
async def main():
    """主要功能的简单流程演示"""
    logger.info("开始演示论文检索系统的基本流程...")


    # ------
    logger.info("1 通过arxiv检索下载论文")
    logger.info("1.1 开始检索论文...")
    arxivUtils = ArxivUtils()
    papers = arxivUtils.search_papers(
        query="machine learning",
        max_results=2, # 搜索两篇即可
        # 还支持更多参数，如排序、分类、时间范围等等
    )
    # 当论文存在
    if papers :
        # 打印论文信息以便确认
        logger.info(f"检索到 {len(papers)} 篇论文")
        for i, paper in enumerate(papers):
            logger.info(f"论文 {i + 1}: {paper['title'][:50]}... (ID: {paper['id']})")

        logger.info("1.2 开始下载论文...")
        # 调用批量下载
            # 这里有也只下载一篇的函数
        download_result = arxivUtils.batch_download(
            paper_ids=[paper["id"] for paper in papers],
            delay=1.0,          # 下载间隔
            overwrite=False,    # 不覆盖重写
            max_retries=3,      # 最大重试次数
        )
        # 检查下载结果
        logger.info(f"下载完成 - 成功: {len(download_result['success'])}, 失败: {len(download_result['failed'])}")
        if download_result['failed']:
            logger.warning(f"下载失败的论文: {download_result['failed']}")
    else:
        logger.warning("没有检索到论文，请检查搜索条件或网络连接")
    # -------
    # # 这里有一篇太大了，168页解析要解析很久，所以我记换了一篇


    logger.info("2 使用RAG-Anything对论文进行多模态解析，同时LightRAG会将其解析成知识图谱")
    logger.info("2.1 启动RAG管理工具，管理包括模型、lightRAG和RAG-Anything等相关初始化...")
    ragManager = RAGManager()
    await ragManager.initialize()  # 启动整套 RAG
    logger.info("2.2 获取RAG-Anything对象(其中集成了LightRAG)...")
    ragAnything=ragManager.get_rag_anything()
    logger.info("2.3 向现有的LightRAG实例添加新的多模态文档")
    config=Config()

    # 这里一直有问题
        # ImportError: DLL load failed while importing onnxruntime_pybind11_state: 动态链接库(DLL)初始化例程失败。
        # python 实测这里3.12版本不行，会出现这个问题；然后这里换成3.11就能运行了
    # 下面这样是解析单个文档
    # await ragAnything.process_document_complete(
    #     # file_path=config.papers_output_dir,
    #     file_path="./output/test_data/papers/1811.04422v1_An Optimal Control View of Adversarial Machine Lea.pdf",
    #     output_dir=config.minery_output_dir
    # )
    # 处理多个文档
    await ragAnything.process_folder_complete(
        # folder_path="./documents",
        # output_dir="./output",
        folder_path=config.papers_output_dir,
        output_dir=config.minery_output_dir,
        file_extensions=[".pdf", ".docx", ".pptx"],
        recursive=True,
        max_workers=4
    )

    # 查询现有的知识库
    logger.info("2.4 查询现有的知识库")
        # 这里改为异步调用
    result = await ragAnything.aquery_with_multimodal(
        "What dose this artical talk about?",
        mode="hybrid"
    )
    print("Query result:", result)

    await ragManager.shutdown()  # 优雅关闭整套 RAG

if __name__ == "__main__":
    asyncio.run(main())

"""
2025-8-29:
Query result: This paper discusses research on building an intelligent question and answer (Q&A) system that integrates knowledge graphs with large language models, focusing on vertical domain applications such as traditional Chinese medicine.

**Knowledge Points:**
1. **Focus Area:** The article is centered around developing a hybrid Q&A system using knowledge graph and large language model technologies, particularly for vertical domains including traditional Chinese medicine.
2. **Methods:**
   - **Data Collection & Preprocessing:** Collecting domain-specific data and preprocessing it to include training hints, microclues, and other relevant information.
   - **Model Training:** Fine-tuning large language models through knowledge-driven data ingestion to enhance their performance in answering medical-related questions.
   - **Evaluation:** Evaluation of the hybrid Q&A system's effectiveness through an objective assessment with comparisons to existing models.

**Visual Insights:**
- Images provide visual representations of workflow steps (e.g., training data generation, preprocessing, and model incorporation).
- Tables show comparative analysis results from different models, indicating the benefits of integrating knowledge graphs with large language models in specific vertical domains like traditional Chinese medicine.
- Flowcharts and diagrams help clarify the methodological approach to system construction, emphasizing both data-driven techniques and deep learning algorithms.

**Citations and References:**
1. **[KG] 机器学习与自然语言处理**
2. **[KG] 知识图谱和大规模知识处理**
3. **[DC] 大语言模型融合知识图谱的问答系统研究_张鹤译 layout.pdf**
4. **[DC]大语言模型融合知识图谱的问答系统研究_张鹤译_span.pdf**
5. **[KG] 计算机技术研究领域**

"""