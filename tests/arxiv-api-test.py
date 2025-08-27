# 测试arxiv-api相关接口
import arxiv
import datetime
from langchain.utilities import ArxivAPIWrapper
# 1. 测试arxiv库接口
# 该库简化了 API 调用，支持直接获取论文元数据和 PDF 链接
"""
    响应示例：
        Scaling Group Inference for Diverse and High-Quality Generation http://arxiv.org/pdf/2508.15773v1
        ATLAS: Decoupling Skeletal and Shape Parameters for Expressive Parametric Human Modeling http://arxiv.org/pdf/2508.15767v1
        Discovering Hidden Algebraic Structures via Transformers with Rank-Aware Beam GRPO http://arxiv.org/pdf/2508.15766v1
        Distributed Detection of Adversarial Attacks in Multi-Agent Reinforcement Learning with Continuous Action Space http://arxiv.org/pdf/2508.15764v1
        Intern-S1: A Scientific Multimodal Foundation Model http://arxiv.org/pdf/2508.15763v1
    
"""
def testArxiv():
    search = arxiv.Search(
        query="machine learning",
        max_results=5,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    for result in search.results():
        print(result.title, result.pdf_url)

def testArxivByDatetime():
    start_date = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime('%Y%m%d')
    end_date = datetime.datetime.now().strftime('%Y%m%d')

    search = arxiv.Search(
        query=f"quantum computing AND submittedDate:[{start_date} TO {end_date}]",
        max_results=10
    )
    for result in search.results():
        print(f"标题: {result.title}")
        print(f"作者: {', '.join([author.name for author in result.authors])}")
        print(f"摘要: {result.summary}")
        print(f"发布时间: {result.published}")
        print(f"更新时间: {result.updated}")
        print(f"论文ID: {result.entry_id}")
        print(f"主要分类: {result.primary_category}")
        print(f"所有分类: {result.categories}")
        print(f"PDF链接: {result.pdf_url}")
        print("-" * 80)  # 分隔线
        print()

# 2. 结合langchain，这里应该也有集成arxiv库
def testLangChainAndArxiv():
    arxiv = ArxivAPIWrapper()
    docs = arxiv.run("2508.15766")  # 查询特定 arXiv ID
    print(docs)
if __name__ == '__main__':
    # testArxiv()
    # testArxivByDatetime()
    testLangChainAndArxiv()
