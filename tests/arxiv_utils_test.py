# simple_arxiv_test.py
import asyncio
import logging
from datetime import datetime, timedelta
from src.util.arxiv_utils import ArxivUtils
import arxiv

# 设置日志级别以便查看详细信息
logging.basicConfig(level=logging.DEBUG)


async def test_arxiv_utils():
    """简单测试 ArxivUtils 功能"""
    print("🚀 开始测试 ArxivUtils...")

    # 初始化工具
    arxiv_utils = ArxivUtils()
    print("✅ ArxivUtils 初始化成功")

    # 测试目录创建
    print(f"📄 论文目录: {arxiv_utils.papers_dir}")
    print(f"📊 元数据目录: {arxiv_utils.metadata_dir}")

    # 测试搜索功能（多种搜索场景）
    await test_search_functionality(arxiv_utils)

    # 测试下载功能
    print("\n📥 测试论文下载...")
    try:
        # 搜索一篇论文用于下载测试
        papers = arxiv_utils.search_papers(
            query="transformer",
            max_results=1
        )
        if papers:
            paper = papers[0]
            paper_id = paper['id']
            filepath = arxiv_utils.download_paper(paper_id, save_metadata=True)
            if filepath:
                print(f"✅ 论文下载成功: {filepath}")
            else:
                print("❌ 论文下载失败")
        else:
            print("⚠️ 未找到论文用于下载测试")
    except Exception as e:
        print(f"❌ 下载测试失败: {e}")

    # 测试统计功能
    print("\n📈 测试统计功能...")
    try:
        stats = arxiv_utils.get_download_stats()
        print(f"📊 下载统计: {stats}")
    except Exception as e:
        print(f"❌ 统计功能测试失败: {e}")

    print("\n✅ 测试完成")


async def test_search_functionality(arxiv_utils):
    """测试各种搜索功能"""
    print("\n" + "=" * 60)
    print("🔍 开始测试搜索功能")
    print("=" * 60)

    # 1. 基础搜索测试
    print("\n1️⃣ 基础搜索测试...")
    try:
        papers = arxiv_utils.search_papers(
            query="machine learning",
            max_results=3
        )
        print(f"✅ 基础搜索完成，找到 {len(papers)} 篇论文")
        if papers:
            for i, paper in enumerate(papers[:2]):  # 只显示前2个
                print(f"   {i + 1}. {paper['title'][:60]}...")
    except Exception as e:
        print(f"❌ 基础搜索失败: {e}")

    # 2. 分类过滤搜索测试
    print("\n2️⃣ 分类过滤搜索测试...")
    try:
        papers = arxiv_utils.search_papers(
            query="neural network",
            categories=["cs.LG", "cs.AI"],  # 机器学习相关分类
            max_results=3
        )
        print(f"✅ 分类搜索完成，找到 {len(papers)} 篇论文")
        if papers:
            for i, paper in enumerate(papers[:2]):
                print(f"   {i + 1}. {paper['title'][:60]}...")
                print(f"     分类: {paper.get('categories', [])[:3]}")  # 显示前3个分类
    except Exception as e:
        print(f"❌ 分类搜索失败: {e}")

    # 3. 时间范围搜索测试
    print("\n3️⃣ 时间范围搜索测试...")
    try:
        # 搜索最近30天的论文
        date_from = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        papers = arxiv_utils.search_papers(
            query="transformer",
            date_from=date_from,
            max_results=3
        )
        print(f"✅ 时间范围搜索完成，找到 {len(papers)} 篇论文")
        if papers:
            for i, paper in enumerate(papers[:2]):
                published_date = paper['published'][:10]  # 提取日期部分
                print(f"   {i + 1}. {paper['title'][:50]}...")
                print(f"     发布时间: {published_date}")
    except Exception as e:
        print(f"❌ 时间范围搜索失败: {e}")

    # 4. 按时间排序测试
    print("\n4️⃣ 按时间排序测试...")
    try:
        papers = arxiv_utils.search_papers(
            query="reinforcement learning",
            sort_by=arxiv.SortCriterion.SubmittedDate,  # 按提交时间排序
            max_results=3
        )
        print(f"✅ 时间排序搜索完成，找到 {len(papers)} 篇论文")
        if papers:
            for i, paper in enumerate(papers):
                published_date = paper['published'][:10]
                print(f"   {i + 1}. [{published_date}] {paper['title'][:50]}...")
    except Exception as e:
        print(f"❌ 时间排序搜索失败: {e}")

    # 5. 复杂查询测试
    print("\n5️⃣ 复杂查询测试...")
    try:
        # 使用arXiv的高级查询语法
        complex_query = 'ti:"transformer" AND cat:cs.LG AND abs:"attention"'
        papers = arxiv_utils.search_papers(
            query=complex_query,
            max_results=3
        )
        print(f"✅ 复杂查询完成，找到 {len(papers)} 篇论文")
        if papers:
            for i, paper in enumerate(papers[:2]):
                print(f"   {i + 1}. {paper['title'][:60]}...")
    except Exception as e:
        print(f"❌ 复杂查询失败: {e}")

    # 6. 空结果测试（边缘情况）
    print("\n6️⃣ 空结果测试...")
    try:
        # 搜索一个不太可能存在的内容
        papers = arxiv_utils.search_papers(
            query="thisisprobablynonexistentquery12345",
            max_results=3
        )
        print(f"✅ 空结果测试完成，找到 {len(papers)} 篇论文")
        if len(papers) == 0:
            print("   ✓ 正确返回空结果")
    except Exception as e:
        print(f"❌ 空结果测试失败: {e}")

    # 7. 元数据完整性检查
    print("\n7️⃣ 元数据完整性检查...")
    try:
        papers = arxiv_utils.search_papers(
            query="deep learning",
            max_results=2
        )
        if papers:
            paper = papers[0]
            required_fields = ['id', 'title', 'authors', 'summary', 'published', 'pdf_url']
            missing_fields = [field for field in required_fields if field not in paper or not paper[field]]

            if not missing_fields:
                print("✅ 元数据完整性检查通过")
                print(f"   论文ID: {paper['id']}")
                print(f"   作者数: {len(paper['authors'])}")
                print(f"   摘要长度: {len(paper['summary'])} 字符")
            else:
                print(f"⚠️ 缺少字段: {missing_fields}")
    except Exception as e:
        print(f"❌ 元数据检查失败: {e}")

    print("\n" + "=" * 60)
    print("🔍 搜索功能测试完成")
    print("=" * 60)


async def test_specific_search_scenarios():
    """测试特定的搜索场景"""
    print("\n🎯 测试特定搜索场景")

    arxiv_utils = ArxivUtils()

    # 测试场景1: 热门主题
    print("\n🔥 热门主题搜索: Large Language Models")
    papers = arxiv_utils.search_papers(
        query="large language models",
        max_results=2
    )
    print_results(papers)

    # 测试场景2: 特定作者
    print("\n👨‍🔬 作者相关搜索")
    papers = arxiv_utils.search_papers(
        query='au:"yoshua bengio" OR au:"yann lecun"',
        max_results=2
    )
    print_results(papers)

    # 测试场景3: 标题精确搜索
    print("\n📝 标题精确搜索")
    papers = arxiv_utils.search_papers(
        query='ti:"attention is all you need"',
        max_results=2
    )
    print_results(papers)


def print_results(papers, max_display=2):
    """打印搜索结果"""
    if papers:
        print(f"找到 {len(papers)} 篇论文:")
        for i, paper in enumerate(papers[:max_display]):
            print(f"  {i + 1}. {paper['title'][:70]}...")
            print(f"     作者: {', '.join(paper['authors'][:2])}{'...' if len(paper['authors']) > 2 else ''}")
            print(f"     发布时间: {paper['published'][:10]}")
            print(f"     分类: {paper.get('categories', [])[:3]}")
    else:
        print("未找到相关论文")


if __name__ == "__main__":
    # 运行主测试
    asyncio.run(test_arxiv_utils())

    # 可选：运行额外的搜索场景测试
    # asyncio.run(test_specific_search_scenarios())