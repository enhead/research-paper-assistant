"""
增强的 arXiv API 客户端
集成配置系统，提供论文搜索、下载和元数据提取功能
"""

import arxiv
import requests
import os
import json
import logging
from typing import List, Dict, Optional, Union, Any
from datetime import datetime
import time
from pathlib import Path

from src.config.config import config

# TODO 现在的更新只是粗暴的检查是否存在，如果真相做到增强更新，可以用元数据中的更新时间判断
class ArxivUtils:
    """增强的 arXiv API 工具类"""
    
    def __init__(self):
        """初始化客户端"""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # 从配置获取路径
        self.papers_dir = self.config.papers_output_dir
        self.metadata_dir = self.config.metadata_output_dir
        
        # 确保目录存在
            # 这个方法其实不再需要了，放config一块检查了
        self._ensure_directories()
        
        self.logger.info("增强的 arXiv 工具初始化完成")
    
    def _ensure_directories(self):
        """确保必要的目录存在"""
        directories = [
            self.papers_dir,
            self.metadata_dir
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def search_papers(self, 
                     query: str, 
                     max_results: int = 10,
                     sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
                     categories: List[str] = None,
                     date_from: datetime = None,
                     date_to: datetime = None) -> List[Dict]:
        """
        搜索 arXiv 论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
            sort_by: 排序方式
            categories: 论文分类列表
            date_from: 开始日期
            date_to: 结束日期
            
        Returns:
            论文信息列表
        """
        try:
            self.logger.info(f"正在搜索论文: {query}")

            # 解析并标准化日期过滤参数（可选）
            def _parse_date(value):
                if value is None:
                    return None
                if isinstance(value, datetime):
                    return value
                if isinstance(value, str):
                    # 支持 YYYYMMDD 或 YYYY-MM-DD
                    try:
                        return datetime.strptime(value, "%Y%m%d")
                    except Exception:
                        return datetime.strptime(value, "%Y-%m-%d")
                return None

            parsed_date_from = _parse_date(date_from)
            parsed_date_to = _parse_date(date_to)
            if parsed_date_from and parsed_date_to and parsed_date_from > parsed_date_to:
                parsed_date_from, parsed_date_to = parsed_date_to, parsed_date_from

            # 为了在本地过滤后仍能返回足够数量，放大上游搜索数量
            # 但仍然设置上限避免过大请求
            upstream_max = max(max_results * 5, max_results)
            upstream_max = min(upstream_max, 2000)

            # 如果用户特别想按时间排序，可自行传入 SubmittedDate
            search = arxiv.Search(
                query=query,
                max_results=upstream_max,
                sort_by=sort_by
            )

            papers = []
            for result in search.results():
                # 本地类别过滤（可选）
                if categories:
                    result_categories = set(result.categories or [])
                    if result_categories.isdisjoint(set(categories)):
                        continue

                # 本地日期过滤（可选）基于 published 时间
                if parsed_date_from or parsed_date_to:
                    # 将 published 规范为无时区以避免比较错误
                    published_dt = result.published.replace(tzinfo=None) if getattr(result.published, 'tzinfo', None) else result.published
                    if parsed_date_from and published_dt < parsed_date_from:
                        continue
                    if parsed_date_to:
                        # 让上限包含整天的论文
                        end_of_day = parsed_date_to.replace(hour=23, minute=59, second=59, microsecond=999999)
                        if published_dt > end_of_day:
                            continue

                paper_info = {
                    "id": result.entry_id.split("/")[-1],  # 提取 arXiv ID
                    "title": result.title,
                    "authors": [author.name for author in result.authors],
                    "summary": result.summary,
                    "published": result.published.isoformat(),
                    "updated": result.updated.isoformat() if result.updated else None,
                    "categories": result.categories,
                    "pdf_url": result.pdf_url,
                    "entry_id": result.entry_id,
                    "doi": result.doi,
                    "journal_ref": result.journal_ref,
                    "comment": result.comment,
                    "search_query": query,
                    "search_timestamp": datetime.now().isoformat()
                }
                papers.append(paper_info)

                if len(papers) >= max_results:
                    break

            self.logger.info(f"搜索完成，返回 {len(papers)} 篇论文（已应用可选过滤）")
            return papers
            
        except Exception as e:
            self.logger.error(f"搜索论文时出错: {e}")
            return []
    
    def download_paper(self, 
                      paper_id: str, 
                      save_metadata: bool = True,
                      overwrite: bool = False) -> Optional[str]:
        """
        下载论文 PDF
        
        Args:
            paper_id: arXiv 论文 ID (如: 2301.07041)
            save_metadata: 是否保存元数据
            overwrite: 是否覆盖已存在的文件
            
        Returns:
            下载的文件路径，失败返回 None
        """
        try:
            # 清理 paper_id，移除可能的前缀
            if paper_id.startswith("http"):
                paper_id = paper_id.split("/")[-1]
            if paper_id.startswith("arxiv:"):
                paper_id = paper_id[6:]
            
            # 检查文件是否已存在
            safe_title = self._get_safe_filename(paper_id)
            filename = f"{paper_id}_{safe_title}.pdf"
            filepath = os.path.join(self.papers_dir, filename)
            
            if os.path.exists(filepath) and not overwrite:
                self.logger.info(f"论文 {paper_id} 已存在，跳过下载")
                return filepath
            
            # 搜索论文获取详细信息
            search = arxiv.Search(id_list=[paper_id])
            paper = next(search.results())
            
            # 生成文件名
            safe_title = self._get_safe_filename(paper.title)
            filename = f"{paper_id}_{safe_title}.pdf"
            filepath = os.path.join(self.papers_dir, filename)
            
            # 下载 PDF
            self.logger.info(f"正在下载论文: {paper.title}")
            paper.download_pdf(dirpath=self.papers_dir, filename=filename)
            
            # 保存元数据
            if save_metadata:
                metadata = {
                    "id": paper_id,
                    "title": paper.title,
                    "authors": [author.name for author in paper.authors],
                    "summary": paper.summary,
                    "published": paper.published.isoformat(),
                    "updated": paper.updated.isoformat() if paper.updated else None,
                    "categories": paper.categories,
                    "pdf_url": paper.pdf_url,
                    "entry_id": paper.entry_id,
                    "doi": paper.doi,
                    "journal_ref": paper.journal_ref,
                    "comment": paper.comment,
                    "downloaded_at": datetime.now().isoformat(),
                    "local_path": filepath,
                    "file_size": os.path.getsize(filepath) if os.path.exists(filepath) else 0
                }
                
                metadata_file = os.path.join(self.metadata_dir, f"{paper_id}.json")
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"论文下载完成: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"下载论文 {paper_id} 时出错: {e}")
            return None
    
    def _get_safe_filename(self, title: str, max_length: int = 50) -> str:
        """生成安全的文件名"""
        # 移除或替换不安全的字符
        safe_chars = []
        for c in title:
            if c.isalnum() or c in (' ', '-', '_'):
                safe_chars.append(c)
            else:
                safe_chars.append('_')
        
        safe_title = ''.join(safe_chars).strip()
        safe_title = safe_title.replace('  ', ' ')  # 替换双空格
        safe_title = safe_title[:max_length].rstrip()
        
        return safe_title
    
    def batch_download(self, 
                      paper_ids: List[str], 
                      delay: float = 1.0,
                      overwrite: bool = False,
                      max_retries: int = 3) -> Dict[str, Union[List[str], List[str]]]:
        """
        批量下载论文
        
        Args:
            paper_ids: 论文 ID 列表
            delay: 下载间隔（秒）
            overwrite: 是否覆盖已存在的文件
            max_retries: 最大重试次数
            
        Returns:
            包含成功和失败列表的字典
        """
        self.logger.info(f"开始批量下载 {len(paper_ids)} 篇论文")
        
        downloaded_files = []
        failed_papers = []
        
        for i, paper_id in enumerate(paper_ids):
            self.logger.info(f"正在下载第 {i+1}/{len(paper_ids)} 篇论文: {paper_id}")
            
            # 重试机制
            for attempt in range(max_retries):
                try:
                    filepath = self.download_paper(paper_id, overwrite=overwrite)
                    if filepath:
                        downloaded_files.append(filepath)
                        break
                    else:
                        if attempt == max_retries - 1:
                            failed_papers.append(paper_id)
                            self.logger.error(f"论文 {paper_id} 下载失败，已达到最大重试次数")
                        else:
                            self.logger.warning(f"论文 {paper_id} 下载失败，正在重试 ({attempt + 1}/{max_retries})")
                            time.sleep(delay * 2)  # 重试时增加延迟
                except Exception as e:
                    if attempt == max_retries - 1:
                        failed_papers.append(paper_id)
                        self.logger.error(f"论文 {paper_id} 下载异常: {e}")
                    else:
                        self.logger.warning(f"论文 {paper_id} 下载异常，正在重试: {e}")
                        time.sleep(delay * 2)
            
            # 添加延迟避免请求过于频繁
            if i < len(paper_ids) - 1:
                time.sleep(delay)
        
        self.logger.info(f"批量下载完成，成功: {len(downloaded_files)}，失败: {len(failed_papers)}")
        
        return {
            "success": downloaded_files,
            "failed": failed_papers
        }
    
    def get_paper_metadata(self, paper_id: str) -> Optional[Dict]:
        """
        获取论文元数据
        
        Args:
            paper_id: arXiv 论文 ID
            
        Returns:
            论文元数据字典
        """
        try:
            # 首先检查本地是否有缓存的元数据
            metadata_file = os.path.join(self.metadata_dir, f"{paper_id}.json")
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            
            # 从 arXiv API 获取
            search = arxiv.Search(id_list=[paper_id])
            paper = next(search.results())
            
            metadata = {
                "id": paper_id,
                "title": paper.title,
                "authors": [author.name for author in paper.authors],
                "summary": paper.summary,
                "published": paper.published.isoformat(),
                "updated": paper.updated.isoformat() if paper.updated else None,
                "categories": paper.categories,
                "pdf_url": paper.pdf_url,
                "entry_id": paper.entry_id,
                "doi": paper.doi,
                "journal_ref": paper.journal_ref,
                "comment": paper.comment,
                "fetched_at": datetime.now().isoformat()
            }
            
            return metadata
            
        except Exception as e:
            self.logger.error(f"获取论文元数据时出错: {e}")
            return None
    
    def list_downloaded_papers(self) -> List[Dict]:
        """
        列出已下载的论文
        
        Returns:
            已下载论文的元数据列表
        """
        papers = []
        
        for filename in os.listdir(self.metadata_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.metadata_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                        papers.append(metadata)
                except Exception as e:
                    self.logger.warning(f"读取元数据文件 {filename} 时出错: {e}")
        
        # 按下载时间排序
        papers.sort(key=lambda x: x.get('downloaded_at', ''), reverse=True)
        
        return papers
    
    def get_download_stats(self) -> Dict[str, Any]:
        """获取下载统计信息"""
        try:
            papers = self.list_downloaded_papers()
            
            total_papers = len(papers)
            total_size = sum(paper.get('file_size', 0) for paper in papers)
            
            # 按分类统计
            categories = {}
            for paper in papers:
                for category in paper.get('categories', []):
                    categories[category] = categories.get(category, 0) + 1
            
            # 按年份统计
            years = {}
            for paper in papers:
                published = paper.get('published')
                if published:
                    year = published[:4]
                    years[year] = years.get(year, 0) + 1
            
            return {
                "total_papers": total_papers,
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "categories": categories,
                "years": years,
                "last_download": papers[0].get('downloaded_at') if papers else None
            }
            
        except Exception as e:
            self.logger.error(f"获取下载统计信息失败: {e}")
            return {}
    
    def cleanup_orphaned_files(self) -> Dict[str, List[str]]:
        """
        清理孤立的文件（PDF存在但元数据不存在，或相反）
        
        Returns:
            清理结果
        """
        try:
            self.logger.info("开始清理孤立文件...")
            
            # 获取所有PDF文件
            pdf_files = set()
            for filename in os.listdir(self.papers_dir):
                if filename.endswith('.pdf'):
                    pdf_files.add(filename)
            
            # 获取所有元数据文件
            metadata_files = set()
            for filename in os.listdir(self.metadata_dir):
                if filename.endswith('.json'):
                    metadata_files.add(filename.replace('.json', '.pdf'))
            
            # 找出孤立的文件
            orphaned_pdfs = pdf_files - metadata_files
            orphaned_metadata = metadata_files - pdf_files
            
            # 清理孤立的PDF文件
            cleaned_pdfs = []
            for pdf_file in orphaned_pdfs:
                try:
                    os.remove(os.path.join(self.papers_dir, pdf_file))
                    cleaned_pdfs.append(pdf_file)
                    self.logger.info(f"已删除孤立的PDF文件: {pdf_file}")
                except Exception as e:
                    self.logger.warning(f"删除PDF文件失败: {pdf_file}, 错误: {e}")
            
            # 清理孤立的元数据文件
            cleaned_metadata = []
            for metadata_file in orphaned_metadata:
                try:
                    os.remove(os.path.join(self.metadata_dir, metadata_file.replace('.pdf', '.json')))
                    cleaned_metadata.append(metadata_file)
                    self.logger.info(f"已删除孤立的元数据文件: {metadata_file}")
                except Exception as e:
                    self.logger.warning(f"删除元数据文件失败: {metadata_file}, 错误: {e}")
            
            self.logger.info(f"清理完成，删除PDF: {len(cleaned_pdfs)}，删除元数据: {len(cleaned_metadata)}")
            
            return {
                "cleaned_pdfs": list(cleaned_pdfs),
                "cleaned_metadata": list(cleaned_metadata)
            }
            
        except Exception as e:
            self.logger.error(f"清理孤立文件失败: {e}")
            return {"cleaned_pdfs": [], "cleaned_metadata": []}


# 全局增强的 arXiv 工具实例
arxiv_utils = ArxivUtils()

# 向后兼容别名
EnhancedArxivClient = ArxivUtils
enhanced_arxiv_client = arxiv_utils
