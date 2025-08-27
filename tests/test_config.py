#!/usr/bin/env python3
"""
配置包测试脚本
用于测试 Config 类的功能是否正常
"""

import asyncio
import os
import sys
from pathlib import Path

from src.config.config import Config

# 添加当前目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent))



async def test_basic_config():
    """测试基础配置"""
    print("🧪 测试基础配置...")

    # 创建配置实例
    config = Config()

    # 测试基础属性
    assert hasattr(config, 'lightrag_log_level')
    assert hasattr(config, 'enable_logging')
    assert hasattr(config, 'working_dir')

    print("✅ 基础配置测试通过")


async def test_model_config():
    """测试模型配置"""
    print("🧪 测试模型配置...")

    config = Config()

    # 测试模型配置
    assert hasattr(config, 'llm_model_name')
    assert hasattr(config, 'llm_host')
    assert hasattr(config, 'embedding_model')
    assert hasattr(config, 'embedding_host')
    assert hasattr(config, 'reranker_enabled')
    assert hasattr(config, 'vision_model')

    # 检查默认值
    assert config.llm_model_name == "qwen2.5-coder:7b"
    assert config.llm_host == "http://localhost:11434/v1"
    assert config.embedding_model == "bge-m3:latest"

    print("✅ 模型配置测试通过")


async def test_path_config():
    """测试路径配置"""
    print("🧪 测试路径配置...")

    config = Config()

    # 测试路径配置
    assert hasattr(config, 'papers_output_dir')
    assert hasattr(config, 'minery_output_dir')
    assert hasattr(config, 'metadata_output_dir')
    assert hasattr(config, 'log_dir')

    # 检查目录是否存在
    assert Path(config.working_dir).exists()
    assert Path(config.papers_output_dir).exists()
    assert Path(config.minery_output_dir).exists()
    assert Path(config.metadata_output_dir).exists()
    assert Path(config.log_dir).exists()

    print("✅ 路径配置测试通过")


async def test_processing_config():
    """测试处理配置"""
    print("🧪 测试处理配置...")

    config = Config()

    # 测试处理配置
    assert hasattr(config, 'chunk_size')
    assert hasattr(config, 'chunk_overlap')
    assert hasattr(config, 'max_workers')
    assert hasattr(config, 'supported_extensions')

    # 检查默认值
    assert config.chunk_size == 512
    assert config.chunk_overlap == 50
    assert config.max_workers == 4
    assert ".pdf" in config.supported_extensions

    print("✅ 处理配置测试通过")


async def test_function_generation():
    """测试函数生成"""
    print("🧪 测试函数生成...")

    config = Config()

    # 测试LLM函数生成
    llm_func = config.get_llm_model_func()
    assert callable(llm_func)
    print("✅ LLM函数生成测试通过")

    # 测试Embedding函数生成
    embedding_func_obj = config.get_embedding_func()
    assert hasattr(embedding_func_obj, 'func')
    assert callable(embedding_func_obj.func)
    print("✅ Embedding函数生成测试通过")

    # 测试重排函数生成
    rerank_func = config.get_rerank_func()
    if config.reranker_enabled:
        assert callable(rerank_func)
        print("✅ 重排函数生成测试通过")
    else:
        assert rerank_func is None
        print("✅ 重排函数禁用测试通过")

    # 测试视觉函数生成
    vision_func = config.get_vision_model_func()
    assert callable(vision_func)
    print("✅ 视觉函数生成测试通过")


async def test_lightrag_config():
    """测试LightRAG配置生成"""
    print("🧪 测试LightRAG配置生成...")

    config = Config()

    lightrag_config = config.get_lightrag_config()

    # 检查配置字典结构
    assert 'working_dir' in lightrag_config
    assert 'llm_model_func' in lightrag_config
    assert 'llm_model_name' in lightrag_config
    assert 'embedding_func' in lightrag_config
    assert 'rerank_model_func' in lightrag_config

    # 检查函数是否可调用
    assert callable(lightrag_config['llm_model_func'])
    assert hasattr(lightrag_config['embedding_func'], 'func')
    assert callable(lightrag_config['embedding_func'].func)

    print("✅ LightRAG配置生成测试通过")


async def test_environment_variables():
    """测试环境变量覆盖"""
    print("🧪 测试环境变量覆盖...")

    # 设置测试环境变量
    os.environ['LLM_MODEL'] = 'test-model:7b'
    os.environ['LLM_BINDING_HOST'] = 'http://test-host:8080/v1'
    os.environ['EMBEDDING_MODEL'] = 'test-embedding'
    os.environ['RERANKER_ENABLED'] = 'false'

    # 重新创建配置实例以加载新环境变量
    config = Config()

    # 检查环境变量是否生效
    assert config.llm_model_name == 'test-model:7b'
    assert config.llm_host == 'http://test-host:8080/v1'
    assert config.embedding_model == 'test-embedding'
    assert config.reranker_enabled == False

    # 清理测试环境变量
    del os.environ['LLM_MODEL']
    del os.environ['LLM_BINDING_HOST']
    del os.environ['EMBEDDING_MODEL']
    del os.environ['RERANKER_ENABLED']

    print("✅ 环境变量覆盖测试通过")


async def run_all_tests():
    """运行所有测试"""
    print("🚀 开始配置包测试")
    print("=" * 50)

    try:
        await test_basic_config()
        await test_model_config()
        await test_path_config()
        await test_processing_config()
        await test_function_generation()
        await test_lightrag_config()
        await test_environment_variables()

        print("\n🎉 所有测试通过！")
        print("✅ 配置包功能正常")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = asyncio.run(run_all_tests())
    sys.exit(0 if success else 1)