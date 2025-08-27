"""
配置管理模块
提供统一的配置管理，包括默认的环境变量、模型配置、路径配置等

说明：配置模块的职责仅仅只有注入参数 和 初始化日志系统
    此处关于rag的默认配置也放在这里的，方便初始话，然后这里会加点设计模式，不然初始化过于麻烦了

    此处关于lightrag用不了pip引入，只能直接把包复制过来了

    TODO:后续可以把初始化日志系统也单拎出来，现在没有必要
"""

# 这里就是保证lightrag能够正常运行而已，这里实际配置特别复杂

import os
import logging
import logging.config
from pathlib import Path
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class Config:
    """配置管理类，专注于参数配置和日志初始化"""

    def __init__(self):
        """初始化配置"""
        self._load_config()
        self._setup_logging()

    def _load_config(self):
        """加载所有配置项"""
        # 基础日志配置
        self.lightrag_log_level = os.getenv("LIGHTRAG_LOG_LEVEL", "INFO")
        self.enable_logging = os.getenv("LIGHTRAG_ENABLE_LOGGING", "true").lower() == "true"

        # LightRAG 基础配置
        self.working_dir = os.getenv("LIGHTRAG_WORKING_DIR", "./rag_storage")
        self.verbose_debug = os.getenv("VERBOSE_DEBUG", "false").lower() == "true"

        # LLM 配置
        self.llm_model_name = os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
        self.llm_binding_host = os.getenv("LLM_BINDING_HOST", "http://localhost:11434/v1")
        self.llm_api_key= os.getenv("LLM_API_KEY", "API-KEY")
        self.llm_timeout = int(os.getenv("LLM_TIMEOUT", "300"))
        self.llm_num_ctx = int(os.getenv("LLM_NUM_CTX", "8192"))
        self.summary_max_tokens = int(os.getenv("SUMMARY_MAX_TOKENS", "8192"))

        # Embedding 配置
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "bge-m3:latest")
        self.embedding_binding_host = os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434/v1")
        self.embedding_api_key = os.getenv("EMBEDDING_API_KEY", "")
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "1024"))
        self.max_embed_tokens = int(os.getenv("MAX_EMBED_TOKENS", "8192"))

        # Reranker 配置
            # ollama实际是用不了这个的
        self.reranker_model = os.getenv("RERANKER_MODEL", "bge-reranker-v2-m3:latest")
        self.reranker_host = os.getenv("RERANKER_BINDING_HOST", "http://localhost:11434/v1")
        self.reranker_api_key = os.getenv("RERANKER_API_KEY","API-KEY")
            # 此处涉及实际的api-key，所以不想显示
        self.reranker_enabled = os.getenv("RERANKER_ENABLED", "true").lower() == "true"

        # Vision 配置
        self.vision_model = os.getenv("VISION_MODEL", "llava:latest")
        self.vision_host = os.getenv("VISION_BINDING_HOST", "http://localhost:11434/v1")
        self.vision_api_key = os.getenv("VISION_API_KEY", "API-KEY")

        # 处理参数配置
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "512"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        self.max_workers = int(os.getenv("MAX_WORKERS", "4"))

        # 支持的文件扩展名
        # extensions = os.getenv("SUPPORTED_EXTENSIONS",
        #                        ".pdf,.docx,.pptx,.txt,.png,.jpg,.jpeg,.tiff,.bmp,.gif")
        # self.supported_extensions = [ext.strip() for ext in extensions.split(",")]

        # 路径配置
        self.papers_output_dir = os.getenv("PAPERS_OUTPUT_DIR", "./data/papers/")
        self.minery_output_dir = os.getenv("MINERY_OUTPUT_DIR", "./data/papers/minery-output")
        self.metadata_output_dir = os.getenv("METADATA_OUTPUT_DIR", "./data/metadata")
        self.log_dir = os.getenv("LOG_DIR", "./logs")
        self.log_max_bytes = int(os.getenv("LOG_MAX_BYTES", "10485760"))
        self.log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", "5"))

        # 确保目录存在
        self._ensure_directories()

    def _ensure_directories(self):
        """确保必要的目录存在"""
        directories = [
            self.working_dir,
            self.papers_output_dir,
            self.minery_output_dir,
            self.metadata_output_dir,
            self.log_dir
        ]

        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

    def _setup_logging(self):
        """设置日志配置"""
        if not self.enable_logging:
            logging.disable(logging.CRITICAL)
            return

        # 重置现有处理器
        for logger_name in ["uvicorn", "uvicorn.access", "uvicorn.error", "lightrag"]:
            logger_instance = logging.getLogger(logger_name)
            logger_instance.handlers = []
            logger_instance.filters = []

        # 日志文件路径
        log_file_path = Path(self.log_dir) / "lightrag.log"

        # 配置日志系统
        logging.config.dictConfig({
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(levelname)s: %(message)s",
                },
                "detailed": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                },
            },
            "handlers": {
                "console": {
                    "formatter": "default",
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stderr",
                },
                "file": {
                    "formatter": "detailed",
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": str(log_file_path),
                    "maxBytes": self.log_max_bytes,
                    "backupCount": self.log_backup_count,
                    "encoding": "utf-8",
                },
            },
            "loggers": {
                "lightrag": {
                    "handlers": ["console", "file"],
                    "level": self.lightrag_log_level,
                    "propagate": False,
                },
                "__main__": {
                    "handlers": ["console", "file"],
                    "level": self.lightrag_log_level,
                    "propagate": False,
                },
            },
        })

        # 设置第三方库的日志级别
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)

        print(f"日志文件路径: {log_file_path}")


# 全局配置实例
config = Config()