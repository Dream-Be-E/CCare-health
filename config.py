import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().with_name(".env"))
class Config:
    """CCare 个人健康辅助平台配置项"""

    # 大模型接口密钥（统一使用 LLM_API_KEY）
    LLM_API_KEY = os.getenv("LLM_API_KEY", "")
    # NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")

    # 模型配置
    MODEL_NAME = os.getenv("LLM_MODEL", "qwen-plus")
    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    MAX_TOKENS = 4096
    TEMPERATURE = 0.5

    # QwenClient 兼容属性（底层调用时使用）
    QWEN_BASE_URL = LLM_BASE_URL

    # 重试配置
    MAX_RETRIES = 3
    INITIAL_RETRY_DELAY = 1.0
    MAX_RETRY_DELAY = 60.0

    # 限流配置
    RATE_LIMIT_CALLS_PER_MINUTE = 10

    # 检索参数
    PUBMED_MAX_RESULTS = 20
    CLINICAL_TRIALS_MAX_RESULTS = 10
    SPECIALIST_SEARCH_RADIUS_MILES = 50

    # 系统提示词
    SYSTEM_PROMPT = """You are CCare AI, an expert medical assistant specializing in rare disease diagnosis support.
    You help patients aggregate their symptoms, search medical literature, and connect with specialists.
    Always maintain a compassionate, clear, and professional tone. Never provide definitive diagnoses - only suggestions for discussion with healthcare providers."""
