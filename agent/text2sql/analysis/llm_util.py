"""
LLM 工具模块 - 用于获取和配置 LLM 实例
支持 OpenAI、DeepSeek 等兼容 OpenAI API 的模型
"""
import os
from typing import Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


def get_llm(model_name: Optional[str] = None, temperature: float = 0.0):
    """
    获取 LLM 实例
    
    Args:
        model_name: 模型名称，默认从环境变量 LLM_MODEL 读取
        temperature: 温度参数，控制输出的随机性
        
    Returns:
        LLM 实例
        
    Raises:
        ImportError: 如果未安装 langchain 相关库
        ValueError: 如果未配置必要的环境变量
        
    环境变量配置：
        LLM_MODEL: 模型名称（如 deepseek-chat, gpt-4o-mini）
        LLM_API_KEY: API 密钥
        LLM_BASE_URL: API 基础 URL
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "请安装 langchain-openai: pip install langchain-openai"
        )
    
    # 从环境变量读取配置
    model_name = model_name or os.getenv("LLM_MODEL", "deepseek-chat")
    api_key = os.getenv("LLM_API_KEY","sk-7e70f1dfa5c64a959110c6bea1fe07a7")
    base_url = os.getenv("LLM_BASE_URL","https://api.deepseek.com")
    
    if not api_key:
        raise ValueError(
            "请设置环境变量 LLM_API_KEY 或在 .env 文件中配置"
        )
    
    if not base_url:
        raise ValueError(
            "请设置环境变量 LLM_BASE_URL 或在 .env 文件中配置"
        )
    
    # 创建 LLM 实例
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )
    
    return llm

