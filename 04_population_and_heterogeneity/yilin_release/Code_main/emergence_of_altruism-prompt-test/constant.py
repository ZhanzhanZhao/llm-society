import os
from typing import Literal

# Define the type of the platform
PLATFORM = Literal['openai', 'siliconflow', 'deepseek', 'zhipu', 'aliyun', 'shubiaobiao', 'mpxapi']

# Define the API key environment variables 
# Support list of keys for rotation
API_KEY_MAP = dict(
    openai=os.getenv("OPENAI_API_KEY"),
    siliconflow=os.getenv("SILICONFLOW_API_KEY"),
    deepseek=os.getenv("DEEPSEEK_API_KEY"),
    zhipu=os.getenv("ZHIPU_API_KEY"),
    aliyun=os.getenv("ALIYUN_API_KEY"),
    Moonshot=os.getenv("MOONSHOT_API_KEY"),
    shubiaobiao=os.getenv("SHUBIAOBIAO_API_KEY"),
    google=os.getenv("GOOGLE_API_KEY"),
    mpxapi=os.getenv("MPXAPI_API_KEY"),
)

# Define the base URL for each platform
BASE_URL_MAP = dict(
    openai=os.getenv("OPENAI_BASE_URL"),
    siliconflow=os.getenv("SILICONFLOW_BASE_URL"),
    deepseek=os.getenv("DEEPSEEK_BASE_URL"),
    zhipu=os.getenv("ZHIPU_BASE_URL"),
    aliyun=os.getenv("ALIYUN_BASE_URL"),
    Moonshot=os.getenv("MOONSHOT_BASE_URL"),
    shubiaobiao=os.getenv("SHUBIAOBIAO_BASE_URL"),
    google=os.getenv("GOOGLE_BASE_URL"),
    mpxapi=os.getenv("MPXAPI_BASE_URL"),
)

# Model to Platform Mapping
# Used by run_pipeline.py to automatically select platform
MODEL_PLATFORM_MAPPING = {
    'o1-mini': 'shubiaobiao',
    'o3-mini': 'shubiaobiao',
    'o1': 'shubiaobiao',
    'o3': 'shubiaobiao',
    'gpt-4o-mini': 'shubiaobiao',
    'gpt-4o': 'shubiaobiao',
    'gemini-2.5-pro': 'shubiaobiao',
    'gemini-3-pro-preview': 'shubiaobiao',
    'Qwen/Qwen2.5-7B-Instruct': 'siliconflow',
    'Pro/Qwen/Qwen2.5-7B-Instruct': 'siliconflow',
    'Qwen/Qwen3-Next-80B-A3B-Instruct': 'siliconflow',
    'deepseek-chat': 'deepseek',
    # Prefer shubiaobiao: local deepseek API key is unset; model exists on shubiaobiao.
    'deepseek-reasoner': 'shubiaobiao',
    'kimi-k2-thinking': 'Moonshot',
    'qwen2.5-7b-instruct': 'shubiaobiao',
    'qwen2.5-14b-instruct': 'shubiaobiao',
    'qwen2.5-32b-instruct': 'shubiaobiao',
    'qwen2.5-72b-instruct': 'shubiaobiao',
    'qwen3-4b': 'shubiaobiao',
    'qwen3-8b': 'shubiaobiao',
    'qwen3-14b': 'shubiaobiao',
    'qwen3-32b': 'shubiaobiao',
    'GLM-5.1': 'zhipu',
    'glm-5': 'shubiaobiao',
    'glm-4.7': 'zhipu',
    'claude-sonnet-4-20250514': 'shubiaobiao',
    'claude-sonnet-4-20250514-thinking': 'shubiaobiao',
    'claude-sonnet-4-5-20250929': 'shubiaobiao',
    'claude-sonnet-4-5-20250929-thinking': 'shubiaobiao',
    'claude-sonnet-4-6': 'shubiaobiao',
    'claude-sonnet-4-6-thinking': 'shubiaobiao',
    'claude-opus-4-8': 'mpxapi',
    'gpt-5.6-luna': 'mpxapi',
    'gpt-5.6-terra': 'mpxapi',
    'gpt-5.6-sol': 'mpxapi',
}

# Extra request body compatibility rules for OpenAI-compatible providers.
# The OpenAI SDK sends these entries as additional JSON fields via `extra_body`.
# Qwen3 / GLM-4.7 may default to thinking mode, but this project uses non-streaming
# structured responses, so thinking must be disabled explicitly.
MODEL_EXTRA_BODY_RULES = [
    {
        "platforms": ["shubiaobiao", "siliconflow"],
        "model_contains": ["qwen3"],
        "extra_body": {"enable_thinking": False},
    },
    {
        "platforms": ["zhipu", "shubiaobiao"],
        "model_contains": ["glm-4.7"],
        "extra_body": {"thinking": {"type": "disabled"}},
    },
]

MODEL_LIST = {
    'openai': [
        'gpt-4o-mini',
        'gpt-4o',
    ],
    'siliconflow': [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-8B-Instruct",
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        "Pro/Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
        "Qwen/Qwen2.5-32B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "Pro/meta-llama/Meta-Llama-3.1-8B-Instruct",
        "meta-llama/Meta-Llama-3.1-70B-Instruct",
        "meta-llama/Meta-Llama-3.1-405B-Instruct",
        "BAAI/bge-m3",
        "deepseek-ai/DeepSeek-V2.5",
        "Pro/moonshotai/Kimi-K2-Thinking",
        "Qwen/Qwen3-235B-A22B-Thinking-2507",
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        "Qwen/Qwen3-Next-80B-A3B-Thinking",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-235B-A22B"
    ],
    'deepseek': [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    'zhipu': [
        "GLM-5.1",
        "GLM-5",
        "GLM-4.7",
    ],
    'aliyun': [],
    'shubiaobiao':[
        "qwen2.5-7b-instruct",
        "qwen2.5-32b-instruct",
        "gpt-4o-mini",
        "o1-mini",
        "o3-mini",
        "gemini-2.5-pro",
        "o1",
        "o3",
        "gemini-3-pro-preview",
        "gpt-5.2",
        "qwen2.5-7b",
        "qwen3-4b",
        "qwen3-8b",
        "qwen3-14b",
        "qwen3-32b",
        "glm-5",
        "glm-4.7",
        "deepseek-reasoner",
        "claude-sonnet-4-6",
        "claude-sonnet-4-6-thinking",
    ],
    'Moonshot': [
        "kimi-k2-thinking"
    ],
    'google':[
        'gemini-2.5-pro',
        'gemini-3-pro-preview'
    ],
    'mpxapi':[
        'o3-mini',
        'gpt-5.6-luna',
        'gpt-5.6-terra',
        'gpt-5.6-sol',
        'claude-opus-4-8'

    ]
}