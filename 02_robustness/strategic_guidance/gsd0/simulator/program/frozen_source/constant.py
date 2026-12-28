PLATFORM = str
API_KEY_MAP = {}
BASE_URL_MAP = {}
MODEL_EXTRA_BODY_RULES = [{'platforms': ['shubiaobiao', 'siliconflow'], 'model_contains': ['qwen3'], 'extra_body': {'enable_thinking': False}}, {'platforms': ['zhipu', 'shubiaobiao'], 'model_contains': ['glm-4.7'], 'extra_body': {'thinking': {'type': 'disabled'}}}]
