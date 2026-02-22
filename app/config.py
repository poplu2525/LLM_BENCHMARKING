import os

# Keep everything simple + hardcoded for quick usage.

OUTPUT_FILE = "outputs/results.json"
REQUEST_TIMEOUT_SEC = 120
MAX_SAMPLES_PER_TASK = 1000

TASK_FILES = {
    "ocr": "datasets/ocr.jsonl",
    "grounding": "datasets/grounding.jsonl",
    "table_extraction": "datasets/table_extraction.jsonl",
    "kv_extraction": "datasets/kv_extraction.jsonl",
    "entity_extraction": "datasets/entity_extraction.jsonl",
    "doc_understanding": "datasets/doc_understanding.jsonl",
}

TASK_PROMPTS = {
    "ocr": "Return only extracted text.",
    "grounding": "Return JSON only: {\"bbox\":[x1,y1,x2,y2]}.",
    "table_extraction": "Return JSON only representing table rows/columns.",
    "kv_extraction": "Return JSON only with requested key-value pairs.",
    "entity_extraction": "Return JSON only with entities.",
    "doc_understanding": "Answer briefly and directly.",
}

# API-only model setup.
# "provider" supports: openai_compatible, glm
MODELS = [
    {
        "name": "qwen3-vl-api",
        "provider": "openai_compatible",
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-vl-max-latest",
        "api_key": os.getenv("QWEN_API_KEY", ""),
    },
    {
        "name": "glm-4.6v-api",
        "provider": "glm",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        "model": "glm-4.5v",
        "api_key": os.getenv("GLM_API_KEY", ""),
    },
    {
        "name": "openai-gpt-4o-mini",
        "provider": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    },
]
