import base64
import json
from pathlib import Path
from urllib import request

from app.config import REQUEST_TIMEOUT_SEC


def _image_data_url(image_path: str) -> str:
    image_bytes = Path(image_path).read_bytes()
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    suffix = Path(image_path).suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _extract_text(resp_json: dict) -> str:
    try:
        return resp_json["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(resp_json)


def _post_json(url: str, headers: dict, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers=headers, method="POST")
    with request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body)


def call_model(model_cfg: dict, user_prompt: str, image_path: str) -> str:
    provider = model_cfg["provider"]
    if provider == "openai_compatible":
        return _call_openai_compatible(model_cfg, user_prompt, image_path)
    if provider == "glm":
        return _call_glm(model_cfg, user_prompt, image_path)
    raise ValueError(f"Unsupported provider: {provider}")


def _build_payload(model_cfg: dict, user_prompt: str, image_path: str) -> dict:
    return {
        "model": model_cfg["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                ],
            }
        ],
        "temperature": 0,
    }


def _call_openai_compatible(model_cfg: dict, user_prompt: str, image_path: str) -> str:
    url = model_cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {model_cfg['api_key']}",
        "Content-Type": "application/json",
    }
    return _extract_text(_post_json(url, headers, _build_payload(model_cfg, user_prompt, image_path)))


def _call_glm(model_cfg: dict, user_prompt: str, image_path: str) -> str:
    headers = {
        "Authorization": f"Bearer {model_cfg['api_key']}",
        "Content-Type": "application/json",
    }
    return _extract_text(_post_json(model_cfg["base_url"], headers, _build_payload(model_cfg, user_prompt, image_path)))
