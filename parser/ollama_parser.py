
import json
import os
import re
from typing import List, Optional

import httpx

OLLAMA_HOST    = os.getenv("OLLAMA_HOST",    "http://localhost:11434")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",   "gemma3")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "700"))

_PROMPT_TEMPLATE = """You are a resume data extractor.

You have been given:
1. The resume as image(s) — use this for layout, formatting, and any text the extractor missed.
2. The raw extracted text of the resume (below) — use this as the primary source of truth.

--- EXTRACTED RESUME TEXT START ---
{text}
--- EXTRACTED RESUME TEXT END ---

Using BOTH sources above, extract the fields and return ONLY a single valid JSON object.
No markdown, no code fences, no explanation — just the JSON.

Required schema:
{{
  "name":           "Full Name or null",
  "email":          "email or null",
  "phone":          "phone or null",
  "location":       "City, Country or null",
  "skills":         ["skill1", "skill2"],
  "education":      ["Degree at Institution, Year"],
  "experience":     [{{"title": "Role at Company", "dates": "Start – End"}}],
  "certifications": ["cert1"]
}}

Use null for missing fields. Arrays may be empty [].
Return ONLY the JSON object."""


def _build_prompt(text: Optional[str]) -> str:
    clean = (text or "").strip() or "(no text extracted — rely on images only)"
    return _PROMPT_TEMPLATE.format(text=clean)


def _extract_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model output: {raw[:300]!r}")
    return json.loads(match.group())


def _validate(data: dict) -> dict:
    defaults = {
        "name": None, "email": None, "phone": None, "location": None,
        "skills": [], "education": [], "experience": [], "certifications": [],
    }
    for k, v in defaults.items():
        if k not in data:
            data[k] = v
        elif isinstance(v, list) and not isinstance(data[k], list):
            data[k] = [data[k]] if data[k] else []
    return data


async def ollama_parse(b64_images: List[str], text: Optional[str] = None) -> dict:
    
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{
            "role":    "user",
            "content": _build_prompt(text),
            "images":  b64_images,
        }],
        "stream":  False,
        "format":  "json",
        "options": {"temperature": 0.05},
    }

    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
        resp = await client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()

    content = resp.json()["message"]["content"]
    return _validate(_extract_json(content))
