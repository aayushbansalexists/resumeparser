import json
import os
import re
from typing import List, Optional

import httpx

OLLAMA_HOST    = os.getenv("OLLAMA_HOST",    "http://localhost:11434")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",   "gemma3")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "700"))

_SCHEMA = {
    "type": "object",
    "properties": {
        "name":     {"type": ["string", "null"]},
        "email":    {"type": ["string", "null"]},
        "phone":    {"type": ["string", "null"]},
        "location": {"type": ["string", "null"]},
        "skills": {
            "type": "array",
            "items": {"type": "string"}
        },
        "education": {
            "type": "array",
            "items": {"type": "string"}
        },
        "experience": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "dates": {"type": ["string", "null"]}
                },
                "required": ["title", "dates"]
            }
        },
        "projects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":        {"type": "string"},
                    "description": {"type": ["string", "null"]}
                },
                "required": ["name"]
            }
        },
        "certifications": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": ["name", "email", "phone", "location", "skills", "education", "experience", "projects", "certifications"]
}

_PROMPT_TEMPLATE = """You are a resume data extractor. Extract information from the resume and return a JSON object.

Rules:
- Use the extracted text as the primary source; use images only to resolve ambiguity or recover missed text.
- Skills must be atomic single items. Extract every skill, language, and tool listed across ALL skill subsections (Languages, AI/ML, DevOps, Data Analysis, Specialized Computing, Systems & Tools, Mathematics, etc.). For entries like "GPU Programming (Bend, CUDA)", discard the label and extract each item inside the parentheses as a separate skill: "Bend", "CUDA".
- Experience contains actual jobs, internships, formal roles, and leadership positions (e.g. a club lead, ambassador, captain). Do not put projects here.
- Leadership Experience sections in a resume belong in "experience", not "projects".
- Projects go in the "projects" array. Only entries from "Project Experience" or similar sections belong here.
- Education must include the institution and use the graduation or end year, not the start year: "B.Tech Computer Science at KIIT, 2027".
- Location means the candidate's personal home city or address explicitly stated as such. A university name or employer city is not a location. If no personal address is listed, use null.
- If a field is missing, use null for strings or [] for arrays. Never invent data.
- Dates format: "Jan 2022 – Mar 2024" or "2020 – Present".

Example — atomizing a parenthetical skill group:
  Input:  "GPU Programming (Bend, CUDA)"
  Output skills: ["Bend", "CUDA"]    ← discard the label entirely

Example experience entry:
  Input:  "Senior Backend Engineer — Stripe, Inc. | March 2021 – Present"
  Output: {{"title": "Senior Backend Engineer at Stripe", "dates": "March 2021 – Present"}}

Example leadership entry (goes in experience, not projects):
  Input:  "Technical Lead, Microsoft Learn Student Ambassadors, KIIT Chapter | Mar 2024 – Present"
  Output: {{"title": "Technical Lead at Microsoft Learn Student Ambassadors KIIT", "dates": "Mar 2024 – Present"}}

Example project entry:
  Input:  "ResumeParser — Built a FastAPI service that parses PDF resumes using LLMs."
  Output: {{"name": "ResumeParser", "description": "Built a FastAPI service that parses PDF resumes using LLMs."}}

  
THESE WERE JUST EXAMPLES. DO NOT USE THEM IN YOUR FINAL ANSWER. ALWAYS EXTRACT FROM THE RESUME TEXT PROVIDED BELOW, AND NEVER HALLUCINATE OR INVENT INFORMATION.

--- EXTRACTED RESUME TEXT ---
{text}
--- END ---

Return only a single JSON object. No markdown, no explanation."""



def _build_prompt(text: Optional[str]) -> str:
    clean = (text or "").strip() or "(no text extracted — rely on images only)"
    return _PROMPT_TEMPLATE.format(text=clean)


_NA_STRINGS = {"n/a", "none", "null", "not applicable", "-", ""}


def _extract_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model output: {raw[:300]!r}")
    return json.loads(match.group())


def _validate(data: dict) -> dict:
    defaults = {
        "name": None, "email": None, "phone": None, "location": None,
        "skills": [], "education": [], "experience": [], "projects": [], "certifications": [],
    }
    for k, v in defaults.items():
        if k not in data:
            data[k] = v
        elif isinstance(v, list):
            if not isinstance(data[k], list):
                data[k] = [data[k]] if data[k] else []
            data[k] = [
                item for item in data[k]
                if not (isinstance(item, str) and item.strip().lower() in _NA_STRINGS)
            ]
        elif v is None:
            if isinstance(data[k], str) and data[k].strip().lower() in _NA_STRINGS:
                data[k] = None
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
        "format":  _SCHEMA,
        "options": {"temperature": 0.05},
    }

    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
        resp = await client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()

    content = resp.json()["message"]["content"]
    return _validate(_extract_json(content))
