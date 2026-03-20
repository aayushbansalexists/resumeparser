import os
import tempfile
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from parser.extractor import extract_text
from parser.nlp import parse_resume
from parser.vision import file_to_b64_images
from parser.ollama_parser import ollama_parse, OLLAMA_HOST

OLLAMA_ENABLED = os.getenv("OLLAMA_ENABLED", "true").lower() == "true"
ALLOWED = {".pdf", ".docx", ".rtf", ".txt"}

app = FastAPI(
    title="Resume Parser API",
    version="3.0.0",
    description=(
        "Ollama vision LLM with full resume text injected into prompt. "
        "Fallback: spaCy NER + regex. Supports PDF, DOCX, RTF, TXT."
    ),
)


async def _save_upload(file: UploadFile) -> tuple[str, str]:
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported type '{suffix}'. Allowed: {ALLOWED}")
    content = await file.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(content); tmp.close()
    return tmp.name, suffix


async def _save_url(url: str) -> tuple[str, str]:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except Exception as e:
        raise HTTPException(400, f"Failed to fetch URL: {e}")
    suffix = os.path.splitext(url.split("?")[0])[1].lower()
    if suffix not in ALLOWED:
        ct = resp.headers.get("content-type", "")
        suffix = ".pdf" if "pdf" in ct else (".docx" if "openxml" in ct else ".pdf")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(resp.content); tmp.close()
    return tmp.name, suffix


@app.post("/parse", summary="Parse resume — Ollama vision+text → spaCy fallback")
async def parse_endpoint(
    file: Optional[UploadFile] = File(None),
    url:  Optional[str]        = Form(None),
):
    if file and file.filename:
        tmp_path, suffix = await _save_upload(file)
    elif url:
        tmp_path, suffix = await _save_url(url)
    else:
        raise HTTPException(422, "Provide either a `file` upload or a `url` form field.")

    try:
        text = extract_text(tmp_path, suffix)

        result = None

        if OLLAMA_ENABLED:
            try:
                images = file_to_b64_images(tmp_path, suffix)
                result = await ollama_parse(images, text=text)
            except Exception as e:
                print(f"[Ollama] failed ({type(e).__name__}: {e}), using spaCy fallback")

        if result is None:
            if not text or not text.strip():
                raise HTTPException(422, "Could not extract any text from the document.")
            result = parse_resume(text)

        return JSONResponse(content=result)

    finally:
        os.unlink(tmp_path)


@app.get("/health", include_in_schema=False)
def health():
    import httpx as _hx
    ollama_ok = False
    try:
        r = _hx.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        ollama_ok = r.status_code == 200
    except Exception:
        pass
    return {"status": "ok", "ollama": ollama_ok, "ollama_enabled": OLLAMA_ENABLED}
