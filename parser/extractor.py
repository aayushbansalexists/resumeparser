import os
from pathlib import Path


def extract_text(filepath: str, suffix: str) -> str:
    suffix = suffix.lower()
    if suffix == ".pdf":
        return _from_pdf(filepath)
    elif suffix in (".docx",):
        return _from_docx(filepath)
    elif suffix == ".rtf":
        return _from_rtf(filepath)
    else:                          # .txt or unknown
        return Path(filepath).read_text(errors="ignore")


def _from_pdf(path: str) -> str:
    from pdfminer.high_level import extract_text as pdf_extract
    text = pdf_extract(path)
    if text and len(text.strip()) > 80:
        return text
    return _ocr_pdf(path)


def _ocr_pdf(path: str) -> str:
    from pdf2image import convert_from_path
    import pytesseract
    pages = convert_from_path(path, dpi=300)
    return "\n".join(pytesseract.image_to_string(p) for p in pages)


def _from_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _from_rtf(path: str) -> str:
    from striprtf.striprtf import rtf_to_text
    raw = Path(path).read_text(errors="ignore")
    return rtf_to_text(raw)
