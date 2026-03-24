import re
import spacy
from typing import Optional

_nlp = None

def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_md")
        except OSError:
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


_SECTION_HEADERS = {
    "skills":         r"(?i)^\s*(technical\s+)?skills[:\s]*$",
    "experience":     r"(?i)^\s*(work\s+)?(experience|history|employment)[:\s]*$",
    "education":      r"(?i)^\s*(education|academic|qualifications?)[:\s]*$",
    "certifications": r"(?i)^\s*(certifications?|certificates?|licenses?)[:\s]*$",
}

def _split_sections(text: str) -> dict[str, str]:
    lines = text.splitlines()
    sections: dict[str, list[str]] = {k: [] for k in _SECTION_HEADERS}
    current = None
    for line in lines:
        matched = None
        for sec, pattern in _SECTION_HEADERS.items():
            if re.match(pattern, line):
                matched = sec
                break
        if matched:
            current = matched
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{4}"
)
_URL_RE = re.compile(r"https?://\S+")

def _extract_email(text: str) -> Optional[str]:
    m = _EMAIL_RE.search(text)
    return m.group() if m else None

def _extract_phone(text: str) -> Optional[str]:
    clean = _URL_RE.sub("", text)
    m = _PHONE_RE.search(clean)
    if m:
        val = m.group().strip()
        if len(re.sub(r"\D", "", val)) >= 7:
            return val
    return None


def _extract_name(text: str) -> Optional[str]:
    nlp = _get_nlp()
    header = "\n".join(text.splitlines()[:10])
    doc = nlp(header)
    for ent in doc.ents:
        if ent.label_ == "PERSON" and len(ent.text.split()) >= 2:
            return ent.text.strip()
    for line in text.splitlines():
        line = line.strip()
        if (
            line
            and not _EMAIL_RE.search(line)
            and not _PHONE_RE.search(line)
            and len(line.split()) in (2, 3, 4)
        ):
            return line
    return None


def _extract_location(text: str) -> Optional[str]:
    nlp = _get_nlp()
    doc = nlp(text[:1200])
    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC"):
            return ent.text.strip()
    return None


def _extract_skills(section_text: str, full_text: str) -> list[str]:
    raw = section_text or full_text
    items = re.split(r"[,|•·\n]+", raw)
    skills = []
    for item in items:
        item = item.strip(" -–—\t")
        if 1 < len(item) <= 50 and not item.lower().startswith(("skill", "technical")):
            skills.append(item)
    return list(dict.fromkeys(skills))[:40]


_DEGREE_RE = re.compile(
    r"(?i)(b\.?[a-z]+|m\.?[a-z]+|ph\.?d|bachelor|master|associate|diploma|b\.tech|m\.tech|bsc|msc)[^\n]{0,120}",
    re.IGNORECASE,
)

def _extract_education(section_text: str, full_text: str) -> list[str]:
    raw = section_text or full_text
    return list(dict.fromkeys(m.group().strip() for m in _DEGREE_RE.finditer(raw)))[:10]


_DATE_RANGE_RE = re.compile(
    r"(?i)(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{4})[^\n]{0,60}"
    r"(?:–|-|to)[^\n]{0,60}(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{4}|present|current)",
)
_ROLE_RE = re.compile(
    r"(?i)(engineer|developer|analyst|manager|intern|designer|consultant|architect|lead|scientist)[^\n]{0,80}",
)

def _extract_experience(section_text: str, full_text: str) -> list[dict]:
    raw = section_text or full_text
    entries = []
    for m in _ROLE_RE.finditer(raw):
        line = m.group().strip()
        date_m = _DATE_RANGE_RE.search(raw[max(0, m.start() - 150):m.end() + 150])
        entries.append({
            "title": line[:120],
            "dates": date_m.group().strip() if date_m else None,
        })
        if len(entries) >= 10:
            break
    return entries


_CERT_KEYWORDS = re.compile(
    r"(?i)(aws|azure|gcp|google|cisco|certified|certification|comptia|pmp|scrum|ceh|oscp|cka)[^\n]{0,100}",
)

def _extract_certifications(section_text: str, full_text: str) -> list[str]:
    raw = section_text or full_text
    return list(dict.fromkeys(m.group().strip() for m in _CERT_KEYWORDS.finditer(raw)))[:15]


def parse_resume(text: str) -> dict:
    sections = _split_sections(text)
    return {
        "name":           _extract_name(text),
        "email":          _extract_email(text),
        "phone":          _extract_phone(text),
        "location":       _extract_location(text),
        "skills":         _extract_skills(sections["skills"], text),
        "education":      _extract_education(sections["education"], text),
        "experience":     _extract_experience(sections["experience"], text),
        "certifications": _extract_certifications(sections["certifications"], text),
    }
