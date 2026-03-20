
import base64
import io
import subprocess
import tempfile
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw

MAX_PAGES = 4          
DPI       = 200        


def file_to_b64_images(filepath: str, suffix: str) -> List[str]:
    suffix = suffix.lower()
    if suffix == ".pdf":
        return _pdf_to_b64(filepath)
    elif suffix in (".docx", ".rtf"):
        return _office_to_b64(filepath)
    else:
        return _text_to_b64(filepath)


def _pdf_to_b64(path: str) -> List[str]:
    from pdf2image import convert_from_path
    pages = convert_from_path(path, dpi=DPI, first_page=1, last_page=MAX_PAGES)
    return [_pil_to_b64(p) for p in pages]


def _office_to_b64(path: str) -> List[str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        r = subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf",
             "--outdir", tmpdir, path],
            capture_output=True, timeout=60,
        )
        pdfs = list(Path(tmpdir).glob("*.pdf"))
        if not pdfs:
            raise RuntimeError(
                f"LibreOffice PDF conversion failed:\n{r.stderr.decode()}"
            )
        return _pdf_to_b64(str(pdfs[0]))


def _text_to_b64(path: str) -> List[str]:
    text  = Path(path).read_text(errors="ignore")
    lines = text.splitlines()
    pages = [lines[i : i + 60] for i in range(0, min(len(lines), 60 * MAX_PAGES), 60)]
    out   = []
    for page_lines in pages:
        img  = Image.new("RGB", (1200, 1600), color="white")
        draw = ImageDraw.Draw(img)
        draw.multiline_text((50, 50), "\n".join(page_lines), fill="black", spacing=8)
        out.append(_pil_to_b64(img))
    return out or [_pil_to_b64(Image.new("RGB", (1200, 1600), "white"))]


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
