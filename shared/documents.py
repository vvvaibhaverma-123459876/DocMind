from pathlib import Path
from typing import Iterable
import re


def extract_text(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                pages.append({"page": idx, "text": page.extract_text() or ""})
            return pages
        except Exception as exc:
            return [{"page": 1, "text": f"PDF extraction failed: {exc}"}]
    return [{"page": 1, "text": path.read_text(encoding="utf-8", errors="ignore")}]


def token_chunks(text: str, chunk_tokens: int = 500, overlap: int = 50) -> Iterable[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return
    step = max(1, chunk_tokens - overlap)
    for start in range(0, len(words), step):
        yield " ".join(words[start : start + chunk_tokens])

