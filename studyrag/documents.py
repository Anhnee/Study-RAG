"""PDF extraction with page boundaries and basic slide-layout preservation."""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
import pymupdf as fitz

@dataclass(frozen=True)
class Page:
    document_id: str
    source: str
    number: int
    text: str
    section: str = ""


def normalize(text: str) -> str:
    text = text.replace('\u00a0', ' ').replace('\u200b', '')
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines()]
    return '\n'.join(line for line in lines if line)


def read_pdf(data: bytes, filename: str) -> list[Page]:
    if not data.startswith(b'%PDF'):
        raise ValueError('File không phải PDF hợp lệ.')
    identity = hashlib.sha256(data).hexdigest()[:16]
    pages = []
    with fitz.open(stream=data, filetype='pdf') as pdf:
        for index, page in enumerate(pdf, 1):
            # blocks + geometric order generally preserve slide list structure
            blocks = [b for b in page.get_text('blocks') if len(b) >= 7 and b[6] == 0]
            blocks.sort(key=lambda b: (round(b[1] / 8), b[0]))
            content = normalize('\n'.join(b[4] for b in blocks))
            pages.append(Page(identity, filename, index, content))
    if not any(len(p.text) >= 30 for p in pages):
        raise ValueError('PDF không có đủ văn bản. Cần PDF có text layer hoặc OCR.')
    return pages
