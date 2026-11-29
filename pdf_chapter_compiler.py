import json
import re
from pathlib import Path
from pypdf import PdfReader


def _clean_text(raw: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", raw)  # join hyphenated line breaks
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _split_into_chunks(text: str, max_chars: int = 450) -> list[str]:
    """Splits page/section text into compact chunks ideal for rapidfuzz."""
    paragraphs = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(p.strip()) >= 25]
    chunks: list[str] = []
    buf = ""

    for p in paragraphs:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf} {p}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p[:max_chars]

    if buf:
        chunks.append(buf)
    return chunks


def compile_pdf_chapter(
    pdf_path: str,
    out_json_path: str,
    chapter_title: str,
    start_page: int | None = None,
    end_page: int | None = None,
    chapter_keyword: str | None = None,
    max_chunks: int = 120,
) -> dict:
    """
    Extracts only a single chapter (by page range and/or keyword) from a PDF
    and writes a compact JSON skill file.
    """
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)

    start_idx = max(0, (start_page - 1) if start_page else 0)
    end_idx = min(total_pages, end_page if end_page else total_pages)

    chunks: list[dict] = []
    in_chapter = chapter_keyword is None

    for page_num in range(start_idx, end_idx):
        page_text = _clean_text(reader.pages[page_num].extract_text() or "")
        if not page_text:
            continue

        if chapter_keyword and not in_chapter:
            if re.search(re.escape(chapter_keyword), page_text, re.IGNORECASE):
                in_chapter = True

        if not in_chapter:
            continue

        for idx, piece in enumerate(_split_into_chunks(page_text)):
            chunks.append({
                "id": f"p{page_num + 1}_c{idx + 1}",
                "page": page_num + 1,
                "text": piece,
            })
            if len(chunks) >= max_chunks:
                break

        if len(chunks) >= max_chunks:
            break

    skill_payload = {
        "source_type": "pdf_chapter",
        "title": chapter_title,
        "page_range": [start_idx + 1, end_idx],
        "chunk_count": len(chunks),
        "chunks": chunks,
    }

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(skill_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return skill_payload