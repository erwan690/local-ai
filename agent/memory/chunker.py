from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """Recursive character splitter — tries paragraph → line → sentence → word."""
    chunks = _split(text, chunk_size, SEPARATORS)
    return _merge(chunks, chunk_size, overlap)


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    sep = ""
    for s in separators:
        if s in text:
            sep = s
            break

    if not sep:
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    result = []
    for part in parts:
        if len(part) > chunk_size:
            result.extend(_split(part, chunk_size, separators[separators.index(sep) + 1:]))
        else:
            result.append(part)
    return [p for p in result if p.strip()]


def _merge(parts: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    buf = ""
    for part in parts:
        if len(buf) + len(part) + 1 <= chunk_size:
            buf = (buf + " " + part).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)

    if overlap <= 0 or len(chunks) < 2:
        return chunks

    result = [chunks[0]]
    for i in range(1, len(chunks)):
        tail = chunks[i - 1][-overlap:]
        result.append((tail + " " + chunks[i]).strip())
    return result
