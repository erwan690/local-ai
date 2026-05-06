from __future__ import annotations
import re

# Regex patterns that mark the START of a logical code unit per language
_SPLIT_PATTERNS: dict[str, str] = {
    ".py":   r"^(async def |def |class )",
    ".js":   r"^(function |class |const \w+ = (?:async )?(?:\(|function))",
    ".ts":   r"^(function |class |const \w+ = (?:async )?(?:\(|function)|export (?:default )?(?:function|class))",
    ".tsx":  r"^(function |class |const \w+ = (?:async )?(?:\(|function)|export (?:default )?(?:function|class))",
    ".jsx":  r"^(function |class |const \w+ = (?:async )?(?:\(|function))",
    ".go":   r"^(func |type \w+ struct|type \w+ interface)",
    ".rs":   r"^(pub fn |fn |pub struct |struct |pub enum |enum |impl )",
    ".java": r"^(\s*(?:public|private|protected|static|final).*(?:class|interface|enum|void|\w+)\s+\w+\s*[\({])",
    ".kt":   r"^(fun |class |object |interface )",
    ".rb":   r"^(def |class |module )",
    ".php":  r"^(function |class )",
    ".cs":   r"^(\s*(?:public|private|protected|static|override|virtual|async).*(?:class|void|\w+)\s+\w+\s*[\({])",
    ".cpp":  r"^(\w[\w\s\*&:<>]*\s+\w+\s*\()",
    ".c":    r"^(\w[\w\s\*]*\s+\w+\s*\()",
    ".swift": r"^(func |class |struct |enum |protocol |extension )",
}

CODE_EXTENSIONS = set(_SPLIT_PATTERNS.keys()) | {
    ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".ini", ".env",
    ".sql", ".graphql", ".proto", ".tf", ".hcl",
}


def chunk_code(text: str, ext: str, max_chunk: int = 600) -> list[str]:
    """Split code by logical units (functions/classes). Falls back to line-based split."""
    pattern = _SPLIT_PATTERNS.get(ext.lower())

    if pattern:
        chunks = _split_by_pattern(text, pattern)
    else:
        chunks = _split_by_lines(text, max_chunk)

    result = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) <= max_chunk:
            result.append(chunk)
        else:
            # oversized unit — split by lines
            result.extend(_split_by_lines(chunk, max_chunk))
    return result


def _split_by_pattern(text: str, pattern: str) -> list[str]:
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []

    for line in lines:
        if re.match(pattern, line) and current:
            chunks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _split_by_lines(text: str, max_chunk: int) -> list[str]:
    lines = text.splitlines()
    chunks, current, size = [], [], 0
    for line in lines:
        if size + len(line) > max_chunk and current:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks
