from __future__ import annotations
import csv
import json
import subprocess
import tempfile
import shutil
from pathlib import Path
import httpx
from bs4 import BeautifulSoup
from agent.memory.code_chunker import CODE_EXTENSIONS

SKIP_DIRS = {".git", ".svn", "node_modules", "__pycache__", ".venv", "venv",
             "dist", "build", ".next", ".nuxt", "target", "vendor", ".idea",
             ".vscode", "coverage", ".mypy_cache", ".pytest_cache"}

SKIP_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".woff",
                   ".woff2", ".ttf", ".eot", ".mp4", ".mp3", ".zip", ".tar",
                   ".gz", ".rar", ".exe", ".bin", ".so", ".dylib", ".dll",
                   ".pyc", ".pyo", ".lock", ".sum"}

MAX_FILE_BYTES = 500_000  # skip files > 500KB


def load_txt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_md(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


def load_csv(path: str) -> str:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(rows)


def load_json(path: str) -> str:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return json.dumps(data, indent=2, ensure_ascii=False)


def load_url(url: str, timeout: int = 20) -> str:
    resp = httpx.get(url, follow_redirects=True, timeout=timeout,
                     headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return "\n".join(lines)


LOADERS = {
    ".txt":  load_txt,
    ".md":   load_md,
    ".pdf":  load_pdf,
    ".csv":  load_csv,
    ".json": load_json,
}


def load(source: str) -> tuple[str, str]:
    """Returns (text, source_label). source can be file path or URL."""
    if source.startswith("http://") or source.startswith("https://"):
        return load_url(source), source

    path = Path(source)
    suffix = path.suffix.lower()
    loader = LOADERS.get(suffix)
    if not loader:
        raise ValueError(f"Unsupported format: {suffix}. Supported: {list(LOADERS)}")
    return loader(str(path)), path.name


def iter_repo_files(repo_path: Path):
    """Yield (file_path, relative_path) for all ingestible files in a repo."""
    for f in repo_path.rglob("*"):
        if not f.is_file():
            continue
        # skip hidden/ignored dirs
        if any(part in SKIP_DIRS for part in f.parts):
            continue
        if f.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if f.stat().st_size > MAX_FILE_BYTES:
            continue
        # accept known doc formats + all code extensions
        ext = f.suffix.lower()
        if ext not in LOADERS and ext not in CODE_EXTENSIONS:
            # try reading as text — skip if binary
            try:
                f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue
        yield f, f.relative_to(repo_path)


def clone_repo(url: str) -> Path:
    """git clone url to temp dir. Returns path. Caller must clean up."""
    tmp = tempfile.mkdtemp(prefix="local_ai_repo_")
    subprocess.run(
        ["git", "clone", "--depth", "1", url, tmp],
        check=True,
        capture_output=True,
    )
    return Path(tmp)
