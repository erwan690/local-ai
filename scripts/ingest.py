#!/usr/bin/env python3
"""Bulk ingest files / folders / repos / URLs into the RAG vector store."""
import sys
import hashlib
import shutil
from pathlib import Path

from rich.console import Console
from rich.progress import track

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.memory.loaders import load, LOADERS, iter_repo_files, clone_repo
from agent.memory.chunker import split_text
from agent.memory.code_chunker import chunk_code, CODE_EXTENSIONS
from agent.memory.vector_store import get_collection

console = Console()
DOC_FORMATS = set(LOADERS.keys())


def doc_id(source: str, chunk_idx: int) -> str:
    h = hashlib.md5(source.encode()).hexdigest()[:8]
    return f"{h}_{chunk_idx}"


def ingest_text(text: str, label: str, chunk_size: int, overlap: int, ext: str = "") -> int:
    if not text.strip():
        return 0

    if ext in CODE_EXTENSIONS:
        chunks = chunk_code(text, ext)
    else:
        chunks = split_text(text, chunk_size=chunk_size, overlap=overlap)

    if not chunks:
        return 0

    col = get_collection()
    ids, docs, metas = [], [], []
    for i, chunk in enumerate(chunks):
        ids.append(doc_id(label, i))
        docs.append(chunk)
        metas.append({"source": label, "chunk": i, "total_chunks": len(chunks), "ext": ext})

    col.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(chunks)


def ingest_file(path: Path, label: str, chunk_size: int, overlap: int) -> int:
    ext = path.suffix.lower()
    try:
        if ext in DOC_FORMATS:
            text, _ = load(str(path))
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        return ingest_text(text, label, chunk_size, overlap, ext)
    except Exception as e:
        console.print(f"[red]Error {path.name}: {e}[/red]")
        return 0


def ingest_repo(repo_source: str, chunk_size: int, overlap: int) -> int:
    is_remote = repo_source.startswith("http://") or repo_source.startswith("https://")
    tmp_dir = None

    if is_remote:
        console.print(f"[cyan]Cloning:[/cyan] {repo_source}")
        try:
            repo_path = clone_repo(repo_source)
            tmp_dir = repo_path
        except Exception as e:
            console.print(f"[red]Clone failed: {e}[/red]")
            return 0
        repo_name = repo_source.rstrip("/").split("/")[-1].removesuffix(".git")
    else:
        repo_path = Path(repo_source)
        repo_name = repo_path.name

    console.print(f"[cyan]Scanning repo:[/cyan] {repo_name}")

    try:
        files = list(iter_repo_files(repo_path))
        console.print(f"[dim]Found {len(files)} files[/dim]")

        total = 0
        for file_path, rel_path in track(files, description=f"Ingesting {repo_name}..."):
            label = f"{repo_name}/{rel_path}"
            n = ingest_file(file_path, label, chunk_size, overlap)
            total += n

        console.print(f"[green]Repo '{repo_name}' ingested:[/green] {total} chunks from {len(files)} files")
        return total
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def is_repo(source: str) -> bool:
    """Detect if source is a git repo (local dir with .git or remote git URL)."""
    if source.startswith("http://") or source.startswith("https://"):
        s = source.lower()
        return s.endswith(".git") or "github.com" in s or "gitlab.com" in s or "bitbucket.org" in s
    p = Path(source)
    return p.is_dir() and (p / ".git").exists()


def ingest_source(source: str, chunk_size: int, overlap: int) -> int:
    # repo
    if is_repo(source):
        return ingest_repo(source, chunk_size, overlap)

    # URL
    if source.startswith("http://") or source.startswith("https://"):
        console.print(f"[cyan]Loading URL:[/cyan] {source}")
        try:
            text, label = load(source)
            n = ingest_text(text, label, chunk_size, overlap, ext=".html")
            console.print(f"[green]Ingested {n} chunks[/green] from {label}")
            return n
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            return 0

    path = Path(source)

    # single file
    if path.is_file():
        n = ingest_file(path, path.name, chunk_size, overlap)
        console.print(f"[green]Ingested {n} chunks[/green] from {path.name}")
        return n

    # plain directory (not a repo)
    if path.is_dir():
        files = list(iter_repo_files(path))
        console.print(f"[cyan]Scanning folder:[/cyan] {path} ({len(files)} files)")
        total = 0
        for file_path, rel_path in track(files, description=f"Ingesting {path.name}/..."):
            total += ingest_file(file_path, str(rel_path), chunk_size, overlap)
        console.print(f"[green]Folder ingested:[/green] {total} chunks")
        return total

    console.print(f"[red]Not found: {source}[/red]")
    return 0


def main():
    args = sys.argv[1:]
    if not args:
        console.print("Usage: ingest.py <file|folder|repo|url> [...]")
        console.print("  --chunk-size N   (default 400)")
        console.print("  --overlap N      (default 60)")
        console.print("")
        console.print("Examples:")
        console.print("  ingest.py ./docs/")
        console.print("  ingest.py https://github.com/user/repo")
        console.print("  ingest.py /path/to/local/repo")
        console.print("  ingest.py report.pdf https://example.com")
        sys.exit(1)

    chunk_size = 400
    overlap = 60
    sources = []
    i = 0
    while i < len(args):
        if args[i] == "--chunk-size" and i + 1 < len(args):
            chunk_size = int(args[i + 1]); i += 2
        elif args[i] == "--overlap" and i + 1 < len(args):
            overlap = int(args[i + 1]); i += 2
        else:
            sources.append(args[i]); i += 1

    total = 0
    for source in sources:
        total += ingest_source(source, chunk_size, overlap)

    console.print(f"\n[bold green]Done.[/bold green] Total chunks: {total}")


if __name__ == "__main__":
    main()
