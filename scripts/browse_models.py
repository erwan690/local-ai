#!/usr/bin/env python3
"""Search HuggingFace for GGUF models, pick one, download it."""
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url
import httpx
from rich.console import Console
from rich.table import Table
from rich.prompt import Prompt, IntPrompt
from rich.progress import Progress, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn, BarColumn, TextColumn
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).parent))
from hardware import get_hardware, max_model_ram_gb, compat_label

console = Console()
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _api() -> HfApi:
    return HfApi(token=HF_TOKEN)


def search_models(query: str, limit: int = 20, retries: int = 3):
    api = _api()
    for attempt in range(retries):
        try:
            return list(api.list_models(
                search=query,
                filter="gguf",
                sort="downloads",
                limit=limit,
            ))
        except Exception as e:
            if attempt < retries - 1:
                console.print(f"[yellow]Retry {attempt + 1}/{retries}: {e}[/yellow]")
                time.sleep(2 ** attempt)
            else:
                raise
    return []


def list_gguf_files(repo_id: str) -> list[dict]:
    """Returns list of {name, size_bytes} for each GGUF file."""
    api = _api()
    try:
        infos = api.list_repo_tree(repo_id, recursive=True)
        files = []
        for item in infos:
            if hasattr(item, "path") and item.path.endswith(".gguf"):
                size = getattr(item, "size", 0) or 0
                files.append({"name": item.path, "size_bytes": size})
        if not files:
            # fallback — no size info
            plain = api.list_repo_files(repo_id)
            files = [{"name": f, "size_bytes": 0} for f in plain if f.endswith(".gguf")]
        return files
    except Exception:
        return []


def fmt_size(b: int) -> str:
    if b <= 0:
        return "?"
    gb = b / (1024 ** 3)
    return f"{gb:.1f} GB" if gb >= 1 else f"{b / (1024**2):.0f} MB"


def download_file(repo_id: str, filename: str, known_size: int = 0):
    url = hf_hub_url(repo_id, filename)
    dest = MODELS_DIR / Path(filename).name

    if dest.exists():
        overwrite = Prompt.ask(f"[yellow]{dest.name} already exists. Overwrite?[/yellow]",
                               choices=["y", "n"], default="n")
        if overwrite == "n":
            return str(dest)

    console.print(f"\n[cyan]Downloading:[/cyan] {filename}")
    req_headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    with httpx.stream("GET", url, follow_redirects=True, timeout=None, headers=req_headers) as r:
        r.raise_for_status()
        # prefer known_size from HF API; fallback to content-length header
        total = known_size or int(r.headers.get("content-length", 0)) or None
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
            refresh_per_second=8,
        ) as progress:
            task = progress.add_task(Path(filename).name[:40], total=total)
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    console.print(f"[green]Saved:[/green] {dest}")
    return str(dest)


def main():
    hw = get_hardware()
    max_gb = max_model_ram_gb(hw)

    chip_line = hw["chip"] if hw["chip"] != "unknown" else "Unknown chip"
    mem_type = "unified" if hw["unified_memory"] else "system"
    console.print(Panel(
        f"[bold]{chip_line}[/bold]  •  "
        f"RAM: [cyan]{hw['total_ram_gb']:.0f} GB[/cyan] ({mem_type})  •  "
        f"Max model: [green]{max_gb:.0f} GB[/green]",
        title="Hardware", expand=False
    ))

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    if not query:
        query = Prompt.ask("\n[bold]Search HuggingFace GGUF models[/bold]", default="qwen3")

    console.print(f"\n[dim]Searching '{query}'...[/dim]")
    models = search_models(query)

    if not models:
        console.print("[red]No results.[/red]")
        sys.exit(1)

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("#", width=4)
    table.add_column("Model ID", min_width=40)
    table.add_column("Downloads", justify="right")
    table.add_column("Likes", justify="right")

    for i, m in enumerate(models, 1):
        table.add_row(
            str(i),
            m.id,
            f"{m.downloads:,}" if m.downloads else "-",
            f"{m.likes:,}" if m.likes else "-",
        )

    console.print(table)

    idx = IntPrompt.ask("Pick model #", default=1) - 1
    if not (0 <= idx < len(models)):
        console.print("[red]Invalid.[/red]")
        sys.exit(1)

    repo_id = models[idx].id
    console.print(f"\n[dim]Fetching file list from {repo_id}...[/dim]")
    files = list_gguf_files(repo_id)

    if not files:
        console.print("[red]No GGUF files found.[/red]")
        sys.exit(1)

    ftable = Table(show_header=True, header_style="bold magenta")
    ftable.add_column("#", width=4)
    ftable.add_column("File", min_width=40)
    ftable.add_column("Size", justify="right")
    ftable.add_column("Hardware", justify="left")
    ftable.add_column("Notes", justify="left")

    for i, f in enumerate(files, 1):
        size_gb = f["size_bytes"] / (1024 ** 3) if f["size_bytes"] > 0 else 0
        if size_gb > 0:
            label, note = compat_label(size_gb, hw)
        else:
            label, note = "[dim]?[/dim]", "size unknown"
        ftable.add_row(str(i), f["name"], fmt_size(f["size_bytes"]), label, note)

    console.print(ftable)
    console.print(f"\n[dim]✓ fits = loads fully into {mem_type} RAM  ⚠ tight = may swap  ✗ too large = will OOM[/dim]")

    fidx = IntPrompt.ask("Pick file #", default=1) - 1
    if not (0 <= fidx < len(files)):
        console.print("[red]Invalid.[/red]")
        sys.exit(1)

    chosen = files[fidx]
    size_gb = chosen["size_bytes"] / (1024 ** 3) if chosen["size_bytes"] > 0 else 0
    if size_gb > 0:
        label, _ = compat_label(size_gb, hw)
        if "too large" in label:
            confirm = Prompt.ask(
                f"[red]Warning: {size_gb:.1f}GB exceeds available {max_gb:.0f}GB — will likely OOM. Continue?[/red]",
                choices=["y", "n"], default="n"
            )
            if confirm == "n":
                sys.exit(0)

    dest = download_file(repo_id, chosen["name"], known_size=chosen["size_bytes"])
    model_name = Path(chosen["name"]).stem

    console.print(f"\n[bold green]Done![/bold green]")
    console.print(f"Start server: [cyan]./scripts/start_server.sh {dest}[/cyan]")
    console.print(f"Update [cyan]agent/config.py[/cyan] → model_name = \"{model_name}\"")


if __name__ == "__main__":
    main()
