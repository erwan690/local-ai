from __future__ import annotations
import platform
import subprocess
import psutil


def get_hardware() -> dict:
    info = {
        "total_ram_gb": psutil.virtual_memory().total / (1024 ** 3),
        "available_ram_gb": psutil.virtual_memory().available / (1024 ** 3),
        "chip": "unknown",
        "gpu": "unknown",
        "unified_memory": False,
    }

    if platform.system() == "Darwin":
        # chip name
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True
            ).stdout.strip()
            if not out or "Apple" not in out:
                out = subprocess.run(
                    ["system_profiler", "SPHardwareDataType"],
                    capture_output=True, text=True
                ).stdout
                for line in out.splitlines():
                    if "Chip" in line or "Processor" in line:
                        out = line.split(":")[-1].strip()
                        break
            info["chip"] = out
        except Exception:
            pass

        # Apple Silicon = unified memory (GPU shares RAM)
        chip = info["chip"].lower()
        if any(x in chip for x in ["apple m", "m1", "m2", "m3", "m4"]):
            info["unified_memory"] = True
            info["gpu"] = info["chip"]

    return info


def max_model_ram_gb(hw: dict) -> float:
    """
    Estimate max GGUF model size that can load safely.
    Apple Silicon: GPU shares RAM — reserve 4GB for OS + apps.
    """
    total = hw["total_ram_gb"]
    if hw["unified_memory"]:
        return total - 4.0
    # discrete GPU: conservative — model splits CPU/GPU
    return total * 0.6


def compat_label(file_size_gb: float, hw: dict) -> tuple[str, str]:
    """Returns (emoji, reason)."""
    max_gb = max_model_ram_gb(hw)
    ratio = file_size_gb / max_gb if max_gb > 0 else 99

    if ratio <= 0.75:
        return "[green]✓ fits[/green]", f"{file_size_gb:.1f}GB / {max_gb:.0f}GB available"
    elif ratio <= 1.0:
        return "[yellow]⚠ tight[/yellow]", f"{file_size_gb:.1f}GB / {max_gb:.0f}GB — may swap"
    else:
        return "[red]✗ too large[/red]", f"{file_size_gb:.1f}GB > {max_gb:.0f}GB available"
