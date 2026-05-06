#!/usr/bin/env python3
"""
Compute optimal llama-server args for current hardware + model.
Prints shell-eval-safe key=value pairs (or raw flags with --flags mode).
Usage:
  python gen_server_args.py /path/to/model.gguf [--flags]
"""
import sys
import os
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hardware import get_hardware


def p_core_count() -> int:
    """Apple Silicon P-core count. Falls back to half of logical CPUs."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True, text=True
        ).stdout.strip()
        if out.isdigit():
            return int(out)
    except Exception:
        pass
    import psutil
    return max(1, psutil.cpu_count(logical=False) // 2)


def model_size_bytes(model_path: str) -> int:
    try:
        return Path(model_path).stat().st_size
    except Exception:
        return 0


# Bytes of KV cache per token per layer (q8_0 = 1 byte/element)
# formula: 2 (k+v) * n_heads_kv * head_dim * bytes_per_element
# Qwen3-8B: n_kv_heads=8, head_dim=128 → 2*8*128*1 = 2048 bytes/token/layer
# Approximate for unknown models by file size heuristic
KV_BYTES_PER_TOKEN = {
    "small":  2048,   # ~1-4B params
    "medium": 2048,   # ~7-9B params
    "large":  4096,   # ~13-14B params
    "xlarge": 8192,   # ~30B+ params
}


def param_class(size_bytes: int) -> str:
    gb = size_bytes / (1024 ** 3)
    if gb < 3:    return "small"
    if gb < 7:    return "medium"
    if gb < 12:   return "large"
    return "xlarge"


def quant_multiplier(model_path: str) -> float:
    """Estimate n_layers from model size class (rough)."""
    name = Path(model_path).name.lower()
    # Approx layer counts by model size
    if any(x in name for x in ["0.5b", "1b", "1.5b"]):  return 28
    if any(x in name for x in ["3b", "4b"]):             return 36
    if any(x in name for x in ["7b", "8b", "9b"]):       return 32
    if any(x in name for x in ["13b", "14b"]):           return 40
    if any(x in name for x in ["30b", "32b"]):           return 60
    if any(x in name for x in ["70b", "72b"]):           return 80
    return 32  # default


def optimal_ctx(model_path: str, hw: dict) -> int:
    total_gb  = hw["total_ram_gb"]
    model_gb  = model_size_bytes(model_path) / (1024 ** 3)
    os_gb     = 3.5
    available = (total_gb - model_gb - os_gb) * 1024 ** 3  # bytes

    n_layers    = quant_multiplier(model_path)
    kv_cls      = param_class(model_size_bytes(model_path))
    kv_per_tok  = KV_BYTES_PER_TOKEN[kv_cls] * n_layers

    if kv_per_tok <= 0:
        return 8192

    max_ctx = int(available * 0.85 / kv_per_tok)  # use 85% of headroom

    # clamp to sane range
    STEPS = [4096, 8192, 16384, 32768, 65536, 131072]
    chosen = STEPS[0]
    for s in STEPS:
        if s <= max_ctx:
            chosen = s
        else:
            break
    return chosen


def cache_types(hw: dict, model_path: str) -> tuple[str, str]:
    """KV cache quant: q4_0 if RAM is tight, q8_0 otherwise."""
    total_gb = hw["total_ram_gb"]
    model_gb = model_size_bytes(model_path) / (1024 ** 3)
    headroom = total_gb - model_gb - 3.5
    if headroom < 4:
        return "q4_0", "q4_0"
    return "q8_0", "q8_0"


def compute(model_path: str) -> dict:
    hw        = get_hardware()
    p_cores   = p_core_count()
    ctx       = optimal_ctx(model_path, hw)
    ctk, ctv  = cache_types(hw, model_path)
    is_apple  = hw["unified_memory"]

    return {
        "n_gpu_layers":  99 if is_apple else 0,
        "flash_attn":    "on",
        "ctx_size":      ctx,
        "batch_size":    2048,
        "ubatch_size":   512,
        "threads":       p_cores,
        "threads_batch": p_cores,
        "threads_http":  1,
        "cache_type_k":  ctk,
        "cache_type_v":  ctv,
        "parallel":      1,
        "defrag_thold":  0.1,  # kept for older builds, ignored on new
    }


def as_flags(params: dict, model_path: str) -> str:
    lines = [
        f"  --model {model_path}",
        f"  --host 127.0.0.1",
        f"  --port 8080",
        f"  --n-gpu-layers {params['n_gpu_layers']}",
        f"  --flash-attn {params['flash_attn']}",
        f"  --ctx-size {params['ctx_size']}",
        f"  --parallel {params['parallel']}",
        f"  --cont-batching",
        f"  --batch-size {params['batch_size']}",
        f"  --ubatch-size {params['ubatch_size']}",
        f"  --threads {params['threads']}",
        f"  --threads-batch {params['threads_batch']}",
        f"  --threads-http {params['threads_http']}",
        f"  --cache-type-k {params['cache_type_k']}",
        f"  --cache-type-v {params['cache_type_v']}",
        f"  --mlock",
        f"  --jinja",
        f"  --reasoning-budget -1",
    ]
    return " \\\n".join(lines)


def as_env(params: dict) -> str:
    lines = []
    for k, v in params.items():
        lines.append(f"OPT_{k.upper()}={v}")
    return "\n".join(lines)


def print_summary(model_path: str, params: dict):
    hw = get_hardware()
    model_gb = model_size_bytes(model_path) / (1024 ** 3)
    print(f"# Hardware  : {hw['chip']}  {hw['total_ram_gb']:.0f}GB RAM", file=sys.stderr)
    print(f"# Model     : {Path(model_path).name}  ({model_gb:.1f}GB)", file=sys.stderr)
    print(f"# P-cores   : {params['threads']}", file=sys.stderr)
    print(f"# ctx-size  : {params['ctx_size']:,} tokens", file=sys.stderr)
    print(f"# KV cache  : {params['cache_type_k']}", file=sys.stderr)
    print(f"# GPU layers: {params['n_gpu_layers']}", file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    flags_mode = "--flags" in args
    args = [a for a in args if a != "--flags"]

    if not args:
        print(f"Usage: {sys.argv[0]} <model.gguf> [--flags]", file=sys.stderr)
        sys.exit(1)

    model_path = args[0]
    params = compute(model_path)
    print_summary(model_path, params)

    if flags_mode:
        print(as_flags(params, model_path))
    else:
        print(as_env(params))
