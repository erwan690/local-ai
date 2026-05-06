import subprocess
import sys
import tempfile
import os
from langchain_core.tools import tool
from agent.config import cfg


@tool
def execute_python(code: str) -> str:
    """Execute Python code in isolated subprocess. Returns stdout+stderr."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=cfg.code_exec_timeout,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        out = result.stdout.strip()
        err = result.stderr.strip()
        if err:
            return f"STDOUT:\n{out}\nSTDERR:\n{err}" if out else f"ERROR:\n{err}"
        return out or "(no output)"
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: exceeded {cfg.code_exec_timeout}s"
    finally:
        os.unlink(tmp_path)


@tool
def execute_bash(command: str) -> str:
    """Execute a bash command. Returns stdout+stderr. Read-only ops preferred."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=cfg.code_exec_timeout,
        )
        out = result.stdout.strip()
        err = result.stderr.strip()
        if result.returncode != 0:
            return f"EXIT {result.returncode}\n{err or out}"
        return out or "(no output)"
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: exceeded {cfg.code_exec_timeout}s"
