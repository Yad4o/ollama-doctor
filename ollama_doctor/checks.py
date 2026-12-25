"""Diagnostic checks. Each check returns a CheckResult.

Checks are plain functions taking an optional context (injected for testing)
and never raise for expected failures — they return FAIL with a fix suggestion.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"

# Do not read files larger than this as candidate Modelfiles. Prevents
# multi-gigabyte binary model files (.safetensors, .gguf, …) from being
# slurped into memory just to look for a "FROM" line.
MAX_MODFILE_BYTES = 5 * 1024 * 1024  # 5 MB


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | WARN
    message: str
    fix: Optional[str] = None
    data: Dict = field(default_factory=dict)


@dataclass
class Context:
    """Everything a check might touch. Overridable for tests."""

    host: str = "http://localhost:11434"
    models_dir: Optional[Path] = None  # directory to scan for Modelfiles
    ollama_bin: Optional[str] = None   # override the ollama binary path
    timeout: float = 5.0
    disk_warn_bytes: int = 5 * 1024**3   # 5 GB
    disk_fail_bytes: int = 1 * 1024**3   # 1 GB


def _http_json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run(cmd: List[str], timeout: float = 10.0) -> Optional[str]:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


# ---------------------------------------------------------------- server


def check_server(ctx: Context) -> CheckResult:
    import time

    start = time.monotonic()
    try:
        version = _http_json(ctx.host + "/api/version", ctx.timeout)
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
        return CheckResult(
            "server",
            FAIL,
            f"Ollama is not responding at {ctx.host}",
            fix="Start the server with: ollama serve",
        )
    latency_ms = round((time.monotonic() - start) * 1000)
    ver = version.get("version", "unknown")
    return CheckResult(
        "server", PASS, f"ollama {ver} responding on {ctx.host} ({latency_ms} ms)",
        data={"version": ver, "latency_ms": latency_ms},
    )


# ---------------------------------------------------------------- disk


def check_disk(ctx: Context) -> CheckResult:
    root = ctx.models_dir or Path.home()
    # Walk up until we find an existing directory.
    target = root if root.exists() else root.parent
    try:
        usage = shutil.disk_usage(str(target))
    except OSError as exc:
        return CheckResult("disk", FAIL, f"Cannot inspect disk: {exc}")

    free_gb = usage.free / 1024**3
    if usage.free < ctx.disk_fail_bytes:
        return CheckResult(
            "disk", FAIL,
            f"Only {free_gb:.1f} GB free — model pulls will fail",
            fix="Remove unused models: ollama list, then ollama rm <model>",
            data={"free_gb": round(free_gb, 2)},
        )
    if usage.free < ctx.disk_warn_bytes:
        return CheckResult(
            "disk", WARN,
            f"Low disk space: {free_gb:.1f} GB free",
            fix="Consider removing unused models to free space",
            data={"free_gb": round(free_gb, 2)},
        )
    return CheckResult(
        "disk", PASS, f"{free_gb:.1f} GB free on {target}",
        data={"free_gb": round(free_gb, 2)},
    )


# ---------------------------------------------------------------- models


def _parse_ollama_size(parts: List[str]) -> Optional[float]:
    """Extract a size in GB from `ollama list` row fields.

    Real output splits the size into two tokens: ``1.9 GB`` (value, unit),
    e.g. ``qwen3.5:4b  f22badc4  3.4 GB  2 hours ago``. We scan right-to-left
    for a unit token (GB/MB/B/KiB) and take the numeric token before it.
    """
    units = {"GB": 1.0, "MB": 1 / 1024, "KB": 1 / 1024**2, "B": 1 / 1024**3}
    for i in range(len(parts) - 1, 0, -1):
        unit = parts[i].upper()
        if unit in units:
            try:
                return float(parts[i - 1]) * units[unit]
            except ValueError:
                continue
    return None


def check_models(ctx: Context) -> CheckResult:
    ollama = ctx.ollama_bin or "ollama"
    if not shutil.which(ollama):
        return CheckResult(
            "models", WARN,
            "ollama binary not found on PATH — cannot enumerate models",
            fix="Install ollama or adjust PATH",
        )
    out = _run([ollama, "list"])
    if out is None:
        return CheckResult(
            "models", FAIL,
            "`ollama list` failed",
            fix="Is the server running? Try: ollama serve",
        )
    lines = [ln for ln in out.splitlines() if ln.strip() and not ln.lower().startswith("name")]
    total_gb = 0.0
    for ln in lines:
        gb = _parse_ollama_size(ln.split())
        if gb is not None:
            total_gb += gb
    return CheckResult(
        "models", PASS,
        f"{len(lines)} models, {total_gb:.1f} GB on disk",
        data={"count": len(lines), "total_gb": total_gb},
    )


# ---------------------------------------------------------------- gpu


def check_gpu(ctx: Context) -> CheckResult:
    system = platform.system()
    if system == "Linux" or system == "Windows":
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if out:
            gpus = []
            for ln in out.splitlines():
                name, _, mem = ln.partition(",")
                gpus.append({"name": name.strip(), "memory": mem.strip()})
            first = gpus[0]
            return CheckResult(
                "gpu", PASS,
                f"{first['name']} ({first['memory']})"
                + (f" + {len(gpus) - 1} more" if len(gpus) > 1 else ""),
                data={"gpus": gpus},
            )
    if system == "Darwin":
        out = _run(["system_profiler", "SPHardwareDataType"])
        if out and "Apple" in out and ("M1" in out or "M2" in out or "M3" in out or "M4" in out):
            return CheckResult("gpu", PASS, "Apple Silicon detected (unified memory)")
        return CheckResult("gpu", WARN, "No dedicated GPU detected — CPU inference only")
    out = _run(["lspci"])
    if out and ("VGA" in out or "Display" in out):
        for ln in out.splitlines():
            low = ln.lower()
            if "nvidia" in low:
                return CheckResult("gpu", PASS, f"NVIDIA GPU: {ln.split(': ')[-1]}")
            if "amd" in low or "radeon" in low:
                return CheckResult("gpu", WARN, f"AMD GPU: {ln.split(': ')[-1]} — ROCm support varies")
    return CheckResult(
        "gpu", WARN, "No GPU detected — inference will run on CPU",
        fix="CPU-only inference works but is slow for 4B+ models",
    )


# ---------------------------------------------------------------- modelfiles


def check_modelfiles(ctx: Context) -> CheckResult:
    models_dir = ctx.models_dir or (Path.home() / "Documents" / "Ollama-Models")
    if not models_dir.is_dir():
        return CheckResult(
            "modelfiles", PASS,
            f"No Modelfile directory at {models_dir} — nothing to check",
        )
    problems: List[str] = []
    checked = 0
    for path in sorted(models_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > MAX_MODFILE_BYTES:
                continue  # skip large binary model files entirely
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if "FROM" not in text.upper():
            continue
        checked += 1
        for ln in text.splitlines():
            stripped = ln.strip()
            if not stripped.upper().startswith("FROM "):
                continue
            target = stripped[5:].strip().strip('"').strip("'")
            if target in ("", "-") or target.startswith(("ollama.com/", "registry.")):
                continue  # remote model reference — not a local path
            if ":" in target and not target.startswith(("/", ".")):
                continue  # local model tag reference (e.g. qwen3.5:4b), not a file
            candidate = Path(target)
            if not candidate.is_absolute():
                candidate = models_dir / candidate
            if not candidate.exists():
                problems.append(f"{path.name}: FROM {target} not found")
    if problems:
        return CheckResult(
            "modelfiles", FAIL,
            f"{len(problems)} broken FROM reference(s) in {checked} Modelfile(s)",
            fix="; ".join(problems[:3]),
        )
    return CheckResult(
        "modelfiles", PASS,
        f"All {checked} Modelfile(s) reference existing files",
    )


# ---------------------------------------------------------------- memory


def _meminfo_available_gb() -> Optional[float]:
    try:
        mem = None
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                mem = int(ln.split()[1])  # kB
                break
        if mem is None:
            return None
        return mem / 1024**2
    except (OSError, ValueError, IndexError):
        return None


def check_memory(ctx: Context) -> CheckResult:
    avail = _meminfo_available_gb()
    if avail is None:
        return CheckResult("memory", WARN, "Cannot read memory info on this platform")
    ollama = ctx.ollama_bin or "ollama"
    largest_gb = 0.0
    largest_name = None
    if shutil.which(ollama):
        out = _run([ollama, "list"])
        if out:
            for ln in out.splitlines():
                parts = ln.split()
                if not parts or parts[0].lower() == "name":
                    continue
                gb = _parse_ollama_size(parts)
                if gb is not None and gb > largest_gb:
                    largest_gb, largest_name = gb, parts[0]
    if largest_name is None:
        return CheckResult("memory", PASS, f"{avail:.1f} GB RAM available, no local models to size-check")
    # Q4_K_M models need roughly model size + ~1.5 GB overhead for context/KV cache.
    needed = largest_gb + 1.5
    if avail < largest_gb:
        return CheckResult(
            "memory", FAIL,
            f"Largest model {largest_name} ({largest_gb:.1f} GB) exceeds {avail:.1f} GB available RAM",
            fix=f"ollama rm {largest_name} or use a smaller quantization",
            data={"largest_gb": round(largest_gb, 1), "available_gb": round(avail, 1)},
        )
    if avail < needed:
        return CheckResult(
            "memory", WARN,
            f"{largest_name} ({largest_gb:.1f} GB) fits in {avail:.1f} GB RAM but tightly — "
            f"long contexts may swap",
            data={"largest_gb": round(largest_gb, 1), "available_gb": round(avail, 1)},
        )
    return CheckResult(
        "memory", PASS,
        f"{avail:.1f} GB RAM available; largest model {largest_name} ({largest_gb:.1f} GB) fits",
        data={"largest_gb": round(largest_gb, 1), "available_gb": round(avail, 1)},
    )


# ---------------------------------------------------------------- registry

CHECKS: Dict[str, Callable[[Context], CheckResult]] = {
    "server": check_server,
    "disk": check_disk,
    "models": check_models,
    "gpu": check_gpu,
    "modelfiles": check_modelfiles,
    "memory": check_memory,
}

DEFAULT_ORDER = ["server", "disk", "models", "gpu", "modelfiles", "memory"]