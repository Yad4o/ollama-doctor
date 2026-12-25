"""Command-line interface for ollama-doctor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .checks import FAIL, PASS, WARN, CHECKS, DEFAULT_ORDER, Context

USE_COLOR = sys.stdout.isatty()

_ICONS = {PASS: "✓", FAIL: "✗", WARN: "!"}
_COLORS = {PASS: "32", FAIL: "31", WARN: "33"}


def _c(text: str, color: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{color}m{text}\033[0m"


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ollama-doctor",
        description="Diagnose an Ollama installation: server, disk, models, GPU, Modelfiles, memory.",
    )
    parser.add_argument("--version", action="version", version=f"ollama-doctor {__version__}")
    parser.add_argument(
        "--check",
        help="comma-separated list of checks to run (default: all). "
        f"Available: {', '.join(DEFAULT_ORDER)}",
    )
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="directory containing Modelfiles (default: ~/Documents/Ollama-Models)",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="machine-readable output")
    parser.add_argument("--quiet", "-q", action="store_true", help="no output; exit code only")
    return parser.parse_args(argv)


def run_checks(ctx: Context, names: List[str]):
    results = []
    for name in names:
        results.append(CHECKS[name](ctx))
    return results


def _print_results(results, as_json: bool, quiet: bool) -> int:
    if as_json:
        payload = [
            {"name": r.name, "status": r.status, "message": r.message, "fix": r.fix, "data": r.data}
            for r in results
        ]
        print(json.dumps(payload, indent=2))
    elif not quiet:
        print(f"ollama-doctor v{__version__} — checking your Ollama setup\n")
        width = max(len(r.name) for r in results)
        for r in results:
            icon = _c(_ICONS[r.status], _COLORS[r.status])
            name = _c(r.name.ljust(width), "1")
            print(f"  {icon} {name}  {r.message}")
            if r.fix:
                print(f" " * (width + 6) + _c("→ " + r.fix, "2"))
        counts = {PASS: 0, FAIL: 0, WARN: 0}
        for r in results:
            counts[r.status] += 1
        print(
            f"\n{counts[FAIL]} failed, {counts[PASS]} passed, {counts[WARN]} warnings"
        )
    if any(r.status == FAIL for r in results):
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    if args.check:
        names = [n.strip() for n in args.check.split(",") if n.strip()]
        unknown = [n for n in names if n not in CHECKS]
        if unknown:
            print(
                f"error: unknown check(s): {', '.join(unknown)}. "
                f"Available: {', '.join(DEFAULT_ORDER)}",
                file=sys.stderr,
            )
            return 2
    else:
        names = list(DEFAULT_ORDER)

    ctx = Context(host=args.host, models_dir=args.models_dir)
    results = run_checks(ctx, names)
    return _print_results(results, args.as_json, args.quiet)


if __name__ == "__main__":
    sys.exit(main())