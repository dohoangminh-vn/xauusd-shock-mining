"""Progress report: list every function that still raises NotImplementedError, grouped by owner.

Usage:  python scripts/todo_report.py            (table)
        python scripts/todo_report.py --owner TV2
"""

from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER_RE = re.compile(r"\[(TV\d)\]")


def _raises_not_implemented(fn: ast.FunctionDef) -> str | None:
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            call = node.exc
            name = getattr(getattr(call, "func", None), "id", None) or getattr(call, "id", None)
            if name == "NotImplementedError":
                if isinstance(call, ast.Call) and call.args and isinstance(call.args[0], ast.Constant):
                    return str(call.args[0].value)
                return ""
    return None


def collect() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                msg = _raises_not_implemented(node)
                if msg is not None:
                    owner = (OWNER_RE.search(msg) or [None, "?"])[1]
                    rows.append({"owner": owner, "file": path.relative_to(ROOT).as_posix(),
                                 "line": node.lineno, "function": node.name})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", help="TV1 | TV2 | TV3 | TV4")
    args = parser.parse_args()
    rows = [r for r in collect() if not args.owner or r["owner"] == args.owner.upper()]
    by_owner = defaultdict(list)
    for r in rows:
        by_owner[r["owner"]].append(r)
    print(f"Remaining stubs: {len(rows)}")
    for owner in sorted(by_owner):
        print(f"\n== {owner} ({len(by_owner[owner])} left) ==")
        for r in by_owner[owner]:
            print(f"  {r['file']}:{r['line']:<4} {r['function']}")


if __name__ == "__main__":
    main()
