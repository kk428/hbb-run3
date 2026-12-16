#!/usr/bin/env python3
"""
Claude Code PostToolUse hook: after an Edit/Write to a .py file, check it for
syntax errors and real bugs (undefined names, etc.).

Only problems that are NEW compared with the last git commit are reported, so
existing issues in the file don't block every edit. Exit code 2 sends the
message back to the model so it has to fix the problem.

Uses ruff if it is installed (rules F and E9, minus unused-import/variable
warnings); otherwise falls back to a plain syntax check.
"""

from __future__ import annotations

import json
import py_compile
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

RUFF_ARGS = ["--select", "F,E9", "--ignore", "F401,F403,F405,F841", "--output-format", "json"]


def ruff_issues(path: Path) -> list[dict]:
    result = subprocess.run(
        ["ruff", "check", "--no-cache", *RUFF_ARGS, str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return []


def committed_version(path: Path) -> Path | None:
    """Write the HEAD version of the file to a temp file, if it exists in git."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        return None
    result = subprocess.run(["git", "show", f"HEAD:{rel}"], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    tmp = Path(tempfile.mkstemp(suffix=".py")[1])
    tmp.write_text(result.stdout)
    return tmp


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    file_path = (data.get("tool_input") or {}).get("file_path", "")
    path = Path(file_path)
    if path.suffix != ".py" or not path.is_file():
        return 0

    if shutil.which("ruff") is None:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as err:
            print(f"Syntax error after your edit to {path}:\n{err.msg}", file=sys.stderr)
            return 2
        return 0

    current = ruff_issues(path)
    if not current:
        return 0

    old_counts: Counter = Counter()
    old = committed_version(path)
    if old is not None:
        old_counts = Counter((i["code"], i["message"]) for i in ruff_issues(old))
        old.unlink(missing_ok=True)

    new = []
    for issue in current:
        key = (issue["code"], issue["message"])
        if old_counts[key] > 0:
            old_counts[key] -= 1
        else:
            new.append(issue)

    if not new:
        return 0

    lines = [f"Your edit to {path} introduced {len(new)} problem(s). Fix them before continuing:"]
    for issue in new:
        row = issue.get("location", {}).get("row", "?")
        lines.append(f"  line {row}: {issue.get('code') or 'syntax'} {issue['message']}")
    print("\n".join(lines), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
