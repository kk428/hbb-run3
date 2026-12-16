#!/usr/bin/env python3
"""
Summarize condor error files: group jobs by distinct error and print one example of each.

Usage:
  python scripts/collect_errors.py                 # *.err in the current directory
  python scripts/collect_errors.py path/to/logs    # *.err in another directory
  python scripts/collect_errors.py . --pattern "*.out" --lines 40

For each distinct error it prints how many jobs hit it, a few example job files,
and the end of one example traceback. Files with no error lines are counted as clean.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

ERROR_HINTS = re.compile(
    r"\b(error|exception|fatal|killed|failed|aborted)\b|no such file|traceback", re.IGNORECASE
)
# parts of a message that vary between jobs (addresses, counts, line numbers)
NOISE = re.compile(r"0x[0-9a-fA-F]+|\d+")


def last_traceback(lines: list[str]) -> list[str] | None:
    """Return the last Python traceback block in the file, or None."""
    starts = [i for i, line in enumerate(lines) if line.startswith("Traceback (most recent call last)")]
    if not starts:
        return None
    block = []
    for line in lines[starts[-1]:]:
        block.append(line)
        # the exception line is the first non-indented line after the frames
        if len(block) > 1 and line and not line.startswith((" ", "\t", "Traceback")):
            break
    return block


def signature(tb: list[str]) -> str:
    """Group key: deepest frame location plus the exception line."""
    frames = [line.strip() for line in tb if line.strip().startswith('File "')]
    deepest = frames[-1] if frames else ""
    return NOISE.sub("N", f"{deepest}\n{tb[-1].strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", default=".")
    parser.add_argument("--pattern", default="*.err", help="glob for log files (default *.err)")
    parser.add_argument("--lines", type=int, default=25, help="lines of each example to show")
    parser.add_argument("--examples", type=int, default=5, help="example file names per group")
    args = parser.parse_args()

    files = sorted(Path(args.directory).glob(args.pattern))
    if not files:
        print(f"No files matching {args.pattern} in {args.directory}")
        return

    groups: dict[str, list[Path]] = defaultdict(list)
    example_text: dict[str, list[str]] = {}
    clean = 0

    for path in files:
        lines = path.read_text(errors="replace").splitlines()
        tb = last_traceback(lines)
        if tb:
            key = signature(tb)
            text = tb
        else:
            error_lines = [line for line in lines if ERROR_HINTS.search(line)]
            if not error_lines:
                clean += 1
                continue
            key = "NO PYTHON TRACEBACK\n" + NOISE.sub("N", error_lines[-1].strip())
            text = lines
        groups[key].append(path)
        example_text.setdefault(key, text)

    print(f"Scanned {len(files)} files: {clean} without errors, "
          f"{len(files) - clean} with errors in {len(groups)} distinct group(s).\n")

    for n, (key, paths) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1])), 1):
        names = ", ".join(p.name for p in paths[: args.examples])
        more = f" (+{len(paths) - args.examples} more)" if len(paths) > args.examples else ""
        print("=" * 80)
        print(f"GROUP {n}: {len(paths)} job(s)")
        print(f"Files: {names}{more}")
        print("Signature (numbers replaced by N):\n  " + key.replace("\n", "\n  "))
        print(f"--- example ({paths[0].name}), last {args.lines} lines ---")
        print("\n".join(example_text[key][-args.lines:]))
        print()


if __name__ == "__main__":
    main()
