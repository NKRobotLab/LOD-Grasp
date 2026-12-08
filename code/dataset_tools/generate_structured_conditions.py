#!/usr/bin/env python3
"""Generate Stage-I strict part-orientation phrases from semantic filenames."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SEMANTIC_NAME = re.compile(
    r"^(?P<category>[a-z]+)_(?P<instance>\d+)_(?P<part>[A-Za-z]+)_(?P<orientation>Up|Down|Left|Right|Front|Back)$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_semantic_stem(stem: str) -> dict:
    match = SEMANTIC_NAME.fullmatch(stem)
    if not match:
        raise ValueError(f"Unexpected semantic filename: {stem}")
    value = match.groupdict()
    value["strict_phrase"] = f"{value['part'].lower()} {value['orientation'].lower()}"
    return value


def main() -> None:
    args = parse_args()
    result = {}
    errors = []
    for path in sorted(args.object_dir.glob("*.obj")):
        try:
            record = parse_semantic_stem(path.stem)
            result[path.stem] = {"task1": record["strict_phrase"]}
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise SystemExit("\n".join(errors))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {len(result)} strict conditions to {args.output}")


if __name__ == "__main__":
    main()
