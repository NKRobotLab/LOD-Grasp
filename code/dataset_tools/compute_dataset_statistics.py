#!/usr/bin/env python3
"""Compute semantic-object, instance, split, and grasp counts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-dir", type=Path, required=True)
    parser.add_argument("--grasp-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def instance_key(name: str) -> str:
    parts = Path(name).stem.split("_")
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError(name)
    return "_".join(parts[:2])


def count_grasps(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    return len(data["grasps"]["transforms"])


def main() -> None:
    args = parse_args()
    objects = sorted(args.object_dir.glob("*.obj"))
    splits = {}
    for split_name in ("train", "valid", "test"):
        path = args.split_dir / f"{split_name}.txt"
        splits[split_name] = (
            [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if path.exists()
            else []
        )
    semantic_to_split = {
        name: split for split, names in splits.items() for name in names
    }
    categories: dict[str, dict] = defaultdict(
        lambda: {
            "instances": set(),
            "semantic_objects": 0,
            "train_objects": set(),
            "valid_objects": set(),
            "test_objects": set(),
            "train_grasps": 0,
            "valid_grasps": 0,
            "test_grasps": 0,
        }
    )
    total_grasps = 0
    for object_path in objects:
        category = object_path.stem.split("_", 1)[0]
        instance = instance_key(object_path.name)
        record = categories[category]
        record["instances"].add(instance)
        record["semantic_objects"] += 1
        split = semantic_to_split.get(object_path.name)
        grasp_path = args.grasp_dir / f"{object_path.stem}.json"
        grasps = count_grasps(grasp_path) if grasp_path.is_file() else 0
        total_grasps += grasps
        if split:
            record[f"{split}_objects"].add(instance)
            record[f"{split}_grasps"] += grasps
    serializable = {}
    for category, record in sorted(categories.items()):
        serializable[category] = {
            key: len(value) if isinstance(value, set) else value
            for key, value in record.items()
        }
    result = {
        "semantic_objects": len(objects),
        "instances": len({instance_key(path.name) for path in objects}),
        "grasps": total_grasps,
        "split_semantic_objects": {key: len(value) for key, value in splits.items()},
        "categories": serializable,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
