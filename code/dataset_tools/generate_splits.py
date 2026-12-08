#!/usr/bin/env python3
"""Create category-stratified train/valid splits grouped by object instance.

The retained final dataset uses an 80/20 train/validation split with seed 7.
It does not contain an independent test split.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--valid-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def instance_key(filename: str) -> str:
    parts = Path(filename).stem.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return "_".join(parts[:2])
    raise ValueError(f"Cannot extract category/instance from {filename}")


def category(instance: str) -> str:
    return instance.split("_", 1)[0]


def write(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in sorted(names)), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not 0.0 < args.valid_ratio < 1.0:
        raise ValueError("valid-ratio must be between 0 and 1.")
    instance_to_semantics: dict[str, list[str]] = defaultdict(list)
    for path in sorted(args.object_dir.glob("*.obj")):
        instance_to_semantics[instance_key(path.name)].append(path.name)
    if not instance_to_semantics:
        raise FileNotFoundError(f"No OBJ files in {args.object_dir}")

    grouped: dict[str, list[str]] = defaultdict(list)
    for key in instance_to_semantics:
        grouped[category(key)].append(key)
    rng = random.Random(args.seed)
    valid_instances = set()
    for name, keys in sorted(grouped.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        count = round(len(keys) * args.valid_ratio)
        count = max(1, min(count, len(keys) - 1)) if len(keys) > 1 else 0
        valid_instances.update(keys[:count])
        print(f"{name}: total={len(keys)} train={len(keys)-count} valid={count}")

    train, valid = [], []
    for key, names in instance_to_semantics.items():
        (valid if key in valid_instances else train).extend(names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write(args.output_dir / "train.txt", train)
    write(args.output_dir / "valid.txt", valid)
    train_instances = {instance_key(name) for name in train}
    valid_instances_check = {instance_key(name) for name in valid}
    overlap = train_instances & valid_instances_check
    if overlap:
        raise RuntimeError(f"Instance leakage: {sorted(overlap)}")
    print(
        f"semantic_objects={len(train)+len(valid)} instances={len(instance_to_semantics)} "
        f"train={len(train)} valid={len(valid)} overlap=0"
    )


if __name__ == "__main__":
    main()
