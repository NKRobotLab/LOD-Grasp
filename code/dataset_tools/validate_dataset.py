#!/usr/bin/env python3
"""Validate POAGraspNet filenames, split isolation, files, and grasp matrices."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


NAME = re.compile(
    r"^(knife|hammer|brush|drill|spoon|mug|pan|fork|key|spatula)_\d+_[A-Za-z]+_(Up|Down|Left|Right|Front|Back)\.obj$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-dir", type=Path, required=True)
    parser.add_argument("--grasp-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    return parser.parse_args()


def instance(name: str) -> str:
    parts = Path(name).stem.split("_")
    return "_".join(parts[:2])


def main() -> None:
    args = parse_args()
    errors = []
    object_names = {path.name for path in args.object_dir.glob("*.obj")}
    split_names: dict[str, list[str]] = {}
    for split in ("train", "valid", "test"):
        path = args.split_dir / f"{split}.txt"
        if path.exists():
            split_names[split] = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    for split, names in split_names.items():
        if len(names) != len(set(names)):
            errors.append(f"{split}: duplicate semantic filenames")
        for name in names:
            if not NAME.fullmatch(name):
                errors.append(f"{split}: invalid normalized name {name}")
            if name not in object_names:
                errors.append(f"{split}: missing object {name}")
            grasp_path = args.grasp_dir / f"{Path(name).stem}.json"
            if not grasp_path.is_file():
                errors.append(f"{split}: missing grasp JSON {grasp_path.name}")
                continue
            try:
                data = json.loads(grasp_path.read_text(encoding="utf-8"))
                for index, pose in enumerate(data["grasps"]["transforms"]):
                    matrix = np.asarray(pose, dtype=float)
                    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                        errors.append(f"{grasp_path.name}: invalid transform {index}")
                        break
            except Exception as exc:
                errors.append(f"{grasp_path.name}: {exc}")
    for first, first_names in split_names.items():
        for second, second_names in split_names.items():
            if first >= second:
                continue
            overlap = {instance(name) for name in first_names} & {
                instance(name) for name in second_names
            }
            if overlap:
                errors.append(f"{first}/{second} instance leakage: {sorted(overlap)}")
    print(
        f"objects={len(object_names)} splits={{{', '.join(f'{k}: {len(v)}' for k, v in split_names.items())}}} "
        f"errors={len(errors)}"
    )
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
