#!/usr/bin/env python3
"""Build the flat semantic-object directory expected by the training loader."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-object-root", type=Path, required=True)
    parser.add_argument("--task-grasp-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--category-map", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_category(value: str, mapping: dict) -> str:
    return str(mapping.get("source_to_canonical", {}).get(value, value)).lower()


def source_index(root: Path, mapping: dict) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in sorted(root.rglob("*.obj")):
        category = normalize_category(path.parent.name, mapping)
        stem = path.stem
        if not stem.startswith(category + "_"):
            first, separator, rest = stem.partition("_")
            normalized_first = normalize_category(first, mapping)
            stem = f"{normalized_first}_{rest}" if separator else normalized_first
        if stem in indexed:
            raise ValueError(
                f"Duplicate normalized object stem {stem}: {indexed[stem]} and {path}"
            )
        indexed[stem] = path
    return indexed


def match_source(target_stem: str, source_stems: list[str]) -> str | None:
    for source_stem in source_stems:
        if target_stem == source_stem or target_stem.startswith(source_stem + "_"):
            return source_stem
    return None


def main() -> None:
    args = parse_args()
    import yaml

    mapping = yaml.safe_load(args.category_map.read_text(encoding="utf-8")) or {}
    indexed = source_index(args.source_object_root.resolve(), mapping)
    stems = sorted(indexed, key=len, reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"copied": [], "skipped": [], "missing": []}
    for grasp_path in sorted(args.task_grasp_root.rglob("*.json")):
        if grasp_path.name.endswith("report.json"):
            continue
        target_stem = grasp_path.stem
        source_stem = match_source(target_stem, stems)
        if source_stem is None:
            report["missing"].append(target_stem)
            continue
        target = args.output_dir / f"{target_stem}.obj"
        if target.exists() and not args.overwrite:
            report["skipped"].append(target.name)
            continue
        shutil.copy2(indexed[source_stem], target)
        report["copied"].append(
            {"source": indexed[source_stem].name, "target": target.name}
        )
    report_path = args.output_dir / "build_object_dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"copied={len(report['copied'])} skipped={len(report['skipped'])} "
        f"missing={len(report['missing'])}"
    )


if __name__ == "__main__":
    main()
