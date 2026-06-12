#!/usr/bin/env python3
"""
Report evaluation progress over relation JSON files.

Completion is measured the same way as the runner: a relation JSON is complete
when its saved relation_scores file contains every expected relation_id.
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrioProgress:
    stem: str
    expected: int
    completed: int
    status: str
    score_path: str


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_id(value: Any) -> str:
    return str(value).strip()


def safe_filename_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_")


def relation_files(path: str) -> List[Path]:
    root = Path(path)
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.json"))


def expected_relation_ids(relation_path: Path) -> set[str]:
    try:
        relations = load_json(str(relation_path))
    except Exception:
        return set()
    if not isinstance(relations, list):
        return set()
    return {
        normalize_id(item.get("id"))
        for item in relations
        if isinstance(item, dict) and item.get("id") is not None
    }


def completed_relation_ids(score_path: Path) -> set[str]:
    if not score_path.exists():
        return set()
    try:
        scores = load_json(str(score_path))
    except Exception:
        return set()
    if not isinstance(scores, list):
        return set()
    return {
        normalize_id(item.get("relation_id"))
        for item in scores
        if isinstance(item, dict) and item.get("relation_id") is not None
    }


def score_path_for(outdir: str, model_label: str, stem: str) -> Path:
    return Path(outdir) / model_label / f"{stem}_relation_scores_{model_label}.json"


def progress_for_relation_file(relation_path: Path, outdir: str, model_label: str) -> TrioProgress:
    expected_ids = expected_relation_ids(relation_path)
    score_path = score_path_for(outdir, model_label, relation_path.stem)
    completed_ids = completed_relation_ids(score_path)

    expected = len(expected_ids)
    completed = len(expected_ids.intersection(completed_ids)) if expected_ids else 0

    if expected == 0:
        status = "empty"
    elif completed == 0:
        status = "missing"
    elif completed >= expected:
        status = "done"
    else:
        status = "partial"

    return TrioProgress(
        stem=relation_path.stem,
        expected=expected,
        completed=completed,
        status=status,
        score_path=str(score_path),
    )


def common_parent(paths: List[Path]) -> Path:
    if not paths:
        return Path(".")
    return Path(os.path.commonpath([str(path.parent) for path in paths]))


def group_key(path: Path, base: Path) -> str:
    try:
        rel_parent = path.parent.relative_to(base)
    except ValueError:
        rel_parent = path.parent
    value = str(rel_parent)
    return "." if value in ("", ".") else value


def print_summary(label: str, rows: List[TrioProgress]) -> None:
    total_files = len(rows)
    done_files = sum(1 for row in rows if row.status == "done")
    partial_files = sum(1 for row in rows if row.status == "partial")
    missing_files = sum(1 for row in rows if row.status == "missing")
    empty_files = sum(1 for row in rows if row.status == "empty")
    total_relations = sum(row.expected for row in rows)
    done_relations = sum(row.completed for row in rows)
    pct_files = (done_files / total_files * 100.0) if total_files else 0.0
    pct_relations = (done_relations / total_relations * 100.0) if total_relations else 0.0

    print(
        f"{label}: files {done_files}/{total_files} done ({pct_files:.1f}%), "
        f"relations {done_relations}/{total_relations} done ({pct_relations:.1f}%)"
    )
    if partial_files or missing_files or empty_files:
        print(f"  partial={partial_files}, missing={missing_files}, empty={empty_files}")


def print_rows(rows: List[TrioProgress], only_incomplete: bool, limit: Optional[int]) -> None:
    filtered = [
        row for row in rows
        if not only_incomplete or row.status != "done"
    ]
    if limit is not None:
        filtered = filtered[:limit]
    if not filtered:
        return

    headers = ["status", "stem", "completed", "expected"]
    widths = {header: len(header) for header in headers}
    rendered = []
    for row in filtered:
        data = {
            "status": row.status,
            "stem": row.stem,
            "completed": str(row.completed),
            "expected": str(row.expected),
        }
        rendered.append(data)
        for key, value in data.items():
            widths[key] = max(widths[key], len(value))

    print()
    print("  ".join(header.ljust(widths[header]) for header in headers))
    print("  ".join("-" * widths[header] for header in headers))
    for data in rendered:
        print("  ".join(data[header].ljust(widths[header]) for header in headers))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r", required=True, help="Relation JSON file, book directory, or root directory")
    parser.add_argument("--outdir", default="model_answers", help="Evaluation output directory")
    parser.add_argument("--model", required=True, help="Model alias/label used in output paths")
    parser.add_argument("--by-dir", action="store_true", help="Print one summary per relation subdirectory")
    parser.add_argument("--details", action="store_true", help="Print per-file progress rows")
    parser.add_argument("--only-incomplete", action="store_true", help="With --details, hide completed files")
    parser.add_argument("--limit", type=int, help="Limit per-file detail rows")
    args = parser.parse_args()

    model_label = safe_filename_part(args.model)
    paths = relation_files(args.r)
    base = Path(args.r) if Path(args.r).is_dir() else common_parent(paths)

    rows_by_group: Dict[str, List[TrioProgress]] = {}
    for path in paths:
        group = group_key(path, base) if args.by_dir else "all"
        rows_by_group.setdefault(group, []).append(
            progress_for_relation_file(path, args.outdir, model_label)
        )

    if not paths:
        print(f"No relation JSON files found under {args.r}")
        return 1

    all_rows = [row for rows in rows_by_group.values() for row in rows]
    print_summary("all", all_rows)

    if args.by_dir:
        print()
        for group in sorted(rows_by_group):
            print_summary(group, rows_by_group[group])

    if args.details:
        rows = sorted(
            all_rows,
            key=lambda row: (
                row.status == "done",
                row.status,
                row.stem,
            ),
        )
        print_rows(rows, args.only_incomplete, args.limit)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
