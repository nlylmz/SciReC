#!/usr/bin/env python3
"""
Diagnose why evaluation samples are empty, missing, partial, or incomplete.

This separates input-file problems from output/result problems:
- input_empty: relation JSON is an empty list
- input_no_ids: relation objects exist but none have id
- input_bad_shape: relation JSON is not a list
- result_missing: expected relation IDs exist but score file is absent
- result_partial: score file exists but not all relation IDs are complete
- result_done: all expected relation IDs are complete
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_json(path: Path) -> tuple[Optional[Any], Optional[str]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except Exception as exc:
        return None, str(exc)


def safe_filename_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_")


def normalize_id(value: Any) -> str:
    return str(value).strip()


def json_files(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.json"))


def score_path(outdir: Path, model_label: str, stem: str) -> Path:
    return outdir / model_label / f"{stem}_relation_scores_{model_label}.json"


def relation_input_diagnosis(relation_path: Path) -> Dict[str, Any]:
    data, error = load_json(relation_path)
    if error:
        return {
            "input_status": "input_invalid_json",
            "input_error": error,
            "relation_count": None,
            "expected_ids": [],
            "records_missing_id": None,
        }

    if not isinstance(data, list):
        return {
            "input_status": "input_bad_shape",
            "input_error": f"expected list, got {type(data).__name__}",
            "relation_count": None,
            "expected_ids": [],
            "records_missing_id": None,
        }

    expected_ids = [
        normalize_id(item.get("id"))
        for item in data
        if isinstance(item, dict) and item.get("id") is not None
    ]
    records_missing_id = sum(
        1
        for item in data
        if isinstance(item, dict) and item.get("id") is None
    )
    non_dict_records = sum(1 for item in data if not isinstance(item, dict))

    if not data:
        input_status = "input_empty"
    elif not expected_ids:
        input_status = "input_no_ids"
    elif records_missing_id or non_dict_records:
        input_status = "input_some_missing_ids"
    else:
        input_status = "input_ok"

    return {
        "input_status": input_status,
        "input_error": None,
        "relation_count": len(data),
        "expected_ids": expected_ids,
        "records_missing_id": records_missing_id,
        "non_dict_records": non_dict_records,
    }


def result_diagnosis(score_file: Path, expected_ids: List[str]) -> Dict[str, Any]:
    expected_set = set(expected_ids)
    if not expected_set:
        return {
            "result_status": "not_applicable",
            "completed_ids": [],
            "missing_ids": [],
            "extra_ids": [],
            "result_error": None,
        }

    if not score_file.exists():
        return {
            "result_status": "result_missing",
            "completed_ids": [],
            "missing_ids": sorted(expected_set),
            "extra_ids": [],
            "result_error": "score file does not exist",
        }

    data, error = load_json(score_file)
    if error:
        return {
            "result_status": "result_invalid_json",
            "completed_ids": [],
            "missing_ids": sorted(expected_set),
            "extra_ids": [],
            "result_error": error,
        }

    if not isinstance(data, list):
        return {
            "result_status": "result_bad_shape",
            "completed_ids": [],
            "missing_ids": sorted(expected_set),
            "extra_ids": [],
            "result_error": f"expected list, got {type(data).__name__}",
        }

    completed_ids = {
        normalize_id(item.get("relation_id"))
        for item in data
        if isinstance(item, dict) and item.get("relation_id") is not None
    }
    missing_ids = expected_set - completed_ids
    extra_ids = completed_ids - expected_set
    result_status = "result_done" if not missing_ids else "result_partial"

    return {
        "result_status": result_status,
        "completed_ids": sorted(completed_ids),
        "missing_ids": sorted(missing_ids),
        "extra_ids": sorted(extra_ids),
        "result_error": None,
    }


def diagnose_one(relation_path: Path, relation_root: Path, outdir: Path, model_label: str) -> Dict[str, Any]:
    input_info = relation_input_diagnosis(relation_path)
    score_file = score_path(outdir, model_label, relation_path.stem)
    result_info = result_diagnosis(score_file, input_info["expected_ids"])

    try:
        rel_parent = relation_path.parent.relative_to(relation_root)
        book = str(rel_parent) if str(rel_parent) != "." else ""
    except ValueError:
        book = ""

    return {
        "stem": relation_path.stem,
        "book": book,
        "relation_path": str(relation_path),
        "score_path": str(score_file),
        **input_info,
        **result_info,
    }


def print_report(items: List[Dict[str, Any]], show_ids: bool) -> None:
    for item in items:
        book_prefix = f"{item['book']}/" if item["book"] else ""
        print(f"{book_prefix}{item['stem']}")
        print(f"  input:  {item['input_status']}")
        if item.get("input_error"):
            print(f"          {item['input_error']}")
        print(f"          relations={item['relation_count']}, expected_ids={len(item['expected_ids'])}")
        if item.get("records_missing_id"):
            print(f"          records_missing_id={item['records_missing_id']}")
        if item.get("non_dict_records"):
            print(f"          non_dict_records={item['non_dict_records']}")
        print(f"  result: {item['result_status']}")
        if item.get("result_error"):
            print(f"          {item['result_error']}")
        print(f"          completed={len(item['completed_ids'])}, missing={len(item['missing_ids'])}")
        if show_ids and item["missing_ids"]:
            print(f"          missing_ids={', '.join(item['missing_ids'])}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r", required=True, help="Relation JSON file, book directory, or root directory")
    parser.add_argument("--outdir", default="model_answers", help="Evaluation output directory")
    parser.add_argument("--model", required=True, help="Model alias/label used in output paths")
    parser.add_argument(
        "--status",
        choices=[
            "input_empty",
            "input_no_ids",
            "input_bad_shape",
            "input_invalid_json",
            "input_some_missing_ids",
            "input_ok",
            "result_missing",
            "result_partial",
            "result_done",
        ],
        action="append",
        help="Only show samples matching this input/result status; can be repeated",
    )
    parser.add_argument("--show-ids", action="store_true", help="Print missing relation IDs")
    parser.add_argument("--json", help="Optional path to write full JSON diagnosis")
    args = parser.parse_args()

    relation_root = Path(args.r)
    model_label = safe_filename_part(args.model)
    items = [
        diagnose_one(path, relation_root if relation_root.is_dir() else relation_root.parent, Path(args.outdir), model_label)
        for path in json_files(relation_root)
    ]

    if args.status:
        wanted = set(args.status)
        items = [
            item for item in items
            if item["input_status"] in wanted or item["result_status"] in wanted
        ]

    print_report(items, args.show_ids)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(items, fh, indent=2, ensure_ascii=False)
        print(f"Wrote diagnosis to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
