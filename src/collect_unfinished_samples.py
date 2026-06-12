#!/usr/bin/env python3
"""
Collect unfinished evaluation samples into retry directories.

A sample is considered finished when its relation_scores file contains every
relation_id expected by the corresponding relation JSON. Unfinished samples are
copied as matching knowledge/visual/relation JSON trios so the evaluator can be
rerun on only those files.
"""

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SampleStatus:
    stem: str
    book: str
    expected: int
    completed: int
    status: str
    knowledge_path: Optional[Path]
    visual_path: Optional[Path]
    relation_path: Path
    score_path: Path


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_id(value: Any) -> str:
    return str(value).strip()


def safe_filename_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_")


def json_files(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.json"))


def map_by_relative_stem(root: Path) -> Dict[tuple[str, str], Path]:
    mapping: Dict[tuple[str, str], Path] = {}
    for path in json_files(root):
        try:
            rel_parent = path.parent.relative_to(root)
            book = str(rel_parent) if str(rel_parent) != "." else ""
        except ValueError:
            book = ""
        mapping[(book, path.stem)] = path
    return mapping


def expected_ids(relation_path: Path) -> set[str]:
    try:
        relations = load_json(relation_path)
    except Exception:
        return set()
    if not isinstance(relations, list):
        return set()
    return {
        normalize_id(item.get("id"))
        for item in relations
        if isinstance(item, dict) and item.get("id") is not None
    }


def completed_ids(score_path: Path) -> set[str]:
    if not score_path.exists():
        return set()
    try:
        scores = load_json(score_path)
    except Exception:
        return set()
    if not isinstance(scores, list):
        return set()
    return {
        normalize_id(item.get("relation_id"))
        for item in scores
        if isinstance(item, dict) and item.get("relation_id") is not None
    }


def score_path(outdir: Path, model_label: str, stem: str) -> Path:
    return outdir / model_label / f"{stem}_relation_scores_{model_label}.json"


def status_for(
    relation_path: Path,
    relation_root: Path,
    knowledge_map: Dict[tuple[str, str], Path],
    visual_map: Dict[tuple[str, str], Path],
    outdir: Path,
    model_label: str,
) -> SampleStatus:
    try:
        rel_parent = relation_path.parent.relative_to(relation_root)
        book = str(rel_parent) if str(rel_parent) != "." else ""
    except ValueError:
        book = ""

    key = (book, relation_path.stem)
    exp = expected_ids(relation_path)
    score = score_path(outdir, model_label, relation_path.stem)
    done = completed_ids(score)
    completed = len(exp.intersection(done)) if exp else 0

    if not exp:
        status = "empty"
    elif completed == 0:
        status = "missing"
    elif completed >= len(exp):
        status = "done"
    else:
        status = "partial"

    knowledge_path = knowledge_map.get(key) or knowledge_map.get(("", relation_path.stem))
    visual_path = visual_map.get(key) or visual_map.get(("", relation_path.stem))
    if status != "done" and (not knowledge_path or not visual_path):
        status = "unmatched"

    return SampleStatus(
        stem=relation_path.stem,
        book=book,
        expected=len(exp),
        completed=completed,
        status=status,
        knowledge_path=knowledge_path,
        visual_path=visual_path,
        relation_path=relation_path,
        score_path=score,
    )


def copy_sample(sample: SampleStatus, dest_root: Path, preserve_books: bool) -> None:
    if not sample.knowledge_path or not sample.visual_path:
        return

    suffix = Path(sample.book) if preserve_books and sample.book else Path()
    targets = [
        (sample.knowledge_path, dest_root / "knowledge_questions" / suffix / sample.knowledge_path.name),
        (sample.visual_path, dest_root / "visual_questions" / suffix / sample.visual_path.name),
        (sample.relation_path, dest_root / "relational_questions" / suffix / sample.relation_path.name),
    ]
    for src, dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def write_manifest(samples: List[SampleStatus], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "stem": sample.stem,
            "book": sample.book,
            "status": sample.status,
            "completed": sample.completed,
            "expected": sample.expected,
            "knowledge_path": str(sample.knowledge_path) if sample.knowledge_path else None,
            "visual_path": str(sample.visual_path) if sample.visual_path else None,
            "relation_path": str(sample.relation_path),
            "score_path": str(sample.score_path),
        }
        for sample in samples
    ]
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", required=True, help="Knowledge JSON root directory")
    parser.add_argument("--v", required=True, help="Visual JSON root directory")
    parser.add_argument("--r", required=True, help="Relation JSON root directory")
    parser.add_argument("--outdir", default="model_answers", help="Evaluation output directory")
    parser.add_argument("--model", required=True, help="Model alias/label used in output paths")
    parser.add_argument("--dest", required=True, help="Destination retry root directory")
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Also collect relation JSONs with zero expected relation IDs",
    )
    parser.add_argument(
        "--status",
        choices=["missing", "partial", "unmatched", "empty", "done"],
        action="append",
        help="Collect only this status; can be repeated. Defaults to missing, partial, unmatched.",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Do not preserve book subdirectories under destination roots",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would be collected; do not copy files",
    )
    args = parser.parse_args()

    knowledge_root = Path(args.k)
    visual_root = Path(args.v)
    relation_root = Path(args.r)
    outdir = Path(args.outdir)
    dest = Path(args.dest)
    model_label = safe_filename_part(args.model)

    knowledge_map = map_by_relative_stem(knowledge_root)
    visual_map = map_by_relative_stem(visual_root)

    statuses = [
        status_for(path, relation_root, knowledge_map, visual_map, outdir, model_label)
        for path in json_files(relation_root)
    ]

    collect_statuses = set(args.status or ["missing", "partial", "unmatched"])
    if args.include_empty:
        collect_statuses.add("empty")

    unfinished = [
        sample
        for sample in statuses
        if sample.status in collect_statuses
    ]

    counts: Dict[str, int] = {}
    for sample in statuses:
        counts[sample.status] = counts.get(sample.status, 0) + 1

    print(
        "Status: "
        + ", ".join(f"{key}={counts[key]}" for key in sorted(counts))
        + f"; collecting={len(unfinished)}"
    )

    for sample in unfinished:
        book_prefix = f"{sample.book}/" if sample.book else ""
        print(f"{sample.status}: {book_prefix}{sample.stem} ({sample.completed}/{sample.expected})")

    if args.dry_run:
        return 0

    for sample in unfinished:
        copy_sample(sample, dest, preserve_books=not args.flat)

    write_manifest(unfinished, dest / "unfinished_manifest.json")
    print(f"Copied unfinished samples to {dest}")
    print(f"Wrote manifest to {dest / 'unfinished_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
