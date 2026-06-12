#!/usr/bin/env python3
"""
Collect a hand-specified set of missing chapter JSONs into a separate folder.

The script copies matching chapter JSONs from:
  knowledge_questions/<dataset>/
  visual_questions/<dataset>/
  relational_questions/<dataset>/

It also optionally copies matching figure chapter folders when they can be
identified from the JSON metadata.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


MISSING_CHAPTERS: Dict[str, List[int]] = {
    "Astronomy": [13],
    "Neuroscience": [1, 2, 5, 7, 10, 14, 17, 18],
    "Biology": [30, 38],
    "CalculationVol1": [2, 4],
    "CalculationVol2": [2, 4],
    "CalculationVol3": [2, 4],
    "PhysicsVol1": [6, 10,],
    "PhysicsVol2": [6, 10],
}


DATASET_ALIASES = {
    "Astronomy": "Astronomy2e",
    "Neuroscience": "Behavioral_Neuroscience",
    "Biology": "Biology2e",
    # The prompt says Calculation; the repo/data usually uses Calculus.
    "CalculationVol1": "Calculus_Vol1",
    "CalculationVol2": "Calculus_Vol2",
    "CalculationVol3": "Calculus_Vol3",
    "CalculusVol1": "Calculus_Vol1",
    "CalculusVol2": "Calculus_Vol2",
    "CalculusVol3": "Calculus_Vol3",
    "PhysicsVol1": "University_Physics_Vol1",
    "PhysicsVol2": "University_Physics_Vol2",
}

FULL_TEXTBOOK_ALIASES = {
    "full calculations text book": ["Calculus_Vol1", "Calculus_Vol2", "Calculus_Vol3"],
    "full calculation text book": ["Calculus_Vol1", "Calculus_Vol2", "Calculus_Vol3"],
    "full calculus text book": ["Calculus_Vol1", "Calculus_Vol2", "Calculus_Vol3"],
    "full calculus textbook": ["Calculus_Vol1", "Calculus_Vol2", "Calculus_Vol3"],
}


SOURCE_ROOTS = {
    "knowledge_questions": "knowledge_questions",
    "visual_questions": "visual_questions",
    "relational_questions": "relational_questions",
}


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def find_chapter_file(root: Path, dataset: str, chapter_id: int) -> Optional[Path]:
    dataset_dir = root / dataset
    if not dataset_dir.exists():
        return None

    matches = sorted(dataset_dir.glob(f"c{chapter_id}-*.json"))
    if matches:
        return matches[0]

    # Fallback for zero-padded variants, just in case.
    matches = sorted(dataset_dir.glob(f"c{chapter_id:02d}-*.json"))
    if matches:
        return matches[0]
    return None


def list_chapter_ids(root: Path, dataset: str) -> List[int]:
    dataset_dir = root / dataset
    if not dataset_dir.exists():
        return []

    chapter_ids = []
    for path in dataset_dir.glob("c*-*.json"):
        match = re.match(r"c(\d+)-", path.name)
        if match:
            chapter_ids.append(int(match.group(1)))
    return sorted(set(chapter_ids))


def copy_file(src: Path, dst: Path, dry_run: bool) -> None:
    print(f"copy {src} -> {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def iter_records(data: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
    elif isinstance(data, dict):
        yield data


def collect_figure_subdirs(paths: Iterable[Path]) -> Set[str]:
    subdirs: Set[str] = set()
    for path in paths:
        try:
            data = load_json(path)
        except Exception:
            continue
        for record in iter_records(data):
            chapter = record.get("chapter")
            textbook = record.get("textbook")
            if chapter and textbook:
                subdirs.add(f"{chapter}-{textbook}")
    return subdirs


def copy_figures(
    figure_root: Path,
    dest_root: Path,
    dataset: str,
    figure_subdirs: Set[str],
    dry_run: bool,
) -> None:
    dataset_figure_root = figure_root / dataset
    if not dataset_figure_root.exists():
        print(f"[warn] figure dataset folder not found: {dataset_figure_root}")
        return

    for subdir in sorted(figure_subdirs):
        src = dataset_figure_root / subdir
        if not src.exists():
            print(f"[warn] figure chapter folder not found: {src}")
            continue
        dst = dest_root / "figures" / dataset / subdir
        print(f"copytree {src} -> {dst}")
        if dry_run:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)


def parse_extra_item(raw: str) -> Tuple[str, int]:
    if ":" not in raw:
        raise argparse.ArgumentTypeError("expected DATASET:CHAPTER_ID, e.g. Astronomy:13")
    dataset, chapter = raw.split(":", 1)
    return dataset.strip(), int(chapter.strip())


def parse_missing_text(raw: str) -> Tuple[Dict[str, List[int]], Set[str]]:
    text = raw.replace("\n", " ")
    text = re.sub(r"\band\b", ",", text, flags=re.IGNORECASE)

    known_datasets = sorted(DATASET_ALIASES.keys(), key=len, reverse=True)
    dataset_pattern = "|".join(re.escape(name) for name in known_datasets)
    marker_re = re.compile(rf"\b({dataset_pattern})\b", re.IGNORECASE)
    markers = list(marker_re.finditer(text))

    parsed: Dict[str, List[int]] = {}
    for idx, marker in enumerate(markers):
        raw_name = marker.group(1)
        canonical_name = next(
            name for name in known_datasets
            if name.lower() == raw_name.lower()
        )
        start = marker.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
        segment = text[start:end]
        chapter_ids = [int(value) for value in re.findall(r"\b\d+\b", segment)]
        if chapter_ids:
            parsed.setdefault(canonical_name, []).extend(chapter_ids)

    full_textbooks = {
        phrase
        for phrase in FULL_TEXTBOOK_ALIASES
        if phrase in text.lower()
    }
    return parsed, full_textbooks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=".", help="Root containing knowledge/visual/relational folders")
    parser.add_argument("--dest", required=True, help="Destination folder for collected data")
    parser.add_argument("--figures-root", default="figures", help="Root figures folder")
    parser.add_argument("--copy-figures", action="store_true", help="Also copy matching figure chapter folders")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without copying")
    parser.add_argument(
        "--extra",
        action="append",
        type=parse_extra_item,
        help="Add another missing chapter as DATASET:ID; can be repeated",
    )
    parser.add_argument(
        "--from-text",
        help="Parse missing chapters from text like 'Astronomy 13, Neuroscience 1, 2'",
    )
    parser.add_argument(
        "--from-text-file",
        help="Read missing-chapter text from a file",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root)
    dest_root = Path(args.dest)
    figure_root = source_root / args.figures_root

    missing = {key: list(value) for key, value in MISSING_CHAPTERS.items()}
    full_textbooks: Set[str] = set()
    raw_text_parts = []
    if args.from_text:
        raw_text_parts.append(args.from_text)
    if args.from_text_file:
        raw_text_parts.append(Path(args.from_text_file).read_text(encoding="utf-8"))
    if raw_text_parts:
        missing = {}
        parsed, full_textbooks = parse_missing_text(" ".join(raw_text_parts))
        for dataset, chapter_ids in parsed.items():
            missing.setdefault(dataset, []).extend(chapter_ids)

    for dataset, chapter_id in args.extra or []:
        missing.setdefault(dataset, []).append(chapter_id)

    for phrase in full_textbooks:
        for dataset in FULL_TEXTBOOK_ALIASES[phrase]:
            chapter_ids = list_chapter_ids(source_root / "relational_questions", dataset)
            if not chapter_ids:
                print(f"[warn] no chapters found for full textbook dataset: {dataset}")
            missing.setdefault(dataset, []).extend(chapter_ids)

    manifest = []
    for raw_dataset, chapter_ids in missing.items():
        dataset = DATASET_ALIASES.get(raw_dataset, raw_dataset)
        for chapter_id in sorted(set(chapter_ids)):
            copied_paths: List[Path] = []
            missing_sources: List[str] = []

            for dest_group, src_group in SOURCE_ROOTS.items():
                src = find_chapter_file(source_root / src_group, dataset, chapter_id)
                if src is None:
                    missing_sources.append(f"{src_group}/{dataset}/c{chapter_id}-*.json")
                    continue

                dst = dest_root / dest_group / dataset / src.name
                copy_file(src, dst, args.dry_run)
                copied_paths.append(src)

            if args.copy_figures and copied_paths:
                figure_subdirs = collect_figure_subdirs(copied_paths)
                copy_figures(figure_root, dest_root, dataset, figure_subdirs, args.dry_run)

            manifest.append(
                {
                    "requested_dataset": raw_dataset,
                    "dataset": dataset,
                    "chapter_id": chapter_id,
                    "copied": [str(path) for path in copied_paths],
                    "missing_sources": missing_sources,
                }
            )

            for missing_source in missing_sources:
                print(f"[warn] missing source: {missing_source}")

    manifest_path = dest_root / "missing_chapters_manifest.json"
    print(f"write manifest {manifest_path}")
    if not args.dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
