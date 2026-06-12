#!/usr/bin/env python3
"""
Rank evaluation JSON trios by estimated dialogue size.

The dynamic evaluator asks a variable number of turns depending on relation and
memory scores. This script computes the worst-case path where every relation
and every memory question falls below threshold, then optionally joins actual
turn counts from saved transcripts.
"""

import argparse
import csv
import glob
import json
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set


INSTRUCTION = """
You are an expert academic tutor designed to answer college-level textbook questions clearly, accurately, and rigorously.
Provide your answer in a couple of concise sentences.
Return your answer in JSON format using the key 'answer'.
"""


@dataclass
class SizeEstimate:
    stem: str
    worst_case_turns: int
    actual_turns: Optional[int]
    relations: int
    relation_figures: int
    first_knowledge_turns: int
    relation_turns: int
    memory_turns: int
    validation_turns: int
    grounding_knowledge_turns: int
    visual_turns: int
    unique_images_in_history: int
    question_text_tokens: int
    approx_final_text_tokens: int
    approx_final_total_tokens: int
    status: str


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def find_json_files(directory: str) -> List[str]:
    return sorted(str(item) for item in Path(directory).glob("*.json"))


def normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def text_token_estimate(text: str) -> int:
    # A deliberately simple planning estimate. Real tokenizer counts differ by
    # model, but chars/4 is useful enough for ranking samples.
    return max(1, (len(text or "") + 3) // 4)


def iter_question_texts(
    knowledge_by_fig: Dict[str, Dict[str, Any]],
    visual_by_fig: Dict[str, Dict[str, Any]],
    relations: List[Dict[str, Any]],
    relation_figures: Set[str],
) -> Iterable[str]:
    for fig in relation_figures:
        for kq in (knowledge_by_fig.get(fig, {}) or {}).get("knowledge_questions", []) or []:
            yield str(kq.get("question", "") or "")
        for vq in (visual_by_fig.get(fig, {}) or {}).get("visual_questions", []) or []:
            yield str(vq.get("question", "") or "")

    for rel in relations:
        yield str(rel.get("question", "") or "")
        for mq in rel.get("memory_questions", []) or []:
            yield str(mq.get("question", "") or "")
            validation = mq.get("validation", {}) or {}
            yield str(validation.get("validation_question") or mq.get("validation_question") or "")


def validation_count(memory_questions: List[Dict[str, Any]]) -> int:
    count = 0
    for mq in memory_questions:
        validation = mq.get("validation", {}) or {}
        if validation.get("validation_question") or mq.get("validation_question"):
            count += 1
    return count


def estimate_trio(
    stem: str,
    knowledge_path: str,
    visual_path: str,
    relation_path: str,
    transcript_path: Optional[str],
    assistant_tokens_per_turn: int,
    image_tokens: int,
) -> SizeEstimate:
    knowledge = load_json(knowledge_path)
    visual = load_json(visual_path)
    relations = load_json(relation_path)

    knowledge_by_fig = {item.get("figure_id"): item for item in knowledge or []}
    visual_by_fig = {item.get("figure_id"): item for item in visual or []}

    relation_figures: Set[str] = set()
    for rel in relations or []:
        if rel.get("figure1_name"):
            relation_figures.add(rel.get("figure1_name"))
        if rel.get("figure2_name"):
            relation_figures.add(rel.get("figure2_name"))

    first_knowledge_turns = 0
    grounding_knowledge_turns = 0
    visual_turns = 0
    for fig in relation_figures:
        kqs = (knowledge_by_fig.get(fig, {}) or {}).get("knowledge_questions", []) or []
        if kqs:
            first_knowledge_turns += 1
            grounding_knowledge_turns += max(0, len(kqs) - 1)

        vqs = (visual_by_fig.get(fig, {}) or {}).get("visual_questions", []) or []
        visual_turns += len(vqs)

    relation_turns = len(relations or [])
    memory_turns = 0
    validation_turns = 0
    for rel in relations or []:
        mqs = rel.get("memory_questions", []) or []
        memory_turns += len(mqs)
        validation_turns += validation_count(mqs)

    worst_case_turns = (
        first_knowledge_turns
        + relation_turns
        + memory_turns
        + validation_turns
        + grounding_knowledge_turns
        + visual_turns
    )

    actual_turns = None
    if transcript_path:
        try:
            transcript = load_json(transcript_path)
            if isinstance(transcript, list):
                actual_turns = len(transcript)
        except Exception:
            actual_turns = None

    question_text = "\n".join(
        iter_question_texts(knowledge_by_fig, visual_by_fig, relations or [], relation_figures)
    )
    question_text_tokens = text_token_estimate(question_text)
    instruction_tokens = text_token_estimate(INSTRUCTION)

    approx_final_text_tokens = (
        instruction_tokens
        + question_text_tokens
        + max(0, worst_case_turns - 1) * max(0, assistant_tokens_per_turn)
    )
    approx_final_total_tokens = approx_final_text_tokens + len(relation_figures) * max(0, image_tokens)

    status = "ok"
    if actual_turns is not None:
        status = "complete_transcript"

    return SizeEstimate(
        stem=stem,
        worst_case_turns=worst_case_turns,
        actual_turns=actual_turns,
        relations=relation_turns,
        relation_figures=len(relation_figures),
        first_knowledge_turns=first_knowledge_turns,
        relation_turns=relation_turns,
        memory_turns=memory_turns,
        validation_turns=validation_turns,
        grounding_knowledge_turns=grounding_knowledge_turns,
        visual_turns=visual_turns,
        unique_images_in_history=len(relation_figures),
        question_text_tokens=question_text_tokens,
        approx_final_text_tokens=approx_final_text_tokens,
        approx_final_total_tokens=approx_final_total_tokens,
        status=status,
    )


def find_transcript(transcripts_dir: Optional[str], stem: str, model: Optional[str]) -> Optional[str]:
    if not transcripts_dir:
        return None

    if model:
        safe_model = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model).strip("_")
        patterns = [
            os.path.join(transcripts_dir, safe_model, f"{stem}_transcript_{safe_model}.json"),
            os.path.join(transcripts_dir, "**", f"{stem}_transcript_{safe_model}.json"),
        ]
    else:
        patterns = [
            os.path.join(transcripts_dir, "**", f"{stem}_transcript_*.json"),
            os.path.join(transcripts_dir, f"{stem}_transcript_*.json"),
        ]

    for pattern in patterns:
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            return matches[0]
    return None


def print_table(estimates: List[SizeEstimate], limit: int) -> None:
    rows = estimates[:limit]
    if not rows:
        print("No matched JSON trios found.")
        return

    headers = [
        "rank",
        "stem",
        "worst",
        "actual",
        "rels",
        "figs",
        "mem",
        "val",
        "ground",
        "visual",
        "q_tok",
        "approx_total",
    ]
    widths = {header: len(header) for header in headers}
    rendered = []
    for idx, est in enumerate(rows, start=1):
        row = {
            "rank": str(idx),
            "stem": est.stem,
            "worst": str(est.worst_case_turns),
            "actual": "" if est.actual_turns is None else str(est.actual_turns),
            "rels": str(est.relations),
            "figs": str(est.relation_figures),
            "mem": str(est.memory_turns),
            "val": str(est.validation_turns),
            "ground": str(est.grounding_knowledge_turns),
            "visual": str(est.visual_turns),
            "q_tok": str(est.question_text_tokens),
            "approx_total": str(est.approx_final_total_tokens),
        }
        for key, value in row.items():
            widths[key] = max(widths[key], len(value))
        rendered.append(row)

    print("  ".join(header.ljust(widths[header]) for header in headers))
    print("  ".join("-" * widths[header] for header in headers))
    for row in rendered:
        print("  ".join(row[header].ljust(widths[header]) for header in headers))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", required=True, help="Directory containing knowledge JSON files")
    parser.add_argument("--v", required=True, help="Directory containing visual JSON files")
    parser.add_argument("--r", required=True, help="Directory containing relation JSON files")
    parser.add_argument("--transcripts-dir", help="Optional model_answers directory for actual turn counts")
    parser.add_argument("--model", help="Optional model label used to locate transcript files")
    parser.add_argument("--top", type=int, default=20, help="Number of largest trios to print")
    parser.add_argument("--csv", help="Optional path to write all estimates as CSV")
    parser.add_argument(
        "--assistant-tokens-per-turn",
        type=int,
        default=80,
        help="Planning estimate for each prior assistant answer in chat history",
    )
    parser.add_argument(
        "--image-tokens",
        type=int,
        default=0,
        help="Optional model-specific image token estimate per unique image in history",
    )
    args = parser.parse_args()

    for path, label in [(args.k, "--k"), (args.v, "--v"), (args.r, "--r")]:
        if not os.path.isdir(path):
            raise ValueError(f"{label} must be a directory: {path}")

    knowledge_map = {Path(path).stem: path for path in find_json_files(args.k)}
    visual_map = {Path(path).stem: path for path in find_json_files(args.v)}
    relation_files = find_json_files(args.r)

    estimates: List[SizeEstimate] = []
    skipped = 0
    for relation_path in relation_files:
        stem = Path(relation_path).stem
        knowledge_path = knowledge_map.get(stem)
        visual_path = visual_map.get(stem)
        if not knowledge_path or not visual_path:
            skipped += 1
            continue

        transcript_path = find_transcript(args.transcripts_dir, stem, args.model)
        estimates.append(
            estimate_trio(
                stem,
                knowledge_path,
                visual_path,
                relation_path,
                transcript_path,
                args.assistant_tokens_per_turn,
                args.image_tokens,
            )
        )

    estimates.sort(
        key=lambda est: (
            est.approx_final_total_tokens,
            est.worst_case_turns,
            est.unique_images_in_history,
        ),
        reverse=True,
    )

    print_table(estimates, max(1, args.top))
    if skipped:
        print(f"\nSkipped {skipped} relation file(s) without matching knowledge/visual JSON.", file=sys.stderr)

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(asdict(estimates[0]).keys()) if estimates else [])
            if estimates:
                writer.writeheader()
                for estimate in estimates:
                    writer.writerow(asdict(estimate))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
