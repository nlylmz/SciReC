#!/usr/bin/env python3
"""
Parallel batch runner for generate_dynamic_dialogue.py.

This parallelizes only across independent JSON trios matched by filename stem:
knowledge/<stem>.json, visual/<stem>.json, relation/<stem>.json.

Each trio runs in a separate process so chat/session state remains isolated.
The ordered multi-turn dialogue inside each trio is still sequential.
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class TrioTask:
    stem: str
    knowledge_path: str
    visual_path: str
    relation_path: str
    figure_dir: str
    model_name: str
    model_label: str
    outdir: str
    threshold: float
    debug: bool
    resume: bool


@dataclass(frozen=True)
class TrioResult:
    stem: str
    status: str
    transcript_path: Optional[str] = None
    relation_scores_path: Optional[str] = None
    error: Optional[str] = None
    traceback: Optional[str] = None
    seconds: float = 0.0


def find_json_files_in_dir(directory: str) -> List[str]:
    path = Path(directory)
    if not path.exists() or not path.is_dir():
        return []
    return sorted(str(item) for item in path.glob("*.json"))


def load_env_file(path: str) -> None:
    """Load simple KEY=VALUE lines into os.environ without external deps."""
    env_path = Path(path)
    if not env_path.exists():
        print(f"Env file {path} not found; continuing with current environment.")
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def build_tasks(
    knowledge_dir: str,
    visual_dir: str,
    relation_dir: str,
    figure_dir: str,
    model_name: str,
    outdir: str,
    threshold: float,
    debug: bool,
    resume: bool,
) -> tuple[List[TrioTask], List[str]]:
    import src.generate_dynamic_dialogue as gdd

    relation_files = find_json_files_in_dir(relation_dir)
    knowledge_map = {Path(path).stem: path for path in find_json_files_in_dir(knowledge_dir)}
    visual_map = {Path(path).stem: path for path in find_json_files_in_dir(visual_dir)}
    model_label = gdd.safe_filename_part(model_name)
    model_outdir = os.path.join(outdir, model_label)

    tasks: List[TrioTask] = []
    skipped: List[str] = []

    for relation_path in relation_files:
        stem = Path(relation_path).stem
        knowledge_path = knowledge_map.get(stem)
        visual_path = visual_map.get(stem)

        if not knowledge_path or not visual_path:
            skipped.append(
                f"{relation_path}: matching knowledge or visual JSON not found "
                f"(stem={stem})"
            )
            continue

        relation_scores_path = os.path.join(
            model_outdir,
            f"{stem}_relation_scores_{model_label}.json",
        )
        if resume:
            try:
                relations = gdd.load_json_or_raise(relation_path)
            except Exception as exc:
                skipped.append(f"{relation_path}: could not read relation JSON for resume check: {exc}")
                continue
            if gdd.relation_scores_complete(relations, relation_scores_path):
                skipped.append(f"{relation_path}: already complete ({relation_scores_path})")
                continue

        tasks.append(
            TrioTask(
                stem=stem,
                knowledge_path=knowledge_path,
                visual_path=visual_path,
                relation_path=relation_path,
                figure_dir=figure_dir,
                model_name=model_name,
                model_label=model_label,
                outdir=model_outdir,
                threshold=threshold,
                debug=debug,
                resume=resume,
            )
        )

    return tasks, skipped


def run_trio(task: TrioTask) -> TrioResult:
    import src.generate_dynamic_dialogue as gdd

    started = time.monotonic()
    try:
        os.makedirs(task.outdir, exist_ok=True)
        log_dir = os.path.join(task.outdir, "dialogue_logs")
        os.makedirs(log_dir, exist_ok=True)
        gdd.LOGFILE = os.path.join(
            log_dir,
            f"{task.stem}_dialogue_debug_{task.model_label}.log",
        )

        knowledge = gdd.load_json_or_raise(task.knowledge_path)
        visual = gdd.load_json_or_raise(task.visual_path)
        relations = gdd.load_json_or_raise(task.relation_path)

        transcript_path = os.path.join(
            task.outdir,
            f"{task.stem}_transcript_{task.model_label}.json",
        )
        relation_scores_path = os.path.join(
            task.outdir,
            f"{task.stem}_relation_scores_{task.model_label}.json",
        )

        if task.resume and gdd.relation_scores_complete(relations, relation_scores_path):
            return TrioResult(
                stem=task.stem,
                status="skipped",
                transcript_path=transcript_path,
                relation_scores_path=relation_scores_path,
                seconds=time.monotonic() - started,
            )

        gdd.run_dynamic_dialogue_from_files(
            knowledge,
            visual,
            relations,
            task.figure_dir,
            task.model_name,
            gdd.ask_question,
            task.threshold,
            debug=task.debug,
            transcript_path=transcript_path,
            relation_scores_path=relation_scores_path,
        )

        return TrioResult(
            stem=task.stem,
            status="processed",
            transcript_path=transcript_path,
            relation_scores_path=relation_scores_path,
            seconds=time.monotonic() - started,
        )
    except Exception as exc:
        return TrioResult(
            stem=task.stem,
            status="failed",
            error=str(exc),
            traceback=traceback.format_exc(),
            seconds=time.monotonic() - started,
        )


def print_result(result: TrioResult, show_tracebacks: bool) -> None:
    elapsed = f"{result.seconds:.1f}s"
    if result.status == "processed":
        print(f"[ok] {result.stem} ({elapsed})")
        print(f"     transcript: {result.transcript_path}")
        print(f"     scores:     {result.relation_scores_path}")
        return

    if result.status == "skipped":
        print(f"[skip] {result.stem} already complete ({elapsed})")
        print(f"       scores: {result.relation_scores_path}")
        return

    print(f"[failed] {result.stem} ({elapsed}): {result.error}", file=sys.stderr)
    if show_tracebacks and result.traceback:
        print(result.traceback, file=sys.stderr)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", required=True, help="Directory containing knowledge JSON files")
    parser.add_argument("--v", required=True, help="Directory containing visual JSON files")
    parser.add_argument("--r", required=True, help="Directory containing relation JSON files")
    parser.add_argument("--f", default="figures", help="Directory containing figure images")
    parser.add_argument("--model", default="Qwen3.5-9B", help="Model alias or served model id")
    parser.add_argument("--outdir", default="model_answers", help="Output directory")
    parser.add_argument("--jobs", type=positive_int, default=2, help="Parallel worker processes")
    parser.add_argument("--threshold", type=float, default=7, help="Correctness threshold")
    parser.add_argument("--debug", action="store_true", help="Print debug from each worker")
    parser.add_argument("--fail-fast", action="store_true", help="Stop after the first failed trio")
    parser.add_argument("--tracebacks", action="store_true", help="Print worker tracebacks")
    parser.add_argument("--env-file", default=".env", help="Env file to load before running")
    parser.add_argument("--no-env-file", action="store_true", help="Do not load an env file")
    parser.add_argument("--resume", action="store_true",
                        help="skip JSON trios whose relation score file already contains all expected relations")
    args = parser.parse_args()

    if not args.no_env_file and args.env_file:
        load_env_file(args.env_file)

    for directory_arg, label in [(args.k, "--k"), (args.v, "--v"), (args.r, "--r")]:
        if not os.path.isdir(directory_arg):
            raise ValueError(f"{label} must be a directory for parallel batch mode: {directory_arg}")

    import src.generate_dynamic_dialogue as gdd

    model_label = gdd.safe_filename_part(args.model)
    model_outdir = os.path.join(args.outdir, model_label)
    os.makedirs(model_outdir, exist_ok=True)
    tasks, skipped = build_tasks(
        args.k,
        args.v,
        args.r,
        args.f,
        args.model,
        args.outdir,
        args.threshold,
        args.debug,
        args.resume,
    )

    if not tasks:
        print("No matched JSON trios need processing.", file=sys.stderr)
        for message in skipped:
            print(f"[skipped] {message}", file=sys.stderr)
        return 0

    print(
        f"Running {len(tasks)} matched trio(s) with jobs={args.jobs}, "
        f"model={args.model}, outdir={model_outdir}"
    )
    for message in skipped:
        print(f"[skipped] {message}")

    processed = 0
    failed = 0
    skipped_done = 0
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")

    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=args.jobs,
        mp_context=context,
    )
    try:
        future_to_task = {executor.submit(run_trio, task): task for task in tasks}

        for future in concurrent.futures.as_completed(future_to_task):
            result = future.result()
            print_result(result, args.tracebacks)

            if result.status == "processed":
                processed += 1
            elif result.status == "skipped":
                skipped_done += 1
            else:
                failed += 1
                if args.fail_fast:
                    for pending in future_to_task:
                        pending.cancel()
                    break
    finally:
        should_stop_fast = args.fail_fast and failed > 0
        executor.shutdown(wait=not should_stop_fast, cancel_futures=should_stop_fast)

    elapsed = time.monotonic() - started
    print(
        f"Parallel batch complete in {elapsed:.1f}s. "
        f"Processed={processed}, failed={failed}, skipped={len(skipped) + skipped_done}"
    )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
