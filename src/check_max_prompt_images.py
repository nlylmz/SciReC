#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_json_files(directory: str) -> List[str]:
    return sorted(str(p) for p in Path(directory).glob("*.json"))


def as_list(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return data
    raise ValueError("Expected top-level JSON array")


def get_first_knowledge_question(know_record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not know_record:
        return None
    questions = know_record.get("knowledge_questions", []) or []
    return questions[0] if questions else None


def get_remaining_knowledge_questions(know_record: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not know_record:
        return []
    questions = know_record.get("knowledge_questions", []) or []
    return questions[1:] if len(questions) > 1 else []


def get_visual_questions(vis_record: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not vis_record:
        return []
    return vis_record.get("visual_questions", []) or []


def normalize_id(value: Any) -> str:
    return str(value).strip()


def normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def question_id_or_fallback(q: Dict[str, Any], prefix: str, idx: int) -> str:
    return normalize_id(q.get("id", f"{prefix}_{idx}"))


def figure_to_image_key(fig: Optional[str], chapter: Optional[str], textbook: Optional[str]) -> Optional[str]:
    if not fig:
        return None

    filename = f"{fig}.png"
    if chapter and textbook:
        return os.path.join(f"{chapter}-{textbook}", filename)
    return filename


def find_connected_relation(relations: List[Dict[str, Any]], figures: Set[str]) -> Optional[int]:
    for i, relation in enumerate(relations):
        f1 = relation.get("figure1_name")
        f2 = relation.get("figure2_name")
        if f1 in figures or f2 in figures:
            return i
    return None


def simulate_trio(
    knowledge: List[Dict[str, Any]],
    visual: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    assume_all_relations_fail: bool,
) -> Tuple[int, List[Dict[str, Any]]]:
    know_by_fig = {rec.get("figure_id"): rec for rec in knowledge or []}
    vis_by_fig = {rec.get("figure_id"): rec for rec in visual or []}
    rel_queue = list(relations or [])

    seen_images_by_session: Dict[str, Set[str]] = {}
    used_knowledge_figure_ids: List[str] = []
    used_grounding_questions: Dict[str, Set[str]] = {}
    used_memory_ids: Set[str] = set()
    memory_results: Dict[str, Dict[str, Any]] = {}

    max_images = 0
    records: List[Dict[str, Any]] = []

    def record_request(
        qtype: str,
        figure: Optional[str],
        chapter: Optional[str],
        textbook: Optional[str],
        relation_id: Optional[str],
        question_id: Optional[str],
    ) -> None:
        nonlocal max_images

        session_key = f"{chapter}_{textbook}"
        seen_images = seen_images_by_session.setdefault(session_key, set())

        current_image = figure_to_image_key(figure, chapter, textbook)
        prompt_images = set(seen_images)
        if current_image:
            prompt_images.add(current_image)

        count = len(prompt_images)
        max_images = max(max_images, count)

        records.append(
            {
                "prompt_image_count": count,
                "qtype": qtype,
                "figure": figure,
                "relation_id": relation_id,
                "question_id": question_id,
                "chapter": chapter,
                "textbook": textbook,
                "images_in_prompt": sorted(prompt_images),
            }
        )

        if current_image:
            seen_images.add(current_image)

    def ask_grounding_for_figure(
        fig: str,
        skip_ids: Set[str],
        skip_texts: Set[str],
        rel_ctx: Dict[str, Any],
        relation_id: str,
    ) -> None:
        if fig not in used_grounding_questions:
            used_grounding_questions[fig] = set()

        krec = know_by_fig.get(fig)
        for idx, kq in enumerate(get_remaining_knowledge_questions(krec)):
            qid = question_id_or_fallback(kq, "KNOW", idx)
            qtext_norm = normalize_text(kq.get("question", ""))
            if (
                normalize_id(qid) in used_grounding_questions[fig]
                or normalize_id(qid) in skip_ids
                or qtext_norm in skip_texts
            ):
                continue

            record_request(
                qtype="knowledge",
                figure=fig,
                chapter=rel_ctx.get("chapter"),
                textbook=rel_ctx.get("textbook"),
                relation_id=relation_id,
                question_id=qid,
            )
            used_grounding_questions[fig].add(normalize_id(qid))

        vrec = vis_by_fig.get(fig)
        for idx, vq in enumerate(get_visual_questions(vrec)):
            vid = question_id_or_fallback(vq, "VIS", idx)
            qtext_norm = normalize_text(vq.get("question", ""))
            if (
                normalize_id(vid) in used_grounding_questions[fig]
                or normalize_id(vid) in skip_ids
                or qtext_norm in skip_texts
            ):
                continue

            record_request(
                qtype="visual",
                figure=fig,
                chapter=rel_ctx.get("chapter"),
                textbook=rel_ctx.get("textbook"),
                relation_id=relation_id,
                question_id=vid,
            )
            used_grounding_questions[fig].add(normalize_id(vid))

    while rel_queue:
        rel = rel_queue.pop(0)
        rel_id = normalize_id(rel.get("id"))
        f1 = rel.get("figure1_name")
        f2 = rel.get("figure2_name")
        rel_ctx = {
            "chapter": rel.get("chapter"),
            "textbook": rel.get("textbook"),
        }

        first_kq1 = get_first_knowledge_question(know_by_fig.get(f1))
        if first_kq1 and f1 not in used_knowledge_figure_ids:
            record_request(
                qtype="knowledge",
                figure=f1,
                chapter=rel_ctx.get("chapter"),
                textbook=rel_ctx.get("textbook"),
                relation_id=rel_id,
                question_id=first_kq1.get("id"),
            )
            used_knowledge_figure_ids.append(f1)

        first_kq2 = get_first_knowledge_question(know_by_fig.get(f2))
        if first_kq2 and f2 not in used_knowledge_figure_ids:
            record_request(
                qtype="knowledge",
                figure=f2,
                chapter=rel_ctx.get("chapter"),
                textbook=rel_ctx.get("textbook"),
                relation_id=rel_id,
                question_id=first_kq2.get("id"),
            )
            used_knowledge_figure_ids.append(f2)

        record_request(
            qtype="relation",
            figure=None,
            chapter=rel_ctx.get("chapter"),
            textbook=rel_ctx.get("textbook"),
            relation_id=rel_id,
            question_id=rel_id,
        )

        if not assume_all_relations_fail:
            idx = find_connected_relation(rel_queue, {f1, f2})
            if idx is not None:
                rel_queue.insert(0, rel_queue.pop(idx))
            continue

        ordered_memory_questions = []
        for idx, mq in enumerate(rel.get("memory_questions", []) or []):
            mqid = normalize_id(mq.get("memory_id") or mq.get("id") or f"{rel_id}_MEM_{idx}")
            if mqid in used_memory_ids:
                ordered_memory_questions.append((mqid, mq))
                continue

            record_request(
                qtype="memory",
                figure=None,
                chapter=rel_ctx.get("chapter"),
                textbook=rel_ctx.get("textbook"),
                relation_id=rel_id,
                question_id=mqid,
            )
            used_memory_ids.add(mqid)
            memory_results[mqid] = {
                "question_text": mq.get("question", ""),
                "figure": mq.get("figure_id"),
            }
            ordered_memory_questions.append((mqid, mq))

        # Worst case: assume every memory answer fails, so every validation is asked.
        for mqid, mq in ordered_memory_questions:
            validation = mq.get("validation", {}) or {}
            vq_text = validation.get("validation_question") or mq.get("validation_question")
            v_id = normalize_id(validation.get("validation_id") or f"{mqid}_VALIDATION")
            if vq_text and v_id not in used_memory_ids:
                record_request(
                    qtype="memory_validation",
                    figure=mq.get("figure_id"),
                    chapter=rel_ctx.get("chapter"),
                    textbook=rel_ctx.get("textbook"),
                    relation_id=rel_id,
                    question_id=v_id,
                )
                used_memory_ids.add(v_id)

        skip_ids = set(normalize_id(x) for x in used_memory_ids)
        skip_texts = set()
        for mres in memory_results.values():
            if mres.get("question_text"):
                skip_texts.add(normalize_text(mres["question_text"]))

        ask_grounding_for_figure(f1, skip_ids, skip_texts, rel_ctx, rel_id)
        ask_grounding_for_figure(f2, skip_ids, skip_texts, rel_ctx, rel_id)

        idx = find_connected_relation(rel_queue, {f1, f2})
        if idx is not None:
            rel_queue.insert(0, rel_queue.pop(idx))

    return max_images, records


def build_trios(k_path: str, v_path: str, r_path: str) -> List[Tuple[str, str, str, str]]:
    k_is_dir = os.path.isdir(k_path)
    v_is_dir = os.path.isdir(v_path)
    r_is_dir = os.path.isdir(r_path)

    if not k_is_dir and not v_is_dir and not r_is_dir:
        return [(Path(r_path).stem, k_path, v_path, r_path)]

    if not (k_is_dir and v_is_dir and r_is_dir):
        raise ValueError("Use either three files or three directories for --k, --v, and --r")

    k_map = {Path(path).stem: path for path in find_json_files(k_path)}
    v_map = {Path(path).stem: path for path in find_json_files(v_path)}
    trios = []

    for r_file in find_json_files(r_path):
        stem = Path(r_file).stem
        if stem not in k_map or stem not in v_map:
            print(f"[skip] missing matched knowledge/visual JSON for relation file stem={stem}")
            continue
        trios.append((stem, k_map[stem], v_map[stem], r_file))

    return trios


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", required=True, help="Knowledge JSON file or directory")
    parser.add_argument("--v", required=True, help="Visual JSON file or directory")
    parser.add_argument("--r", required=True, help="Relation JSON file or directory")
    parser.add_argument(
        "--optimistic",
        action="store_true",
        help="Assume relation questions pass, so fallback memory/validation/grounding questions are not asked",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Print top N requests with the highest image counts",
    )
    args = parser.parse_args()

    trios = build_trios(args.k, args.v, args.r)
    if not trios:
        raise RuntimeError("No matched JSON trios found")

    global_max = 0
    all_records = []

    for stem, k_file, v_file, r_file in trios:
        max_images, records = simulate_trio(
            knowledge=as_list(load_json(k_file)),
            visual=as_list(load_json(v_file)),
            relations=as_list(load_json(r_file)),
            assume_all_relations_fail=not args.optimistic,
        )
        global_max = max(global_max, max_images)
        for record in records:
            record["stem"] = stem
        all_records.extend(records)
        print(f"{stem}: max_images_per_prompt={max_images}")

    print()
    mode = "optimistic relation-pass path" if args.optimistic else "worst-case fallback path"
    print(f"Overall max images per prompt: {global_max}")
    print(f"Simulation mode: {mode}")
    print(f"Suggested --limit-mm-per-prompt image value: {global_max}")

    if args.top > 0:
        print()
        print(f"Top {args.top} requests by prompt image count:")
        for record in sorted(all_records, key=lambda x: x["prompt_image_count"], reverse=True)[: args.top]:
            print(
                f"- count={record['prompt_image_count']} "
                f"stem={record['stem']} "
                f"type={record['qtype']} "
                f"relation={record['relation_id']} "
                f"question={record['question_id']} "
                f"figure={record['figure']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
