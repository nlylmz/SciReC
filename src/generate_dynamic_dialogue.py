#!/usr/bin/env python3
"""
generate_dynamic_dialogue.py

Restored your PROMPT templates and ask_question(), integrated with the fixed
dialogue/grounding/memory/validation flow (relation-level context propagation).
"""

#!/usr/bin/env python3
import json
import os
import random
import argparse
import logging
import sys
import tempfile
from typing import List, Dict, Any, Optional, Set
from pathlib import Path

try:
    from evaluate_model import evaluate_model
except ImportError:
    evaluate_model = None

from src.evaluate_local_vlm import evaluate_local_vlm, supported_model_names
from src.evaluate_deepseek_vl_legacy import evaluate_deepseek_vl_legacy
from src.evaluate_molmo_transformers import evaluate_molmo_transformers

try:
    from src.convert_fig_names import reverse_transform_figure_label
except ImportError:
    def reverse_transform_figure_label(label):
        return label

from src.scoring import compare_texts

THRESHOLD = 7
LOGFILE = "dialogue_debug.log"
SESSION_MANAGER = {}
LEGACY_DEEPSEEK_MODEL_NAMES = {"DeepSeek-VL", "DeepSeek-VL-7B", "DeepSeek-VL-7B-Legacy"}
MOLMO_TRANSFORMERS_MODEL_NAMES = {"Molmo2-8B", "allenai/Molmo2-8B"}
INSTRUCTION = """
You are an expert academic tutor designed to answer college-level textbook questions clearly, accurately, and rigorously.
Provide your answer in a couple of concise sentences.
Return your answer in JSON format using the key 'answer'.
"""

class ChatSession:
    def __init__(self, chapter, textbook):
        self.chapter = chapter
        self.textbook = textbook
        self.messages = [
            {"role": "system", "content": INSTRUCTION}
        ]
        self.seen_images = set()

def get_session(chapter, textbook):
    key = f"{chapter}_{textbook}"
    if key not in SESSION_MANAGER:
        SESSION_MANAGER[key] = ChatSession(chapter, textbook)
    return SESSION_MANAGER[key]

def save_json_atomic(path: str, data: Any):
    """Write JSON safely so the file is always valid on disk."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

def ask_question(model_name: str, question_text: str, qtype: str, figure_file: str, figure_dir:str, ground_truth: str, chapter: str, textbook: str) -> Dict[str, Any]:
    session = get_session(chapter, textbook)

    try:
        if model_name == "GPT-5.4":
            if evaluate_model is None:
                raise ImportError("GPT-5.4 was requested, but evaluate_model.py is not available.")
            model_answer = evaluate_model(question_text, figure_file, figure_dir, session)
        elif model_name in LEGACY_DEEPSEEK_MODEL_NAMES:
            model_answer = evaluate_deepseek_vl_legacy(question_text, figure_file, figure_dir, session)
        elif model_name in MOLMO_TRANSFORMERS_MODEL_NAMES:
            model_answer = evaluate_molmo_transformers(question_text, figure_file, figure_dir, session)
        else:
            model_answer = evaluate_local_vlm(model_name, question_text, figure_file, figure_dir, session)
    except Exception as exc:
        if is_context_length_error(exc):
            raise
        return {
            "answer": "",
            "ground_truth": ground_truth,
            "score": 0.0,
            "chapter": chapter,
            "textbook": textbook,
            "skipped": True,
            "skip_reason": classify_model_error(exc),
            "error": str(exc),
        }

    out = compare_texts(ground_truth, model_answer, qtype)
    return {
        "answer": model_answer,
        "ground_truth": ground_truth,
        "score": float(out.get("score", 0.0)),
        "chapter": chapter,
        "textbook": textbook,
    }

def normalize_id(i: Any) -> str:
    return str(i).strip()

def normalize_text(t: Any) -> str:
    return str(t or "").strip().lower()

def build_index(knowledge: List[Dict], visual: List[Dict], relation: List[Dict]):
    know_by_fig = {rec.get("figure_id"): rec for rec in (knowledge or [])}
    vis_by_fig = {rec.get("figure_id"): rec for rec in (visual or [])}
    return know_by_fig, vis_by_fig, list(relation or [])

def get_first_knowledge_question(know_record: Dict) -> Optional[Dict]:
    if not know_record:
        return None
    kq = know_record.get("knowledge_questions", []) or []
    return kq[0] if kq else None

def get_remaining_knowledge_questions_except_first(know_record: Dict) -> List[Dict]:
    if not know_record:
        return []
    kq = know_record.get("knowledge_questions", []) or []
    return kq[1:] if len(kq) > 1 else []

def get_all_visual_questions_for_figure(vis_record: Dict) -> List[Dict]:
    if not vis_record:
        return []
    return vis_record.get("visual_questions", []) or []

def _question_id_or_fallback(q: Dict[str, Any], fallback_prefix: str, idx: int) -> str:
    return normalize_id(q.get("id", f"{fallback_prefix}_{idx}"))

def find_connected_relation(relations: List[Dict], figures: set) -> Optional[int]:
    for i, r in enumerate(relations):
        f1 = r.get("figure1_name")
        f2 = r.get("figure2_name")
        if f1 in figures or f2 in figures:
            return i
    return None

def is_context_length_error(exc: Exception) -> bool:
    text = str(exc).lower()
    patterns = [
        "context length",
        "context_length",
        "maximum context",
        "max context",
        "context window",
        "context size",
        "token limit",
        "too many tokens",
        "maximum number of tokens",
        "input is too long",
        "prompt is too long",
        "sequence length",
        "max_model_len",
        "max model len",
        "exceeds the model",
        "exceeded model",
    ]
    return any(pattern in text for pattern in patterns)

def classify_model_error(exc: Exception) -> str:
    text = str(exc).lower()
    image_patterns = [
        "image",
        "png",
        "jpeg",
        "jpg",
        "pil",
        "cannot identify image file",
        "truncated file",
        "corrupt",
        "base64",
        "pixel",
        "vision",
    ]
    if any(pattern in text for pattern in image_patterns):
        return "image_error"
    return "model_error"

def run_dynamic_dialogue_from_files(
    knowledge: List[Dict],
    visual: List[Dict],
    relations: List[Dict],
    figure_dir,
    model_name,
    ask_fn,
    threshold: float = THRESHOLD,
    debug: bool = False,
    transcript_path: Optional[str] = None,
    relation_scores_path: Optional[str] = None,
):
    logger = logging.getLogger("dialogue")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    fh = logging.FileHandler(LOGFILE, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.handlers = [fh]

    def log_debug(msg: str):
        logger.debug(msg)
        if debug:
            print(msg)

    def save_progress():
        if transcript_path:
            save_json_atomic(transcript_path, transcript)
        if relation_scores_path:
            save_json_atomic(relation_scores_path, relation_scores)

    know_by_fig, vis_by_fig, rel_queue = build_index(knowledge, visual, relations)

    used_knowledge_figure_ids: List[str] = []
    used_relation_ids: List[str] = []
    used_grounding_questions: Dict[str, Set[str]] = {}
    used_memory_ids: Set[str] = set()
    memory_results: Dict[str, Dict[str, Any]] = {}
    transcript: List[Dict[str, Any]] = []

    per_fig_know_confs: Dict[str, List[float]] = {}
    per_fig_vis_confs: Dict[str, List[float]] = {}

    per_relation_mem_confs: Dict[str, Dict[str, List[float]]] = {}
    per_relation_val_confs: Dict[str, Dict[str, List[float]]] = {}

    relation_scores: List[Dict[str, Any]] = []

    def _append_fig_conf(cache: Dict[str, List[float]], fig: Optional[str], conf: float):
        if not fig:
            return
        cache.setdefault(fig, []).append(float(conf or 0.0))

    def ask_and_record(qtext: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        log_debug(f"ASK -> {meta} | {qtext}")

        qtype = str(meta.get("type", "")).lower()
        if qtype in ["memory", "relation"]:
            figure = None
        else:
            figure = meta.get("figure")

        rel_ctx = meta.get("relation_context", {}) or {}
        label = None
        if figure:
            try:
                label = reverse_transform_figure_label(figure)
            except Exception as e:
                print(f"Error transforming figure label '{figure}': {e}")
                label = figure

        chapter = rel_ctx.get("chapter") or meta.get("chapter")
        textbook = rel_ctx.get("textbook") or meta.get("textbook")
        ground_truth = meta.get("ground_truth") or ""

        file_name = ""
        if label:
            filename = f"{label}.png"
            if chapter and textbook:
                file_name = os.path.join(f"{chapter}-{textbook}", filename)
            else:
                file_name = filename

        question_id = (
            meta.get("qid")
            or meta.get("mqid")
            or meta.get("vid")
            or meta.get("rid")
            or meta.get("relation")
            or meta.get("memory_id")
            or meta.get("validation_id")
            or f"{qtype}_{len(transcript) + 1}"
        )

        res = ask_fn(model_name, qtext, qtype, file_name, figure_dir, ground_truth, chapter, textbook)
        log_debug(f"RESP <- {res}")
        if res.get("skipped"):
            print(f"[skip-turn] {normalize_id(question_id)} ({res.get('skip_reason')}): {res.get('error')}")

        record = {
            "id": normalize_id(question_id),
            "type": qtype,
            "question": qtext,
            "answer": res.get("answer"),
            "ground_truth": res.get("ground_truth", ground_truth),
            "score": float(res.get("score", 0.0) or 0.0),
            "textbook": res.get("textbook", textbook),
            "chapter": res.get("chapter", chapter),
        }
        if res.get("skipped"):
            record["skipped"] = True
            record["skip_reason"] = res.get("skip_reason")
            record["error"] = res.get("error")

        transcript.append(record)
        save_progress()   # save immediately after each record

        sc = float(res.get("score", 0.0) or 0.0)
        if qtype == "knowledge" and figure:
            _append_fig_conf(per_fig_know_confs, figure, sc)
        elif qtype == "visual" and figure:
            _append_fig_conf(per_fig_vis_confs, figure, sc)

        return res

    def ask_grounding_for_figure(fig: str, skip_ids: Set[str], skip_texts: Set[str], rel_ctx: Dict[str, Any]):
        if fig not in used_grounding_questions:
            used_grounding_questions[fig] = set()

        krec = know_by_fig.get(fig)
        rem_kqs = get_remaining_knowledge_questions_except_first(krec)
        for idx, kq in enumerate(rem_kqs):
            qid = _question_id_or_fallback(kq, "KNOW", idx)
            qtext_norm = normalize_text(kq.get("question", ""))
            if normalize_id(qid) in used_grounding_questions[fig] or normalize_id(qid) in set(map(normalize_id, skip_ids)) or qtext_norm in set(map(normalize_text, skip_texts)):
                continue
            ask_and_record(
                kq.get("question"),
                {"type": "knowledge", "figure": fig, "qid": qid, "ground_truth": kq.get("ground_truth"), "relation_context": rel_ctx}
            )
            used_grounding_questions[fig].add(normalize_id(qid))

        vrec = vis_by_fig.get(fig)
        vqs = get_all_visual_questions_for_figure(vrec)
        for idx, vq in enumerate(vqs):
            vid = _question_id_or_fallback(vq, "VIS", idx)
            qtext_norm = normalize_text(vq.get("question", ""))
            if normalize_id(vid) in used_grounding_questions[fig] or normalize_id(vid) in set(map(normalize_id, skip_ids)) or qtext_norm in set(map(normalize_text, skip_texts)):
                continue
            ask_and_record(
                vq.get("question"),
                {"type": "visual", "figure": fig, "vid": vid, "ground_truth": vq.get("ground_truth"), "relation_context": rel_ctx}
            )
            used_grounding_questions[fig].add(normalize_id(vid))

    def ask_all_memory_questions_for_relation(rel_record: Dict[str, Any], rel_ctx: Dict[str, Any]):
        rel_id = rel_record.get("id")
        per_relation_mem_confs.setdefault(rel_id, {})
        per_relation_val_confs.setdefault(rel_id, {})

        ordered_mq_pairs: List[tuple] = []
        mem_qs = rel_record.get("memory_questions", []) or []
        for idx, mq in enumerate(mem_qs):
            mqid = normalize_id(mq.get("memory_id") or mq.get("id") or f"{rel_id}_MEM_{idx}")
            if mqid in used_memory_ids:
                ordered_mq_pairs.append((mqid, mq))
                continue

            qtext = mq.get("question", "")
            res = ask_and_record(
                qtext,
                {
                    "type": "memory",
                    "relation": rel_id,
                    "figure": mq.get("figure_id"),
                    "mqid": mqid,
                    "ground_truth": mq.get("ground_truth"),
                    "relation_context": rel_ctx,
                }
            )
            used_memory_ids.add(mqid)
            mrec = {
                "answer": res.get("answer"),
                "score": res.get("score"),
                "figure": mq.get("figure_id"),
                "question_text": qtext,
                "validation_question": (mq.get("validation", {}) or {}).get("validation_question") or mq.get("validation_question"),
                "validation_id": normalize_id((mq.get("validation", {}) or {}).get("validation_id")) if mq.get("validation") else None,
                "memory_id": mqid,
                "relation_id": rel_id
            }
            memory_results[mqid] = mrec
            fig = mrec["figure"]
            per_relation_mem_confs[rel_id].setdefault(fig, []).append(float(res.get("score", 0.0) or 0.0))
            ordered_mq_pairs.append((mqid, mq))
        return ordered_mq_pairs

    def ask_validations_for_failed_memory(rel_id: str, ordered_mq_pairs: List[tuple], rel_ctx: Dict[str, Any]):
        failed_and_validations = []
        per_relation_val_confs.setdefault(rel_id, {})

        for mqid, mq in ordered_mq_pairs:
            mres = memory_results.get(mqid)
            if not mres:
                continue
            if mres.get("score", 0.0) < threshold:
                vq_text = (mq.get("validation", {}) or {}).get("validation_question") or mq.get("validation_question")
                v_id = normalize_id((mq.get("validation", {}) or {}).get("validation_id")) if mq.get("validation") else normalize_id(f"{mqid}_VALIDATION")
                if vq_text:
                    if v_id in used_memory_ids:
                        pass
                    else:
                        rval = ask_and_record(
                            vq_text,
                            {
                                "type": "memory_validation",
                                "mqid": v_id,
                                "relation": rel_id,
                                "figure": mq.get("figure_id"),
                                "orig_mqid": mqid,
                                "ground_truth": mq.get("ground_truth"),
                                "relation_context": rel_ctx
                            }
                        )
                        used_memory_ids.add(v_id)
                        memory_results[v_id] = {
                            "answer": rval.get("answer"),
                            "score": rval.get("score"),
                            "figure": mq.get("figure_id"),
                            "question_text": vq_text,
                            "validation_of": mqid,
                            "memory_id": mqid,
                            "validation_id": v_id,
                            "relation_id": rel_id
                        }
                        fig = mq.get("figure_id")
                        per_relation_val_confs[rel_id].setdefault(fig, []).append(float(rval.get("score", 0.0) or 0.0))
                        failed_and_validations.append((mqid, v_id))
        return failed_and_validations

    def avg(lst: List[float]) -> Optional[float]:
        return (sum(lst) / len(lst)) if lst else None

    while rel_queue:
        rel = rel_queue.pop(0)
        rel_id = rel.get("id")
        relation_type = rel.get("relation_type")
        f1 = rel.get("figure1_name")
        f2 = rel.get("figure2_name")
        rel_textbook = rel.get("textbook")
        rel_chapter = rel.get("chapter")
        rel_ground_truth = rel.get("ground_truth") or ""
        rel_ctx = {"textbook": rel_textbook, "chapter": rel_chapter, "ground_truth": rel_ground_truth}

        if rel_id not in used_relation_ids:
            used_relation_ids.append(rel_id)

        krec1 = know_by_fig.get(f1)
        first_kq1 = get_first_knowledge_question(krec1)
        if first_kq1 and (f1 not in used_knowledge_figure_ids):
            ask_and_record(
                first_kq1.get("question", ""),
                {"type": "knowledge", "figure": f1, "qid": first_kq1.get("id"), "ground_truth": first_kq1.get("ground_truth"), "relation_context": rel_ctx}
            )
            used_knowledge_figure_ids.append(f1)

        krec2 = know_by_fig.get(f2)
        first_kq2 = get_first_knowledge_question(krec2)
        if first_kq2 and (f2 not in used_knowledge_figure_ids):
            ask_and_record(
                first_kq2.get("question", ""),
                {"type": "knowledge", "figure": f2, "qid": first_kq2.get("id"), "ground_truth": first_kq2.get("ground_truth"), "relation_context": rel_ctx}
            )
            used_knowledge_figure_ids.append(f2)

        qtext_rel = rel.get("question", "")
        resp_rel = ask_and_record(
            qtext_rel,
            {"type": "relation", "rid": rel_id, "figures": (f1, f2), "ground_truth": rel.get("ground_truth"), "relation_context": rel_ctx}
        )

        rel_entry: Dict[str, Any] = {
            "relation_id": rel_id,
            "relation": relation_type,
            "figures": [f1, f2],
            "relation_score": float(resp_rel.get("score", 0.0) or 0.0),
        }

        if resp_rel.get("score", 0.0) >= threshold:
            rel_entry["kept"] = ["relation"]
            relation_scores.append(rel_entry)
            save_progress()   # save relation_scores immediately too
            idx = find_connected_relation(rel_queue, {f1, f2})
            if idx is not None:
                rel_queue.insert(0, rel_queue.pop(idx))
            continue

        ordered_mq_pairs = ask_all_memory_questions_for_relation(rel, rel_ctx)
        failed_validations = ask_validations_for_failed_memory(rel_id, ordered_mq_pairs, rel_ctx)

        skip_ids: Set[str] = set(normalize_id(x) for x in used_memory_ids)
        skip_texts: Set[str] = set()
        for mid, mres in memory_results.items():
            txt = mres.get("question_text")
            if txt:
                skip_texts.add(normalize_text(txt))

        ask_grounding_for_figure(f1, skip_ids, skip_texts, rel_ctx)
        ask_grounding_for_figure(f2, skip_ids, skip_texts, rel_ctx)

        memory_scores_by_figure = {}
        validation_scores_by_figure = {}

        for fig in (f1, f2):
            mem_confs = per_relation_mem_confs.get(rel_id, {}).get(fig, [])
            val_confs = per_relation_val_confs.get(rel_id, {}).get(fig, [])
            memory_scores_by_figure[fig] = (avg(mem_confs) if mem_confs else None)
            validation_scores_by_figure[fig] = (avg(val_confs) if val_confs else None)

        knowledge_scores_by_figure = {
            f1: (avg(per_fig_know_confs.get(f1, [])) if per_fig_know_confs.get(f1) else None),
            f2: (avg(per_fig_know_confs.get(f2, [])) if per_fig_know_confs.get(f2) else None)
        }
        visual_scores_by_figure = {
            f1: (avg(per_fig_vis_confs.get(f1, [])) if per_fig_vis_confs.get(f1) else None),
            f2: (avg(per_fig_vis_confs.get(f2, [])) if per_fig_vis_confs.get(f2) else None)
        }

        rel_entry.update({
            "memory_scores_by_figure": memory_scores_by_figure,
            "validation_scores_by_figure": validation_scores_by_figure,
            "knowledge_scores_by_figure": knowledge_scores_by_figure,
            "visual_scores_by_figure": visual_scores_by_figure
        })

        relation_scores.append(rel_entry)
        save_progress()   # save relation_scores immediately after each relation

        idx = find_connected_relation(rel_queue, {f1, f2})
        if idx is not None:
            rel_queue.insert(0, rel_queue.pop(idx))
        continue

    return {
        "transcript": transcript,
        "relation_scores": relation_scores,
    }

def find_json_files_in_dir(d: str) -> List[str]:
    p = Path(d)
    if not p.exists() or not p.is_dir():
        return []
    return sorted([str(f) for f in p.glob("*.json")])

def load_json_or_raise(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)

def safe_filename_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_")

def all_supported_model_names() -> List[str]:
    return sorted(set(supported_model_names()) | LEGACY_DEEPSEEK_MODEL_NAMES)

def relation_scores_complete(relations: List[Dict[str, Any]], relation_scores_path: str) -> bool:
    if not relation_scores_path or not os.path.exists(relation_scores_path):
        return False

    expected_ids = {
        normalize_id(relation.get("id"))
        for relation in relations or []
        if relation.get("id") is not None
    }
    if not expected_ids:
        return False

    try:
        existing_scores = load_json_or_raise(relation_scores_path)
    except Exception:
        return False

    if not isinstance(existing_scores, list):
        return False

    completed_ids = {
        normalize_id(score.get("relation_id"))
        for score in existing_scores
        if isinstance(score, dict) and score.get("relation_id") is not None
    }
    return expected_ids.issubset(completed_ids)

"""
def run_one_trio_and_save(knowledge_path: str, visual_path: str, relation_path: str,
                          ask_fn, threshold: float, debug: bool, out_dir: str = "model_results"):
    os.makedirs(out_dir, exist_ok=True)

    knowledge = load_json_or_raise(knowledge_path)
    visual = load_json_or_raise(visual_path)
    relations = load_json_or_raise(relation_path)

    stem = Path(relation_path).stem
    transcript_path = os.path.join(out_dir, f"{stem}_transcript.json")
    relation_scores_path = os.path.join(out_dir, f"{stem}_relation_scores.json")

    result = run_dynamic_dialogue_from_files(
        knowledge,
        visual,
        relations,
        ask_fn,
        threshold,
        debug=debug,
        transcript_path=transcript_path,
        relation_scores_path=relation_scores_path,
    )

    print(f"Saved transcript to {transcript_path}")
    print(f"Saved relation scores to {relation_scores_path}")
    return
"""

def main():
    parser = argparse.ArgumentParser()
    input_args_required = "--list-models" not in sys.argv
    parser.add_argument("--k", required=input_args_required,
                        help="Path to knowledge json file OR directory containing knowledge json files")
    parser.add_argument("--v", required=input_args_required,
                        help="Path to visual json file OR directory containing visual json files")
    parser.add_argument("--r", required=input_args_required,
                        help="Path to relation json file OR directory containing relation json files (driver)")
    parser.add_argument("--f", default="figures",
                    help="Directory containing figure images")
    parser.add_argument("--model", default="Qwen3.5-9B",
                        help="Model name or served model id to use")
    parser.add_argument("--list-models", action="store_true",
                        help="print supported local VLM aliases and exit")
    parser.add_argument("--debug", action="store_true", help="print debug to console and dialogue_debug.log")
    parser.add_argument("--outdir", default="model_answers", help="Directory to save per-file model_answers")
    parser.add_argument("--resume", action="store_true",
                        help="skip JSON trios whose relation score file already contains all expected relations")
    args = parser.parse_args()

    if args.list_models:
        print("Supported model aliases:")
        for name in all_supported_model_names():
            print(f"  {name}")
        print("You can also pass a raw OpenAI-compatible served model id via --model.")
        return

    ask_fn = ask_question

    knowledge_is_dir = os.path.isdir(args.k)
    visual_is_dir = os.path.isdir(args.v)
    relation_is_dir = os.path.isdir(args.r)
    figure_dir = args.f
    model_name = args.model
    model_label = safe_filename_part(model_name)
    model_outdir = os.path.join(args.outdir, model_label)

    os.makedirs(model_outdir, exist_ok=True)

    # Single-run mode: all inputs are files
    if (not knowledge_is_dir) and (not visual_is_dir) and (not relation_is_dir):
        with open(args.k, "r", encoding="utf-8") as f:
            knowledge = json.load(f)
        with open(args.v, "r", encoding="utf-8") as f:
            visual = json.load(f)
        with open(args.r, "r", encoding="utf-8") as f:
            relations = json.load(f)

        stem = Path(args.r).stem
        transcript_path = os.path.join(model_outdir, f"{stem}_transcript_{model_label}.json")
        relation_scores_path = os.path.join(model_outdir, f"{stem}_scores_{model_label}.json")

        if args.resume and relation_scores_complete(relations, relation_scores_path):
            print(f"Resume: skipping complete trio {stem}. Existing scores: {relation_scores_path}")
            return

        result = run_dynamic_dialogue_from_files(
            knowledge,
            visual,
            relations,
            figure_dir,
            model_name,
            ask_fn,
            THRESHOLD,
            debug=args.debug,
            transcript_path=transcript_path,
            relation_scores_path=relation_scores_path,
        )

        print(f"Done. Saved transcript to {transcript_path}")
        print(f"Done. Saved relation scores to {relation_scores_path}")
        return

    # Multi-run mode: all three should be directories
    if not relation_is_dir:
        raise ValueError("When running multiple files, --relation must be a directory containing relation json files.")

    if not knowledge_is_dir or not visual_is_dir:
        raise ValueError("When running multiple files, --knowledge and --visual must be directories as well.")

    rel_files = find_json_files_in_dir(args.r)
    if not rel_files:
        raise ValueError(f"No json files found in relation dir: {args.r}")

    know_map = {Path(p).stem: p for p in find_json_files_in_dir(args.k)}
    vis_map = {Path(p).stem: p for p in find_json_files_in_dir(args.v)}

    processed = []
    skipped = []

    for rpath in rel_files:
        stem = Path(rpath).stem
        kpath = know_map.get(stem)
        vpath = vis_map.get(stem)

        if not kpath or not vpath:
            print(f"Skipping {rpath}: matching knowledge or visual JSON not found (stem={stem})")
            skipped.append(rpath)
            continue

        print(f"Processing trio: relation={rpath}, knowledge={kpath}, visual={vpath}")

        try:
            knowledge = load_json_or_raise(kpath)
            visual = load_json_or_raise(vpath)
            relations = load_json_or_raise(rpath)

            transcript_path = os.path.join(model_outdir, f"{stem}_transcript_{model_label}.json")
            relation_scores_path = os.path.join(model_outdir, f"{stem}_relation_scores_{model_label}.json")

            if args.resume and relation_scores_complete(relations, relation_scores_path):
                print(f"Resume: skipping complete trio {stem}. Existing scores: {relation_scores_path}")
                skipped.append(rpath)
                continue

            result = run_dynamic_dialogue_from_files(
                knowledge,
                visual,
                relations,
                figure_dir,
                model_name,
                ask_fn,
                THRESHOLD,
                debug=args.debug,
                transcript_path=transcript_path,
                relation_scores_path=relation_scores_path,
            )

            print(f"Saved transcript to {transcript_path}")
            print(f"Saved relation scores to {relation_scores_path}")

            processed.append(stem)

        except Exception as e:
            print(f"Error processing {rpath}: {e}")
            skipped.append(rpath)

    print("Processing complete. Processed:", len(processed), "Skipped:", len(skipped))
    if processed:
        print("Outputs saved to:", os.path.abspath(model_outdir))

if __name__ == "__main__":
    main()
