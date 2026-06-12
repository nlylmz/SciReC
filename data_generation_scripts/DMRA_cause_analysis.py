import json
import math
from pathlib import Path
from typing import Dict, Optional, Any, List, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass


# -------------------------------------------------
# Config
# -------------------------------------------------
FOLDER_PATH = Path("model_answers-GPT5.4")
THRESHOLD = 7.0
TOTAL_QUESTIONS = 656

TEXTBOOK_MAP = {
    "ASTR": "Astronomy",
    "BEHA": "Behavioral Neuroscience",
    "UNIV": "Physics",
    "BIOL": "Biology",
    "CALC": "Mathematics",
    "ECON": "Economics",
    "ORGA": "Chemistry",
    "PSYC": "Psychology",
    "CHEM": "Chemistry",
}

RELATION_TOTALS = {
    "Hierarchical": 40,
    "Spatial-contextual": 12,
    "Comparative": 301,
    "Structural-functional": 128,
    "Other": 49,
    "Analogical": 26,
    "Cause-effect": 69,
    "Sequential": 31,
}

TEXTBOOK_TOTALS = {
    "Astronomy": 77,
    "Behavioral Neuroscience": 116,
    "Mathematics": 80,
    "Chemistry": 92,
    "Physics": 114,
    "Biology": 127,
    "Economics": 29,
    "Psychology": 21,
}


# -------------------------------------------------
# Data structures
# -------------------------------------------------
@dataclass
class FigureScores:
    memory: float
    validation: Optional[float]
    knowledge: float
    visual: float


@dataclass
class AnalysisParams:
    threshold: float = 7.0
    base_weights: Dict[str, float] = None
    validation_lambda: float = 0.2
    tie_bias: float = 0.0
    lambda_fig: float = 0.5

    def __post_init__(self):
        if self.base_weights is None:
            self.base_weights = {
                "memory": 0.33,
                "knowledge": 0.33,
                "visual": 0.33,
            }


# -------------------------------------------------
# Math helpers
# -------------------------------------------------
def softmax(values: List[float]) -> List[float]:
    if not values:
        return []
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        if isinstance(x, str) and x.strip().lower() == "null":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def get_file_key(file_path: Path) -> str:
    """
    Returns the part of the filename that identifies the textbook/chapter file.
    Example:
        c1-University_Physics_Vol1_relation_scores_Gemma3-27B.json
    ->  c1-University_Physics_Vol1
    """
    stem = file_path.stem
    if "_relation_scores_" in stem:
        return stem.split("_relation_scores_")[0]
    return stem


def make_composite_id(file_path: Path, base_id: Any) -> str:
    """
    Composite unique key:
        <file_key>::<relation_id>
    """
    return f"{get_file_key(file_path)}::{str(base_id).strip()}"


# -------------------------------------------------
# File loading
# -------------------------------------------------
def load_json_files(folder_path: str) -> List[Dict[str, Any]]:
    folder = Path(folder_path)
    records: List[Dict[str, Any]] = []

    for file_path in folder.rglob("*_relation_scores_*.json"):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                obj = json.load(f)

            if isinstance(obj, dict):
                records.append(obj)
            elif isinstance(obj, list):
                records.extend([x for x in obj if isinstance(x, dict)])
        except Exception as e:
            print(f"Skipping {file_path}: {e}")

    return records


def load_records(file_path: Path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


# -------------------------------------------------
# Optional legacy helper
# -------------------------------------------------
def get_textbook_from_id(relation_id: str) -> str:
    if not relation_id:
        print("UNKNOWN relational_id")
        return "UNKNOWN"
    prefix = relation_id[:4].upper()
    return TEXTBOOK_MAP.get(prefix, prefix)


# -------------------------------------------------
# Diagnostics
# -------------------------------------------------
def find_invalid_relation_scores(folder_path: Path):
    files = list(folder_path.glob("*_relation_scores_*.json"))
    bad = []

    for file in files:
        records = load_records(file)
        for r in records:
            base_id = r.get("question_id") or r.get("id") or r.get("relation_id")
            rel_id = make_composite_id(file, base_id) if base_id is not None else "UNKNOWN"
            raw = r.get("relation_score")
            score = safe_float(raw)
            if score is None:
                bad.append((rel_id, raw))

    #print(f"Invalid relation scores: {len(bad)}")
    for item in bad[:50]:
        print(item)

    return bad


def inspect_result_duplicates(folder_path: Path):
    files = list(folder_path.glob("*_relation_scores_*.json"))
    id_counts = Counter()

    for file in files:
        records = load_records(file)
        for r in records:
            base_id = r.get("question_id") or r.get("id") or r.get("relation_id")
            if base_id is None:
                continue
            qid = make_composite_id(file, base_id)
            id_counts[qid] += 1

    dupes = {k: v for k, v in id_counts.items() if v > 1}

    #print(f"Unique IDs: {len(id_counts)}")
    #print(f"Duplicate IDs: {len(dupes)}")
    #print(f"Total records: {sum(id_counts.values())}")

    #for k, v in list(sorted(dupes.items(), key=lambda x: -x[1]))[:30]:
        #print(k, v)

    return id_counts, dupes


# -------------------------------------------------
# Category analysis
# -------------------------------------------------
def task_deficits(fig: FigureScores, threshold: float) -> Dict[str, float]:
    return {
        "memory": max(0.0, threshold - fig.memory),
        "knowledge": max(0.0, threshold - fig.knowledge),
        "visual": max(0.0, threshold - fig.visual),
    }


def adjusted_weights(fig: FigureScores, params: AnalysisParams) -> Dict[str, float]:
    base_m = params.base_weights["memory"]
    base_k = params.base_weights["knowledge"]
    base_v = params.base_weights["visual"]

    vm_gap = 0.0
    if fig.validation is not None:
        vm_gap = fig.validation - fig.memory

    bias = 0.0
    if fig.validation is not None and abs(vm_gap) < 1e-12:
        bias = params.tie_bias

    z_m = base_m + params.validation_lambda * vm_gap - bias
    z_k = base_k
    z_v = base_v

    w_m, w_k, w_v = softmax([z_m, z_k, z_v])

    return {
        "memory": w_m,
        "knowledge": w_k,
        "visual": w_v,
        "logits": {
            "memory": z_m,
            "knowledge": z_k,
            "visual": z_v,
        },
    }

def figure_contribution(
    fig_name: str,
    fig: FigureScores,
    params: AnalysisParams,
    figure_share: float,
) -> Dict[str, Any]:
    weights = adjusted_weights(fig, params)
    deficits = task_deficits(fig, params.threshold)

    raw_memory = figure_share * weights["memory"] * deficits["memory"]
    raw_knowledge = figure_share * weights["knowledge"] * deficits["knowledge"]
    raw_visual = figure_share * weights["visual"] * deficits["visual"]

    return {
        "figure": fig_name,
        "weights": weights,
        "deficits": deficits,
        "raw_masses": {
            "memory": raw_memory,
            "knowledge": raw_knowledge,
            "visual": raw_visual,
        },
        "raw_total": raw_memory + raw_knowledge + raw_visual,
    }


def relational_residual(
    relation_score: float,
    threshold: float,
    upstream_total: float,
) -> Dict[str, float]:
    total_failure = max(0.0, threshold - relation_score)
    upstream_explained = min(total_failure, upstream_total)
    relational = total_failure - upstream_explained

    return {
        "total_failure": total_failure,
        "upstream_explained": upstream_explained,
        "relational": relational,
    }


def figure_total_deficit(fig: FigureScores, threshold: float) -> float:
    d = task_deficits(fig, threshold)
    return d["memory"] + d["knowledge"] + d["visual"]


def compute_lambda_weights(deficits: List[float], lam: float) -> List[float]:
    total = sum(d + lam for d in deficits)
    if total <= 0:
        return [0.0 for _ in deficits]
    return [(d + lam) / total for d in deficits]


def analyze_case(case: Dict[str, Any], params: AnalysisParams) -> Optional[Dict[str, Any]]:
    relation_score = safe_float(case.get("relation_score"))
    if relation_score is None:
        return None

    if relation_score >= params.threshold:
        return None

    memory_map = case.get("memory_scores_by_figure", {}) or {}
    validation_map = case.get("validation_scores_by_figure", {}) or {}
    knowledge_map = case.get("knowledge_scores_by_figure", {}) or {}
    visual_map = case.get("visual_scores_by_figure", {}) or {}

    figure_names = list(memory_map.keys())
    n_figures = len(figure_names)
    if n_figures == 0:
        return None

    fig_objects = {}
    for fig_name in figure_names:
        m = safe_float(memory_map.get(fig_name))
        v = safe_float(visual_map.get(fig_name))
        k = safe_float(knowledge_map.get(fig_name))
        vm = safe_float(validation_map.get(fig_name))

        if m is None or k is None or v is None:
            #print(f"Missing data for {fig_name}")
            continue

        fig_objects[fig_name] = FigureScores(
            memory=m,
            validation=vm,
            knowledge=k,
            visual=v,
        )

    if not fig_objects:
        #print("Skipped case due to missing figure data:", case.get("id"))
        return None

    figure_deficits = [
        figure_total_deficit(fig_objects[fn], params.threshold)
        for fn in fig_objects
    ]

    figure_weights_list = compute_lambda_weights(figure_deficits, params.lambda_fig)
    figure_weights = {fn: w for fn, w in zip(fig_objects.keys(), figure_weights_list)}

    figure_results: List[Dict[str, Any]] = []
    for fig_name, fig in fig_objects.items():
        fr = figure_contribution(fig_name, fig, params, figure_weights[fig_name])
        figure_results.append(fr)

    combined_upstream = {"memory": 0.0, "knowledge": 0.0, "visual": 0.0}
    for fr in figure_results:
        combined_upstream["memory"] += fr["raw_masses"]["memory"]
        combined_upstream["knowledge"] += fr["raw_masses"]["knowledge"]
        combined_upstream["visual"] += fr["raw_masses"]["visual"]

    upstream_total = sum(combined_upstream.values())
    rel = relational_residual(relation_score, params.threshold, upstream_total)

    if upstream_total > 0 and rel["upstream_explained"] > 0:
        upstream_scale = rel["upstream_explained"] / upstream_total
    else:
        upstream_scale = 0.0

    final_masses_by_category: Dict[str, float] = {
        "Memory": 0.0,
        "Knowledge": 0.0,
        "Visual": 0.0,
        "Relational": rel["relational"],
    }

    for fr in figure_results:
        final_masses_by_category["Memory"] += fr["raw_masses"]["memory"] * upstream_scale
        final_masses_by_category["Knowledge"] += fr["raw_masses"]["knowledge"] * upstream_scale
        final_masses_by_category["Visual"] += fr["raw_masses"]["visual"] * upstream_scale

    total_mass = sum(final_masses_by_category.values())
    if total_mass <= 0:
        return None

    percentages_by_category = {
        k: (v / total_mass) for k, v in final_masses_by_category.items()
    }

    ranked = sorted(percentages_by_category.items(), key=lambda x: x[1], reverse=True)
    top1_name, top1_pct = ranked[0]
    top2_name, top2_pct = ranked[1] if len(ranked) > 1 else ("", 0.0)

    return {
        "relation_score": relation_score,
        "n_figures": n_figures,
        "figure_weights": figure_weights,
        "total_mass": total_mass,
        "final_masses_by_category": final_masses_by_category,
        "percentages_by_category": percentages_by_category,
        "ranked_categories": ranked,
        "top1_bucket": top1_name,
        "top1_pct": top1_pct,
        "top2_bucket": top2_name,
        "top2_pct": top2_pct,
    }


def analyze_folder(folder_path: str, params: AnalysisParams) -> Dict[str, Any]:
    records = load_json_files(folder_path)
    analyses: List[Dict[str, Any]] = []

    for rec in records:
        result = analyze_case(rec, params)
        if result is not None:
            analyses.append(result)

    top1_counter = Counter()
    top2_counter = Counter()
    top1_pcts = []
    top2_pcts = []
    record_category_counts = Counter()

    for a in analyses:
        top1_counter[a["top1_bucket"]] += 1
        top2_counter[a["top2_bucket"]] += 1
        top1_pcts.append(a["top1_pct"])
        top2_pcts.append(a["top2_pct"])

        for category, value in a["final_masses_by_category"].items():
            if value > 0:
                record_category_counts[category] += 1

    summary = {
        "num_records_loaded": len(records),
        "num_records_analyzed": len(analyses),
        "top1_counts": top1_counter,
        "top2_counts": top2_counter,
        "avg_top1_pct": sum(top1_pcts) / len(top1_pcts) if top1_pcts else 0.0,
        "avg_top2_pct": sum(top2_pcts) / len(top2_pcts) if top2_pcts else 0.0,
        "category_presence_counts": record_category_counts,
    }

    return {
        "analyses": analyses,
        "summary": summary,
    }


# -------------------------------------------------
# Relation accuracy analysis
# -------------------------------------------------
def analyze_relation_accuracy(
    folder_path: Path,
    threshold: float = 7.0,
    total_questions: int = TOTAL_QUESTIONS,
) -> Dict[str, Any]:
    files = list(folder_path.glob("*_relation_scores_*.json"))

    overall = {
        "total": total_questions,
        "answered": 0,
        "correct": 0,
        "incorrect": 0,
        "missing": 0,
    }

    by_relation = defaultdict(lambda: {"total": 0, "answered": 0, "correct": 0, "incorrect": 0})
    by_textbook = defaultdict(lambda: {"total": 0, "answered": 0, "correct": 0, "incorrect": 0})

    seen_ids = set()

    for file in files:
        records = load_records(file)
        file_key = get_file_key(file)

        for r in records:
            base_id = r.get("question_id") or r.get("id") or r.get("relation_id")
            if base_id is None:
                continue

            # Unique key for deduplication across textbooks/volumes
            qid = f"{file_key}::{base_id}"
            if qid in seen_ids:
                continue
            seen_ids.add(qid)

            relation = r.get("relation", "UNKNOWN")
            relation_id = r.get("relation_id") or r.get("id", "")
            textbook = get_textbook_from_id(relation_id)

            score = safe_float(r.get("relation_score"))

            by_relation[relation]["total"] += 1
            by_textbook[textbook]["total"] += 1

            if score is None:
                overall["incorrect"] += 1
                by_relation[relation]["incorrect"] += 1
                by_textbook[textbook]["incorrect"] += 1
                continue

            overall["answered"] += 1
            by_relation[relation]["answered"] += 1
            by_textbook[textbook]["answered"] += 1

            if score >= threshold:
                overall["correct"] += 1
                by_relation[relation]["correct"] += 1
                by_textbook[textbook]["correct"] += 1
            else:
                overall["incorrect"] += 1
                by_relation[relation]["incorrect"] += 1
                by_textbook[textbook]["incorrect"] += 1

    missing = max(0, total_questions - overall["answered"])
    overall["missing"] = missing
    overall["incorrect"] += missing

    def pct(a, b):
        return (a / b * 100) if b else 0.0

    return {
        "overall": overall,
        "by_relation": by_relation,
        "by_textbook": by_textbook,
        "pct": pct,
        "coverage_pct": pct(overall["answered"], total_questions),
    }

# -------------------------------------------------
# Pretty printing
# -------------------------------------------------
def print_record_analysis(a: Dict[str, Any], index: int) -> None:
    print(f"\nRecord {index + 1}")
    print(f"Relation score: {a['relation_score']}")
    print("\n=== By Textbook ===")
    print("Top causes:")
    print(f"  1) {a['top1_bucket']} -> {a['top1_pct'] * 100:.1f}%")
    print(f"  2) {a['top2_bucket']} -> {a['top2_pct'] * 100:.1f}%")
    print("Category breakdown:")
    for category, pct in sorted(a["percentages_by_category"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {category}: {pct * 100:.1f}%")


def print_folder_summary(result: Dict[str, Any]) -> None:
    summary = result["summary"]

    print("\n=== Main Cause Summary ===")

    total_top1 = sum(summary["top1_counts"].values())
    total_top2 = sum(summary["top2_counts"].values())

    print("\nMost common first causes:")
    for bucket, count in summary["top1_counts"].most_common(10):
        pct = (count / total_top1 * 100) if total_top1 > 0 else 0.0
        print(f"  {bucket}: {count} ({pct:.1f}%)")

    print("\nMost common second causes:")
    for bucket, count in summary["top2_counts"].most_common(10):
        pct = (count / total_top2 * 100) if total_top2 > 0 else 0.0
        print(f"  {bucket}: {count} ({pct:.1f}%)")

'''
def print_relation_summary(rel_result: Dict[str, Any]) -> None:
    overall = rel_result["overall"]
    by_relation = rel_result["by_relation"]
    pct = rel_result["pct"]

    print("\n=== Relation Accuracy Summary ===")
    print(f"Total dataset size: {overall['total']}")
    print(f"Answered: {overall['answered']} ({rel_result['coverage_pct']:.2f}%)")
    print(f"Correct (>=7): {overall['correct']} ({pct(overall['correct'], overall['total']):.2f}%)")
    print(f"Incorrect (<7 or unanswered): {overall['incorrect']} ({pct(overall['incorrect'], overall['total']):.2f}%)")
    print(f"Missing/unanswered: {overall['missing']} ({pct(overall['missing'], overall['total']):.2f}%)")

    print("\n=== By Relation Type ===")
    for rel, s in by_relation.items():
        print(f"\n{rel}")
        print(f"  Total records: {s['total']}")
        print(f"  Answered: {s['answered']}")
        print(f"  Correct: {s['correct']} ({pct(s['correct'], s['total']):.2f}%)")
        print(f"  Incorrect: {s['incorrect']} ({pct(s['incorrect'], s['total']):.2f}%)")

    print("\n=== By Textbook ===")
    for tb, s in rel_result["by_textbook"].items():
        print(f"\n{tb}")
        print(f"  Total records: {s['total']}")
        print(f"  Answered: {s['answered']}")
        print(f"  Correct: {s['correct']} ({pct(s['correct'], s['total']):.2f}%)")
        print(f"  Incorrect: {s['incorrect']} ({pct(s['incorrect'], s['total']):.2f}%)")
'''

def print_relation_summary(rel_result: Dict[str, Any]) -> None:
    overall = rel_result["overall"]
    by_relation = rel_result["by_relation"]
    by_textbook = rel_result["by_textbook"]
    pct = rel_result["pct"]

    print("\n=== Relation Accuracy Summary ===")
    print(f"Total dataset size: {overall['total']}")
    print(f"Answered: {overall['answered']} ({rel_result['coverage_pct']:.2f}%)")
    print(f"Correct (>=7): {overall['correct']} ({pct(overall['correct'], overall['total']):.2f}%)")
    print(f"Incorrect (<7 or unanswered): {overall['incorrect']} ({pct(overall['incorrect'], overall['total']):.2f}%)")
    print(f"Missing/unanswered: {overall['missing']} ({pct(overall['missing'], overall['total']):.2f}%)")

    print("\n=== By Relation Type ===")
    for rel, s in by_relation.items():
        total = RELATION_TOTALS.get(rel, s["total"])
        print(f"\n{rel}")
        print(f"  Total records: {total}")
        print(f"  Answered: {s['answered']}")
        print(f"  Correct: {s['correct']} ({pct(s['correct'], total):.2f}%)")
        print(f"  Incorrect: {s['incorrect']} ({pct(s['incorrect'], total):.2f}%)")

    print("\n=== By Textbook ===")
    for tb, s in by_textbook.items():
        total = TEXTBOOK_TOTALS.get(tb, s["total"])
        print(f"\n{tb}")
        print(f"  Total records: {total}")
        print(f"  Answered: {s['answered']}")
        print(f"  Correct: {s['correct']} ({pct(s['correct'], total):.2f}%)")
        print(f"  Incorrect: {s['incorrect']} ({pct(s['incorrect'], total):.2f}%)")

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    params = AnalysisParams(
        threshold=THRESHOLD,
        base_weights={"memory": 0.333, "knowledge": 0.333, "visual": 0.333},
        validation_lambda=0.2,
        tie_bias=0.1,
        lambda_fig=0.5,
    )

    result = analyze_folder(str(FOLDER_PATH), params)

    find_invalid_relation_scores(FOLDER_PATH)
    inspect_result_duplicates(FOLDER_PATH)

    rel_result = analyze_relation_accuracy(FOLDER_PATH, THRESHOLD)
    print_relation_summary(rel_result)

    print_folder_summary(result)


if __name__ == "__main__":
    main()