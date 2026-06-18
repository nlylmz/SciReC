"""
Upload a file to OpenAI (purpose="assistants"), call gpt-5 via Responses API
with the uploaded file attached, instruct the model to return strict JSON of
questions+ground_truths, then validate & save the output.

Before running:
  export OPENAI_API_KEY="sk-..."
  pip install openai jsonschema
"""

import os
import json
from openai import OpenAI
from jsonschema import validate, ValidationError
import glob
import re

from convert_fig_names import transform_figure_label, replace_figures_in_text, reduce_book_title
from process_ground_truth_relations import source_text_to_gt
from generate_relation_QA_with_template import create_questions


INPUT_DIR = "Economics3e"
PDF_FILES = sorted(glob.glob(os.path.join(INPUT_DIR, "*.pdf")))
category = "Economics"


# --------- CONFIG ----------
PURPOSE = "assistants"
MODEL = "gpt-5.4-2026-03-05"

# ---------------------------

RELATIONS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["id","figure1_name", "figure2_name", "reason", "source_text"],
        "properties": {
            "id": {"type": "integer"},
            "figure1_name":  {"type": "string"},
            "figure2_name":  {"type": "string"},
            "reason": {"type": "string"},
            "source_text": {"type": "string"},
            },
        "additionalProperties": False
    }
}

PROMPT_RELATION = """
You are given a textbook containing various images numbered, each accompanied by descriptive text.

Your task is to:
    - Identify meaningful relations between pairs of distinct main images in the textbook.
    - Each pair MUST contain two distinct main image names (figure1_name ≠ figure2_name).
    - The relationship MUST be derived from Figure 1 and Figure 2 as a whole, rather than from sub-images within a single figure.
    - The relations MUST be determined based on the combined meaning of the evidence from both figures.
    - Provide textual evidence that supports the relationship. This may come from the same sentence, or nearby sentences/paragraphs that clearly establish the connection.
    - Provide the source text of the relation, extracted from the textbook. The source text MUST explicitly include BOTH figure identifiers and information.
    - For each extracted relation, provide a short justification must directly quote or closely paraphrase the exact part of the text that establishes the relationship.
    - If the connection is unclear, implicit, or requires interpretation, discard the pair.
    - Systematically evaluate all possible different figure pairs, but include ONLY those with explicit textual relationships. If no such relationship exists, do NOT include the pair.
    - Double-check all figure pairs and ensure no valid explicit relation is missed.

OUTPUT FORMAT:
- Use double quotes, no trailing commas, and produce parsable JSON.
- No extra keys. No extra text before or after the JSON array.
- Return **ONLY valid JSON** in the following schema (no commentary, no markdown):

[
  {
    "id": <integer, sequential starting at 1>,
    "figure1_name": <Figure X.X>,
    "figure2_name": <Figure X.X>,
    "reason": <string>,
    "source_text": <string>,
  },
  ...
]

"""

def find_json_array_substring(s: str):
    """Return first balanced JSON array substring (starting with '[') or None."""
    start = s.find('[')
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
            if depth == 0:
                return s[start:i+1]
    return None

def extract_text_from_response(response) -> str:
    """
    Extracts .text from ResponseOutputText items inside ResponseOutputMessage
    blocks within response.output. Ignores other block types like ResponseReasoningItem.
    """
    texts = []

    output = getattr(response, "output", None)
    if not output:
        return ""

    for item in output:
        # Only process ResponseOutputMessage instances
        if item.__class__.__name__ != "ResponseOutputMessage":
            continue

        content = getattr(item, "content", None)
        if not content or not isinstance(content, list):
            continue

        for content_item in content:
            if content_item.__class__.__name__ == "ResponseOutputText":
                text = getattr(content_item, "text", None)
                if text:
                    texts.append(text)

    return "\n".join(texts)

def get_relations_once(client, file_id):
    response = client.responses.create(
        model=MODEL,
        temperature=0,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_file", "file_id": file_id},
                    {"type": "input_text", "text": PROMPT_RELATION}
                ]
            }
        ],
    )
    raw_text = extract_text_from_response(response)
    json_candidate = find_json_array_substring(raw_text)
    if not json_candidate:
        return []
    try:
        return json.loads(json_candidate)
    except:
        return []


def merge_relations(r1, r2):
    def key(x):
        return (x["figure1_name"], x["figure2_name"])

    merged = {}

    for r in r1 + r2:
        merged[key(r)] = r  # deduplicate

    return list(merged.values())

def main():
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in environment before running.")

    client = OpenAI(api_key=api_key)
    book_code = reduce_book_title(INPUT_DIR)

    for FILE_PATH in PDF_FILES:
        print(f"\n=== Processing file: {FILE_PATH} ===")

        # Build output filenames dynamically:
        base, _ = os.path.splitext(os.path.basename(FILE_PATH))
        prefix = base.split("-")[0]
        OUTPUT_JSON_PATH = f"relational_questions/{INPUT_DIR}/{base}.json"
        OUTPUT_RELATION_JSON_PATH = f"relations/{INPUT_DIR}/{base}.json"
        os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(OUTPUT_RELATION_JSON_PATH), exist_ok=True)

        # 1) Upload file
        print(f"Uploading {FILE_PATH} with purpose={PURPOSE} ...")
        with open(FILE_PATH, "rb") as fh:
            upload = client.files.create(file=fh, purpose=PURPOSE)
        file_id = upload.id if hasattr(upload, "id") else upload.get("id")
        print("Uploaded. file_id:", file_id)

        # 2) Call Responses API with file reference and strict JSON instruction
        print("Calling Responses API to extract questions...")
        run1 = get_relations_once(client, file_id)

        if len(run1) < 10:  #If there are 10 relationship found, then run a second time and merge results
            print("Calling Responses API second time to extract questions...")
            run2 = get_relations_once(client, file_id)
            final_relations = merge_relations(run1, run2)
        else:
            final_relations = run1

        # 4) Validate with jsonschema
        valid_relations = []
        invalid_relations = []

        for rel in final_relations:
            try:
                validate(instance=rel, schema=RELATIONS_SCHEMA["items"])
                valid_relations.append(rel)
            except ValidationError as ve:
                print("Skipping invalid record:", rel.get("id"), "| Error:", ve.message)
                invalid_relations.append(rel)

        print(f"Valid: {len(valid_relations)} | Invalid: {len(invalid_relations)}")
        final_relations = valid_relations

        # 5) Filter out entries if either figure image does not exist
        print("Figure filtering...")
        FIGURE_DIR = f"figures/{INPUT_DIR}/{base}"


        def image_exists(fig_name):
            fig_path = os.path.join(FIGURE_DIR, fig_name)
            return any(os.path.exists(f"{fig_path}{ext}") for ext in [".png", ".jpg", ".jpeg"])

        valid_entries = []
        skipped = 0

        for item in final_relations:
            fig1 = item["figure1_name"]
            fig2 = item["figure2_name"]

            if image_exists(fig1) and image_exists(fig2):
                valid_entries.append(item)
            else:
                skipped += 1
                print(f" Skipping Q{item['id']} — Missing image(s): "
                      f"{fig1 if not image_exists(fig1) else 'VALID'} / "
                      f"{fig2 if not image_exists(fig2) else 'VALID'}")

        print(f" Success! {len(valid_entries)} relations with valid figures")

        # 6) Changing figure names and Creating ground truths using GPT
        relation_entries = []

        print("\nCreating ground truths from source text...")
        for i, entries in enumerate(valid_entries, start=1):
            entries["id"] = f"{book_code}_{prefix}_REL_{i}"
            entries["figure1_name"] = transform_figure_label(entries.get("figure1_name"))
            entries["figure2_name"] = transform_figure_label(entries.get("figure2_name"))
            source_text = replace_figures_in_text(entries.get("source_text"), transform_figure_label)
            entries["reason"] = replace_figures_in_text(entries.get("reason"), transform_figure_label)
            entries["source_text"] = source_text

            conversion = source_text_to_gt(source_text)
            ground_truth = conversion.get("ground_truth")
            relation_type = conversion.get("relation_type")

            # Eliminates null or "" values
            if not isinstance(ground_truth, str) or not ground_truth.strip():
                continue

            if not isinstance(relation_type, str) or not relation_type.strip():
                continue

            relation_entries.append({**entries, "ground_truth": ground_truth.strip(), "relation_type": relation_type.strip()})

        # Save relational JSON
        with open(OUTPUT_RELATION_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(relation_entries, fh, indent=2, ensure_ascii=False)

        print(f" Success! Saved {len(relation_entries)} final entries to {OUTPUT_RELATION_JSON_PATH}")

        # 7) Generate questions using GPT
        final_entries = []

        print("\nCreating question...")
        for item in relation_entries:
            rt = item["relation_type"]
            gt = item["ground_truth"]
            f1_n = item["figure1_name"]
            f2_n = item["figure2_name"]
            questions = create_questions(f1_n, f2_n, rt, gt)

            # Skip if nothing returned
            if not questions or not isinstance(questions, list):
                continue

            for q_obj in questions:

                # Validate structure
                if not isinstance(q_obj, dict):
                    continue

                q_relation_type = q_obj.get("relation_type")
                if not isinstance(q_relation_type, str) or not q_relation_type.strip():
                    q_relation_type = item.get("relation_type")

                q_text = q_obj.get("question", None)

                # Eliminate null / empty relational questions
                if not isinstance(q_text, str) or not q_text.strip():
                    continue

                mem_qs = q_obj.get("memory_questions", []) or []
                for i, mq in enumerate(mem_qs, start=1):
                    mq["memory_id"] = f"{item['id']}_MEM_{i}"
                    if "validation" in mq and isinstance(mq["validation"], dict):
                        mq["validation"]["validation_id"] = f"{item['id']}_VAL_{i}"


                final_entries.append({
                    **item,
                    "relation_type": q_relation_type,
                    "question": q_text.strip(),
                    "memory_questions": q_obj.get("memory_questions", []),
                    "textbook": INPUT_DIR,
                    "chapter": prefix,
                    "category": category
                })

        print(f" Kept {len(final_entries)} multimodal questions.")

        # 8) Save final cleaned JSON
        with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(final_entries, fh, indent=2, ensure_ascii=False)

        print(f" Success! Saved {len(final_entries)} final entries to {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    main()
