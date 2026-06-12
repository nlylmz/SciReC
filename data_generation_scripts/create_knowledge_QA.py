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

from convert_fig_names import transform_figure_label, replace_figures_in_text, reduce_book_title

INPUT_DIR = "Calculus_Vol3"
PDF_FILES = sorted(glob.glob(os.path.join(INPUT_DIR, "*.pdf")))
category = "Mathematics"

# --------- CONFIG ----------
PURPOSE = "assistants"
MODEL = "gpt-5.4-2026-03-05"
# ---------------------------

QUESTIONS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["figure_id", "caption", "knowledge_questions"],
        "properties": {
            "figure_id": {"type": "string"},
            "caption": {"type": "string"},
            "knowledge_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type":"integer"},
                        "question": {"type": "string"},
                        "ground_truth": {"type": "string"},
                        "source_page": {
                            "oneOf": [
                                {"type": "integer"},
                                {"type": "string"}
                            ]
                        },
                        "source_text": {"type": "string"}
                    },
                    "required": [
                        "id",
                        "question",
                        "ground_truth",
                        "source_page",
                        "source_text"
                    ],
                    "additionalProperties": False
                }
            }
        },
        "additionalProperties": False
    }
}

PROMPT_INSTRUCTION = """
You are given a chapter from a textbook. Your task is to analyze the content and extract educational Q&A pairs that are specifically related to figures/sub-figures within chapters. For each figure:
    1-	Identify the figure ID as referenced in the chapter, and include the figure ID in every question but not mention about the caption or text.
    2-	Analyze the surrounding paragraphs, any explanatory text that clarifies the figure’s purpose, data, or concept.	
    3-  Focus only on figure-related content and avoid generic questions that can be answered without the figure. 
    4-  Ensure the questions test understanding of the visual and contextual information provided by the figure.
    5-  Generate questions which must require conceptual understanding of the process, mechanism, function, or significance illustrated in the figure.	
    6 - For figures that include numerical values, formulas, or worked examples, it is allowed to generate calculation-based questions where all required values are explicitly given in the text.
    7-  MUST generate the first question as a general knowledge/comprehension question about what the figure represents, ensuring it tests understanding of the main idea illustrated in the figure. The answer must be derived directly from the caption or associated text. Form a natural educational question without giving too much details. (e.g., “What process is illustrated in Figure 3.2?”) 
    8-  For each question, extract the ground truth answer derived directly from the text (give page number as source). The ground truths MUST be complete, grammatically correct sentences, not fragments or partial phrases.
    9-  Questions MUST avoid giving unnecessary descriptive or explanatory details.
    10- Do NOT include any phrases at the questions that refer to explanations, discussions, caption, description or information outside the figure (e.g., ‘according to’, ‘based on’, ‘as described’, ‘from the discussion’, etc.).
    11-	Do NOT generate counting, labeling, location-based, or purely visual questions.
    12- Do NOT hallucinate details not present in the caption or text.
    13-	For every figure, MUST generate at least two questions and MUST attempt to generate at least three independent knowledge-based questions. Only generate two if the text genuinely lacks enough information.

Return ONLY valid JSON (no commentary, no markdown). Use this exact schema:
[
    {
     "figure_id": <Figure X-X>,
     "caption": <string>,
     "knowledge_questions": [
       {
         "id": <integer>
         "question": <string>,
         "ground_truth": <string>,
         "source_page": <page number where this appears>,
         "source_text" : <string>
       },
        ...
      ]
    },
    ...
]

- Use double quotes, no trailing commas, and produce parsable JSON.
- If no questions are present, return an empty array [].
"""


def load_json(path):
    if not os.path.exists(path):
        return []

    if os.path.getsize(path) == 0:
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return []   # corrupted or invalid JSON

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

def get_knowledge(client, file_id):
    response = client.responses.create(
        model=MODEL,
        temperature=0,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_file", "file_id": file_id},
                    {"type": "input_text", "text": PROMPT_INSTRUCTION}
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
        OUTPUT_JSON_PATH = f"knowledge_questions/{INPUT_DIR}/{base}.json"
        os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)

        # 1) Upload file
        print(f"Uploading {FILE_PATH} with purpose={PURPOSE} ...")
        with open(FILE_PATH, "rb") as fh:
            upload = client.files.create(file=fh, purpose=PURPOSE)
        file_id = upload.id if hasattr(upload, "id") else upload.get("id")
        print("Uploaded. file_id:", file_id)

        # 2) Call Responses API with file reference and strict JSON instruction
        print("Calling Responses API to extract questions...")
        parsed = get_knowledge(client, file_id)
        if len(parsed) == 0:
            print("Calling API second time because of null value")
            run2 = get_knowledge(client, file_id)
            parsed = run2

        # 4) Validate with jsonschema
        valid_relations = []
        invalid_relations = []

        for rel in parsed:
            try:
                validate(instance=rel, schema=QUESTIONS_SCHEMA["items"])
                valid_relations.append(rel)
            except ValidationError as ve:
                print("Skipping invalid record:", rel.get("id"), "| Error:", ve.message)
                invalid_relations.append(rel)

        print(f"Valid: {len(valid_relations)} | Invalid: {len(invalid_relations)}")
        final_relations = valid_relations

        # 5) Convert figure_names and add fields
        knowledge_entries = []
        print("\n")
        for entries in final_relations:
            figure_id = transform_figure_label(entries.get("figure_id"))
            entries["figure_id"] = figure_id

            main_questions = []

            for i,question_data in enumerate(entries.get("knowledge_questions", []), start=1):
                if i == 1:
                    question_data["id"] = f"{book_code}_{figure_id}_KNOW_CAP_{i}"
                else:
                    question_data["id"] = f"{book_code}_{figure_id}_KNOW_{i}"
                question_data["source_text"] = replace_figures_in_text(question_data.get("source_text"), transform_figure_label)
                question_data["ground_truth"] = replace_figures_in_text(question_data.get("ground_truth"), transform_figure_label)
                question_data["question"] = replace_figures_in_text(question_data.get("question"),transform_figure_label)

                main_questions.append(question_data)

            knowledge_entries.append({
                **entries,
                "knowledge_questions": main_questions,
                "textbook": INPUT_DIR,
                "chapter": prefix,
                "category": category
            })

        # 5) Save final validated JSON
        with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(knowledge_entries, fh, indent=2, ensure_ascii=False)

        print(f"Success! Extracted {len(knowledge_entries)} knowledge entries. Saved to {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    main()
