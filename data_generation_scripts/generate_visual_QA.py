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
category= "Mathematics"

# --------- CONFIG ----------
PURPOSE = "assistants"
MODEL = "gpt-5.4-2026-03-05"
# ---------------------------

QUESTIONS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["figure_id", "visual_questions"],
        "properties": {
            "figure_id": {"type": "string"},
            "visual_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type":"integer"},
                        "category": {"type": "string"},
                        "question": {"type": "string"},
                        "ground_truth": {"type": "string"},
                        "source_page": {
                            "oneOf": [
                                {"type": "integer"},
                                {"type": "string"}
                            ]
                        },
                    },
                    "required": [
                        "id",
                        "category",
                        "question",
                        "ground_truth",
                        "source_page",
                    ],
                    "additionalProperties": False
                }
            }
        },
        "additionalProperties": False
    }
}
#- If no template fits perfectly, choose the closest matching template and adapt it conservatively without introducing new question styles.
PROMPT_INSTRUCTION = '''
   You are a question-generation assistant for a vision+text dataset. 
   
   You are given
    1) a chapter from a textbook.
    2) A QUESTION TEMPLATE SET (below)

   Your task:
   For the given chapter, generate strictly visual grounded questions related only to the figures and sub-figures in the chapter. 
   - Questions must be strictly follow the template by replacing its placeholders, without introducing new question styles.  
   - Identify the figure ID referenced in the chapter and include the figure ID in every question but not mention about the caption.
   - Questions must NOT require domain knowledge, interpretation, multi-step reasoning, inference or conceptual understanding.
   - For each question, extract the ground truth answer derived directly from the text (give page number as source) related to the figure.
   - For each question, assign a category corresponding to the template title.
   - Focus only on figure-related content and avoid generic questions that can be answered without the figure.
   - Do NOT hallucinate or infer any information not explicitly written.
`  - Do NOT include any phrases at the questions that refer to explanations, discussions, caption, description or information outside the figure (e.g., ‘according to’, ‘based on’, ‘as described’, ‘from the discussion’, etc.).
   - Simple visual-text mappings explicitly stated in the text (e.g., a visual features) are allowed and do not count as inference. Do not map to abstract concepts, functions, real-world applications, relationships, or meanings.
   - For graph-based figures, identifying explicitly stated increases, decreases, or changes is allowed and does not count as interpretation.
   - For every figure, MUST generate at least one question. If necessary, use simple visual identification and direct visual-text association questions (e.g., labels, elements, positions but NOT sub-figure labels like a, b, C) even if information is minimal.
   - For each figure, attempt to generate at least three independent vision-based questions using different templates. Only generate fewer than three if the figure genuinely lacks enough distinct visual information.
   - If no template fits perfectly, choose the closest matching template and adapt it conservatively without introducing new question styles and asking knowledge-based questions.

   OUTPUT FORMAT:
   - Output ONLY a JSON object".
   - No extra keys. No extra text before or after the JSON array.

   PLACEHOLDER MAPPING:
   When templates include placeholders like {Figure X}, {concept}, {attribute}, {process}, etc.:
     - Only fill them with words/phrases that appear in text.

   QUESTION TEMPLATES:
   1) Structure and Quantitative
    - "According to the labels in {Figure X}, how many distinct components make up the {System Name}?"
    - "How many different categories are represented in the legend of {Figure X}"
    - "Based on the numbering in {Figure X}, which step occurs immediately after {Step Name}?"
    - "Which element in {Figure X} is highlighted or circled to indicate its importance?"
    - "How many {visible elements} are shown in {Figure X}?"
    - "How many times does the term “{X}” appear in {Figure X}?"

   2) Relational and Directional
    - "Looking at the flow of {Figure X}, does the process move in a linear direction or is it a repeating cycle?"
    - "Which two components are connected by the central bridge shown in the illustration in {Figure X}?"
    - "In {Figure X}, is {Element A} positioned as a subset of {Element B}, or are they shown as separate entities?"
    - "Which elements are directly connected by arrows in {Figure X}?"
    - "What connects {element A} to {element B} in {Figure X}?"
    - "Which components share a direct line connection in {Figure X}?"
    - "What structure appears to the left of the {X} in {Figure X}?"
   
   3) Interpretation of Labels in Graphs
    - “What variable is represented on the {x-axis/y-axis} in {Figure X}?”
    - “What unit is used on the {x-axis/y-axis} in {Figure X}?”
    - “What quantity is being measured in {Figure X}?”
    - “What change in {quantity} is described in {Figure X}?”
    - “Which quantity {increase/decrease} in {Figure X}?”
    - “Where does {increase/decrease} occur in {Figure X}?”
    - "At which labeled point does the graph in {Figure X} reach its highest value?"
    - “Where is the {highest/lowest} value described in {Figure X}?”
    - "What change occurs in {quantity} across {component} in {Figure X}?"

   4) Identification
    - "What are the labels of the {components} in {Figure X}?"
    - "What text appears inside the {specific shape or box} in {Figure X}?"
    - "What information is provided in the legend of {Figure X}?"
    - "What is the maximum value shown on the vertical axis in {Figure X}?"
    - "What is the minimum labeled value on the horizontal axis in {Figure X}?"
    - "Which column has the highest numerical value in {Figure X}?"

   5) Location/ Position
    - "Which component is placed at the very center of {Figure X}, suggesting it is the focal point?"
    - "In the hierarchy shown in {Figure X}, which items are located at the 'bottom' or foundational level?"
    - "Is the movement in this process in {Figure X} depicted as moving from left-to-right or top-to-bottom?"
    - "Which component is positioned at the {top/bottom/center} of {Figure X}?"
    - "Which element appears on the left/right side of {Figure X}?"
    - "What text appears in the central {Figure X}?"
    - "Which element is located directly below {X} in {Figure X}?"

    6) Sequence/ Order
`   - "In {Figure X}, between {Point A} and {Point B} on the horizontal axis, does the trend line move upward, downward, or remain flat?"
    - "Which section of the pie chart represents the largest percentage of the whole in {Figure X}?"
    - "What sequence is indicated by the numbered labels in {Figure X}?"
    - "Which element appears first according to numbering in {Figure X}?"
    - "Which element appears last according to numbering in {Figure X}?"
    - "According to the arrows, which step follows {Step X} in {Figure X}?"
    - "What connects the {A} to the {B} in {Figure X}?
    - "How many total steps are shown in {Figure X}?"
    - "Which step appears to have multiple inputs in {Figure X}?"
    - "Which labeled component disappears in the final stage in {Figure X}?"
    - "What new labeled structure appears in the second panel in {Figure X}?"
    
    7) Categorization and Grouping
    - "How many items are grouped together under the {item/box} in {Figure X}?"
    - “Which elements are described as belonging to the same group in {Figure X}?”
    - “What label is used to describe a group of elements in {Figure X}?”
    - "Are {Item A} and {Item B} in {Figure X} placed within the same labeled group or different groups?"
    - “What grouping of elements is described on the [left/right/top/bottom] side of {Figure X}?”
    - "How many categories are shown in the legend in {Figure X}?"
    
    8) Hierarchical
    - “Which category is described as the top level in {Figure X}?”
    - “Which categories are described as sharing the same parent in {Figure X}?”
    - “What hierarchical relationship is described between {Item A} and {Item B} in {Figure X}?”
    - "Which two categories share the same immediate parent in {Figure X}?"
    - "Which node has the most direct subcategories in {Figure X}?"
    - “How many subcategories are described under {Category} in {Figure X}?”


   Return ONLY valid JSON (no commentary, no markdown). Use this exact schema:
[
    {
     "figure_id": <Figure X-X>,
     "visual_questions": [
       {
         "id": <integer>,
         "category" <string>,
         "question": <string>,
         "ground_truth": <string>,
         "source_page": <page number where this appears>,
       },
        ...
      ]
    },
    ...
]
'''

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

def get_visuals(client, file_id):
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
        OUTPUT_JSON_PATH = f"visual_questions/{INPUT_DIR}/{base}.json"
        os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)

        # 1) Upload file
        print(f"Uploading {FILE_PATH} with purpose={PURPOSE} ...")
        with open(FILE_PATH, "rb") as fh:
            upload = client.files.create(file=fh, purpose=PURPOSE)
        file_id = upload.id if hasattr(upload, "id") else upload.get("id")
        print("Uploaded. file_id:", file_id)

        # 2) Call Responses API with file reference and strict JSON instruction
        print("Calling Responses API to extract questions...")
        parsed = get_visuals(client, file_id)
        if len(parsed) == 0:
            print("Calling API second time because of null value")
            run2 = get_visuals(client, file_id)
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
        visual_entries = []
        print("\n")
        for entries in final_relations:
            figure_id = transform_figure_label(entries.get("figure_id"))
            entries["figure_id"] = figure_id

            visual_questions = []

            for i,question_data in enumerate(entries.get("visual_questions", []), start=1):
                question_data["id"] = f"{book_code}_{figure_id}_VIS_{i}"
                question_data["ground_truth"] = replace_figures_in_text(question_data.get("ground_truth"), transform_figure_label)
                question_data["question"] = replace_figures_in_text(question_data.get("question"),transform_figure_label)

                visual_questions.append(question_data)
            visual_entries.append({
                **entries,
                "visual_questions": visual_questions,
                "textbook": INPUT_DIR,
                "chapter": prefix,
                "category": category
            })

        # 5) Save final validated JSON
        with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as fh:
            json.dump(visual_entries, fh, indent=2, ensure_ascii=False)

        print(f"Success! Extracted {len(visual_entries)} visual entries. Saved to {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    main()
