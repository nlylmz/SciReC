"""
Before running:
  export OPENAI_API_KEY="sk-..."
  pip install openai jsonschema
"""

import os
from openai import OpenAI
import json
from typing import List, Dict, Any, Optional
from jsonschema import validate, ValidationError

# --------- CONFIG ----------
MODEL = "gpt-5.4-2026-03-05"
# ---------------------------


QUESTIONS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["relation_type", "question", "memory_questions"],
        "properties": {
            "relation_type": {"type": "string"},
            "question": {"type": "string"},
            "memory_questions":{
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "figure_id": {"type": "string"},
                        "question": {"type": "string"},
                        "ground_truth": {"type": "string"},
                        "validation": {
                            "type": "object",
                            "properties": {
                                "validation_question": {"type": "string"}
                            },
                            "required": ["validation_question"],
                            "additionalProperties": False
                        }
                    },
                    "required": [
                        "figure_id",
                        "question",
                        "validation",
                        "ground_truth",
                    ],
                    "additionalProperties": False
                }
            }
        },
        "additionalProperties": False
    }
}

def is_valid_question(obj):
    try:
        validate(instance=obj, schema=QUESTIONS_SCHEMA["items"])
        return True
    except ValidationError as e:
        print("Validation error:", e.message)
        return False

def extract_questions(response) -> Optional[List[Dict[str, Any]]]:
    try:
        raw = (getattr(response, "output_text", None) or "").strip()

        # If model returned nothing at all
        if raw == "":
            return None
        # Try to parse JSON
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            print("JSON FAILED:", e)
            print("RAW:", raw[:800])
            return None

        combined: List[Dict[str, Any]] = []

        # Normalize parsed into list
        if isinstance(parsed, dict):
            items = [parsed]
        elif isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, str):
            items = [{"question": parsed}]
        else:
            return [{"relation_type": None, "question": raw, "memory_questions": []}]

        # Fix nested JSON inside "question"
        fixed_items = []
        for it in items:
            if isinstance(it, dict):
                q = it.get("question")

                # Detect JSON string inside question
                if isinstance(q, str) and q.strip().startswith("["):
                    try:
                        nested = json.loads(q)

                        if isinstance(nested, list):
                            fixed_items.extend(nested)
                            continue  # skip original broken item

                    except json.JSONDecodeError:
                        pass

            fixed_items.append(it)

        items = fixed_items

        for it in items:
            if not isinstance(it, dict):
                # skip non-dict items (be forgiving)
                continue

            # Normalize top-level question text
            q_text = it.get("question")
            if isinstance(q_text, str):
                q_text = q_text.strip()
            else:
                # if absent or not string, coerce to None
                q_text = None

            relation_type = it.get("relation_type") or it.get("relationType")
            if isinstance(relation_type, str):
                relation_type = relation_type.strip()
            else:
                relation_type = None

            # Step 6: enforce required top-level fields
            if not q_text:
                continue

            if not relation_type:
                continue

            # Normalize memory_questions list
            mq_raw = it.get("memory_questions", [])
            mq_list: List[Dict[str, Any]] = []

            if isinstance(mq_raw, list):
                for mq in mq_raw:
                    if not isinstance(mq, dict):
                        # skip malformed memory-question entries
                        continue

                    # Pull expected fields; allow alternative keys if needed
                    figure_id = mq.get("figure_id") or mq.get("figure_name") or mq.get("figureId")
                    if isinstance(figure_id, str):
                        figure_id = figure_id.strip()
                    else:
                        figure_id = None

                    mq_q = mq.get("question")
                    if isinstance(mq_q, str):
                        mq_q = mq_q.strip()
                    else:
                        mq_q = None

                    validation_obj = mq.get("validation")
                    if isinstance(validation_obj, dict):
                        mvq_q = validation_obj.get("validation_question")
                        if isinstance(mvq_q, str):
                            mvq_q = mvq_q.strip()
                        else:
                            mvq_q = None
                    else:
                        mvq_q = None

                    ground_truth = mq.get("ground_truth") or mq.get("groundTruth") or mq.get("answer")
                    if isinstance(ground_truth, str):
                        ground_truth = ground_truth.strip()
                    else:
                        ground_truth = None

                    mq_list.append({
                        "figure_id": figure_id,
                        "question": mq_q,
                        "ground_truth": ground_truth,
                        "validation": {
                            "validation_question": mvq_q
                        }
                    })

            else:
                # If memory_questions is not a list, ignore it and keep empty
                mq_list = []

            candidate = {
                "relation_type": relation_type,
                "question": q_text,
                "memory_questions": mq_list
            }

            if is_valid_question(candidate):
                combined.append(candidate)
            else:
                print("Dropped invalid item:", candidate)

        return combined

    except Exception as e:
        # Don't crash the caller; print for debugging and return None
        print(f"Failed to extract questions: {e}")
        return None


def create_questions(figure1_name,figure2_name,relation_type, ground_truth):
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in environment before running.")

    client = OpenAI(api_key=api_key)

    PROMPT_INSTRUCTION = f'''
    You are a question-generation assistant for a vision+text dataset.

    You will be given:
    1) A QUESTION TEMPLATE SET (below),where example questions are grouped by relation_type.
    2) One RELATIONAL JSON object contains:
       - figure1_name
       - figure2_name
       - relation_type 
       - ground_truth 

    Your task:
    Step 1: For EACH given relational JSON object, generate ONE question that matches its relation_type and is grounded in the ground_truth.
    
    Guidelines:
    - Use the corresponding template as a base, but you may slightly revise it to better align with the ground_truth.
    - The question must accurately reflect the ground_truth, even if minor template adjustments are needed.
    - The question MUST explicitly include BOTH figure names exactly as they appear in ground_truth. Both {{F1}} and {{F2}} placeholders MUST be filled with their corresponding figure names.
    - If relation_type conflicts with the relationship expressed in ground_truth, IGNORE relation_type and follow ground_truth for question generation. In that case reselect a new relation_type from the list <Comparative | Spatial-contextual | Sequential | Cause-effect | Structural-functional | Hierarchical | Analogical | Conditional | Other>
    - Keep the question concise and natural and avoid unnecessary elaboration, examples, or explanations in the question. Avoid answer leakage!
    
    Constraints:
    - The question must preserve the SAME relationship type as ground_truth.
    - Do NOT use a template if it forces the wrong relationship. Templates are optional and must not override ground_truth.
    - Do NOT introduce new facts, entities, attributes, relationships or explanations that are not present in ground_truth.
    - Avoid unnecessary elaboration, examples, or explanations in the question.
    - The question must be answerable using only the given ground truth and do not rely on external facts, assumptions, or prior knowledge.
    
    Step 2: After finalizing the candidate question, verify that every required concept, entity, and relation in the question is explicitly present in ground_truth. Verification steps must be performed internally.
    - If the question cannot be fully and explicitly answered using only ground_truth, output exactly: {{ "question": null }}.
    - If the question does not include BOTH figure names exactly as they appear in ground_truth, output exactly: {{ "question": null }}.
    - If the question passes verification, output exactly:  {{ "question": "<the concise question string>" }} and nothing else.

    Step 3: After validating and finalizing relational questions, MUST create two independent memory questions — one for Figure1 one for Figure 2 — based on the exact facts needed to answer the relational question.
    - Each question must refer to only one figure ID in the question and do not mention the other figure.
    - Ask for the specific fact, visual cue, or piece of evidence from that figure that is necessary to answer the relational question. Do NOT ask for the relation itself. 
    - Questions must be concise. Do not include explanatory phrases or extended descriptions.   
    - The memory questions must be answerable using only the given ground truth do not rely on external facts, assumptions, or prior knowledge. 
    
    If you cannot generate two valid memory questions:
    - Re-extract one atomic fact for each figure from the ground_truth
    - Then regenerate the memory questions

    Step 4: After creating memory questions, MUST create two additional questions as validation versions of those memory questions.
    - Each validation question must include the figure ID, target exactly the same information and have the same correct answer as its corresponding memory question.
    - The validation question MUST differ only in surface form (e.g., slight rewording, word order changes, or minor phrasing adjustments).
    - Do not add, remove, or replace any details. Not introduce new descriptive details, explanations, qualifiers, or constraints.

    
    OUTPUT FORMAT:
    - Output ONLY a JSON object and it MUST contain EXACTLY "question".
    - No extra keys. No extra text before or after the JSON array.
    
    DATA:
    relation_type: {relation_type}
    ground_truth: {ground_truth}
    figure1_name: {figure1_name}
    figure2_name: {figure2_name}
    
    PLACEHOLDER MAPPING:
    - Use figure names dynamically:
      {{F1}} = figure1_name
      {{F2}} = figure2_name
    - When templates include placeholders like {{concept}}, {{attribute}}, {{process}}, etc.:
      - Only fill them with words/phrases that appear in ground_truth.
    
    QUESTION TEMPLATES (choose ONE template that best matches relation_type and fill with {{F1}}/{{F2}}):
    
    1) Comparative
    - "How does {{F1}} differ from {{F2}} with respect to {{attribute/concept/function}}?"
    - "What is one key similarity between {{F1}} and {{F2}} regarding {{attribute/concept/function}}?"
    - "What does {{F1}} emphasize that {{F2}} does not, and vice versa?"
    - "How do {{F1}} and {{F2}} complement each other while highlighting different aspects of {{concept}}"
    - "What key contrast in {{attribute/concept/function/event}} can be identified between {{F1}} and {{F2}}?"
    
    2) Spatial-contextual
    - "How does the position or organization of {{entity}} in {{F1/F2}} correspond to the structural context shown in {{F2/F1}}?"
    - "How does the position of {{entity}} change between {{F1}} and {{F2}}?"
    - "How does {{F1/F2}} spatially elaborate {{structure/arrangement}} implied in {{F2/F1}}?"
    - "How does {{entity}}’s placement in {{environment}} differ between {{F1}} and {{F2}}?"
    - "How does {{F1/F2}} provide spatial or contextual detail that complements {{content}} in {{F2/F1}}?"
    
    3) Sequential
    - "What is the sequence between {{F1}} and {{F2}} with respect to {{attribute/concept/function}}?"
    - "If these figures are stages of {{concept}}, what stage is shown in {{F1}} and what stage in {{F2}}?"
    - "What changed from {{F1/F2}} to {{F2/F1}} that indicates progression of {{state_change}}?"
    - "If {{F1/F2}} precedes {{F2/F1}}, what likely intermediate step occurs between them?"
    - "Write a short timeline linking {{F1}} and {{F2}} for the {{concept}} using terms from the figures."
    - "How do {{F1}} and {{F2}} progress with respect to {{attribute/concept/function}}?"
    
    4) Cause-effect
    - "What in {{F1/F2}} could plausibly cause {{case/situation/outcome}} shown in {{F2/F1}}?"
    - "Which detail in {{F1/F2}} most likely produced {{effect/outcome}} in {{F2/F1}}?"
    - "List multiple possible causes visible in {{F1/F2}} that could explain {{outcome}} in {{F2/F1}}."
    - "If {{F1/F2}} is not the cause of {{event/outcome}} in {{F2/F1}}, what alternative cause could explain {{F2/F1}}?"
    - "How are {{F1}} and {{F2}} related in cause and effect regarding {{concept}}?"
    
    5) Structural-functional
    - "Which parts or components shown in {{F1/F2}} are associated with {{functions}} described in {{F2/F1}}?"
    - "How does the structure in {{F1/F2}} support what is described in {{F2/F1}}?"
    - "How do the components shown in {{F1/F2}} relate to how {{system}} operates as explained in {{F2/F1}}?"
    - "What structural features highlighted in {{F1/F2}} correspond to {{functional}} explanation provided in {{F2/F1}}?"
    - "What aspect of the structure in {{F1/F2}} appears necessary for {{function/role}} described in {{F2/F1}}?"
    
    6) Hierarchical
    - "How does the concept shown in {{F1/F2}} relate hierarchically to {{constituents/subunits}} described in {{F2/F1}}?"
    - "How does {{F1/F2}} break down or decompose {{concept}} introduced in {{F2/F1}} into parts or levels?"
    - "How do {{F1}} and {{F2}} illustrate a hierarchy of {{concepts/components}}?"
    - "How can {{concepts/information/components}} in {{F1}} and {{F2}} be aligned into a single hierarchy from broader concepts to finer-grained components?"
    - "How does {{F1/F2}} provide a top-level view that is refined or expanded by {{concepts/information/components}} in {{F2/F1}}?"
    
    7) Analogical
    - "What shared principle connects {{situation}} in {{F1}} and {{F2}}?"
    - "What plays the same role in {{F1/F2}} as {{role_object}} does in {{F2/F1}}?"
    - "How do {{F1}} and {{F2}} provide parallel explanations of {{concepts}} at different levels?"
    - "How is the relationship shown in {{F1/F2}} analogous to the relationship shown in {{F2/F1}}?"
    - "How does {{organization}} shown in {{F1/F2}} mirror or correspond to the organization shown in {{F2/F1}}?"
    
    8) Conditional
    - "If {{condition_change}} happened in {{F1/F2}}, how would it likely affect {{outcome}} in {{F2/F1}}?"
    - "If {{key_factor}} were absent in {{F1/F2}}, would {{result}} still occur? Use {{F2/F1}} as justification."
    - "Suppose {{scenario}}. Which figure ({{F1}} or {{F2}}) better matches the expected result, and why?"
    - "Under what condition would {{situation}} in {{F1/F2}} transition into one like {{F2/F1}}?"
    - "If {{assumption}} is true, what conclusion follows when comparing {{F1}} and {{F2}}?"
    
    9) Other
    - How does {{F1/F2}} relate to {{F2/F1}}?
    - What is the relationship between {{F1}} and {{F2}}?
    - How does the information in {{F1/F2}} connect to what is shown in {{F2/F1}}?
    
    
    Return ONLY valid JSON (no commentary, no markdown). Use this exact schema:
    [
    {{
     "relation_type" : <Comparative | Spatial-contextual | Sequential | Cause-effect | Structural-functional | Hierarchical | Analogical | Conditional | Other>
     "question": <string>,
     "memory_questions": [
       {{
         "figure_id": <Figure X-X>
         "question": <string>,
         "ground_truth": <string>,
         "validation":
            {{
                "validation_question": <string>,
            }}
       }},
        ...
      ]
    }},
    ...
]
'''

    #print("Calling Responses API to generate questions...")
    response = client.responses.create(
        model=MODEL,
        temperature=0,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": PROMPT_INSTRUCTION},
                ]
            }
        ],
    )

    created_questions = extract_questions(response)
    return created_questions

