import json
import os

from openai import OpenAI
MODEL = "gpt-5.4-2026-03-05"

def source_text_to_gt(source_text):
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in environment before running.")

    client = OpenAI(api_key=api_key)


    PROMPT_INSTRUCTION= f'''
    
    You are creating a ground-truth relational statement between two figures based on a source_text.
    
    Step 1: Feasibility Check
    Determine whether the source_text provides enough explicit evidence of a meaningful relationship between the two figures.   
    
    A valid relationship must:
    - Be explicitly supported or strongly implied by the source_text
    - Involve both figures in a shared concept, process, or comparison
    If NO clear, evidence-supported relationship exists, return null and do NOT attempt to construct a relationship

    Step 2:  Generate Ground Truth
    If a valid relationship exists, rewrite the source_text into a single, clear ground_truth statement that explicitly links the two figures.
    
    Requirements:
    - Must explicitly mention BOTH figure identifiers exactly as they appear in the source_text. Otherwise, return null.
    - Must contain ONE clear relational clause connecting the two figures
    - Must be grounded in the source_text, but may paraphrase for clarity and fluency. Do NOT mention or refer to "source_text", "the text", "the passage", or any meta-source.
    - Must describe a specific, content-rich relationship, including: key concepts, mechanisms, or variables
    
    Relational Categories (Select ONE):
    Choose the category based on meaning (NOT wording). Prefer the categories below when applicable.
    
    * Spatial-contextual : If the relationship is based on physical location, position, or spatial arrangement
    * Sequential : If Figure 1 and Figure 2 represent different steps in a process over time. MUST reflect order between figures, not within a single figure
    * Cause-effect : If one figure shows a process, mechanism, or condition that directly produces the outcome shown in the other figure. Does one figure produce the outcome in the other? If yes → cause-effect.
    * Structural-functional : If one figure identifies the physical arrangement or internal components of a specific system, while the other figure illustrates the operational processes or regulatory mechanisms that those same components perform. Do both refer to the same system, with one explaining how it works? If yes → structural-functional
    * Hierarchical : If one figure shows a whole system and the other breaks down a part of it.
    * Analogical : If both figures show two different systems or contexts but same underlying principle/mechanism. “this works like that”
    * Conditional : If the relationship is explicitly conditional: “if X happens → then Y occurs”.
    * Comparative : If both figures depict the same underlying concept, process, or mechanism, but differ in context, system, scale, or conditions. Do both figures represent the same concept or process, but under different contexts, systems, conditions, or levels of detail? If yes → comparative.
    * Other: Use ONLY if none of the above categories accurately capture the relationship. This includes cases such as contextual linkage without clear category.
    
    IMPORTANT:
    - Do NOT force a relationship into one of the predefined categories if it does not fit well.
    - If selecting "Other", ensure the relationship is still clearly defined and specific (not vague or generic).
       
    Relational Expression Rules:
    - Use a clear relational phrase appropriate to the category. 
    - The relationship must be logically valid and text-supported.
    - Do NOT force a category if evidence is weak → return null instead.

    Strict Constraints:
    - Do NOT introduce new concepts not grounded in source_text
    - Do NOT describe figures independently without linking them
    - Do NOT rely on figure numbering alone as evidence of relationship
    
    Final Validation:
    Before output, ensure:
    - Both figures are explicitly mentioned in ground_truth
    - The relationship is meaningful and not superficial
    - The category matches the actual semantic relationship
    - The statement is natural, clear, and logically correct
    If any condition fails → return null and do NOT attempt to construct a ground_truth


    DATA:
    source_text: {source_text}
    
    OUTPUT FORMAT:
    - Output ONLY a JSON object and it MUST contain EXACTLY "ground_truth".
    - No extra keys. No extra text before or after the JSON array.
    
    Return ONLY valid JSON (no commentary, no markdown). Use this exact schema:
    
    [
        {{
        "ground_truth": <string>,
        "relation_type": <Comparative | Spatial-contextual | Sequential | Cause-effect | Structural-functional | Hierarchical | Analogical | Conditional | Other >,
        justification: <brief phrase or sentence citing evidence from source_text>
        }},
        ...
    ]
    '''

    try:
        #print("Calling Responses API to generate questions...")
        response = client.responses.create(
            model=MODEL,
            temperature=0.0,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": PROMPT_INSTRUCTION},
                    ]
                }
            ],
        )

        raw = (response.output_text or "").strip()

        if raw == "":
            return {"ground_truth": None, "relation_type": None}

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"ground_truth": raw, "relation_type": None}

        # If the model returned a list, take the first item
        if isinstance(parsed, list):
            if len(parsed) == 0:
                return {"ground_truth": None, "relation_type": None}
            parsed = parsed[0]

        ground_truth = None
        relation_type = None

        if isinstance(parsed, dict):
            ground_truth = parsed.get("ground_truth")
            relation_type = parsed.get("relation_type")
        elif isinstance(parsed, str):
            ground_truth = parsed

        if isinstance(ground_truth, str):
            ground_truth = ground_truth.strip()

        if isinstance(relation_type, str):
            relation_type = relation_type.strip()

        return {
            "ground_truth": ground_truth,
            "relation_type": relation_type
        }

    except Exception as e:
        print(f"Failed to extract question: {e}")
        return None
