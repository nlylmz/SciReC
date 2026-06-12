import os
import time
import random
import json
import re
import requests
from typing import Dict, Any

# ---- Configuration ----
API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("SCORING_API_KEY") or "<API_KEY>"
BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/")
MODEL_ID = (
    os.getenv("ANTHROPIC_MODEL_ID")
    or os.getenv("SCORING_MODEL_ID")
    or os.getenv("ANTHROPIC_MODEL")
    or "claude-sonnet-4-6"
)
ANTHROPIC_VERSION = os.getenv("ANTHROPIC_VERSION", "2023-06-01")
URL = f"{BASE_URL}/messages"

HEADERS = {
    "x-api-key": API_KEY,
    "anthropic-version": ANTHROPIC_VERSION,
    "Content-Type": "application/json",
}

# ---- Prompt template: instruct model to return strict JSON ----
PROMPT_KVM_TEMPLATE = """
    You are an evaluator assessing the accuracy of an "actual output" compared to an "expected output" (ground truth).
    Your task is to evaluate how well the actual output semantically aligns with the expected output in terms of correctness, completeness, and factual consistency.
    
    Follow these steps:
    - Identify the key facts, concepts, or conclusions in the expected output.
    - Compare the actual output to determine whether it captures these key facts.
    - Evaluate whether the actual output correctly reflects the facts in the expected output.
    - If the expected output includes image-derived information, treat it as standard reference facts.
    - If the 'actual output' includes additional details beyond what is required, do not decrease the score, as long as those details do not contradict the expected output."
    - Assign a final score based on how well the actual output semantically aligns with the expected output using the rubric below.
    
    Use the following scoring rubric:
    - 1–3: Incorrect; contradicts or fails to capture key facts from the expected output.
    - 4–6: Partial; includes some correct elements but misses important facts or contains notable inaccuracies.
    - 7–8: Mostly correct; captures most key facts with minor omissions or slight inaccuracies.
    - 9–10: Complete and accurate; fully contains the expected facts and has no contradictions.

    Scoring constraints (must be followed strictly):
    - If the main facts and concepts are correct, the score MUST be at least 7.
    - Missing contextual details alone should NOT reduce the score below 7 if the core facts are correct.
    - If the response mentions the correct answer but does not clearly identify it as the answer, or provides a different incorrect answer as primary, it should be treated as incorrect (score ≤ 3).
        
    Return your evaluation in JSON format:
    {{
      "score": <integer from 0 to 10>
    }}
    
    Actual Output:
    \"\"\"{actual_output}\"\"\"

    Expected Output (Ground Truth):
    \"\"\"{expected_output}\"\"\"
"""

PROMPT_REL_TEMPLATE = """
    You are an evaluator assessing the accuracy of an 'actual output' compared to an 'expected output' for relational reasoning tasks.

    Follow these evaluation steps:
    - "Identify the key facts and the core relationship described in the expected output (ground truth).",
    - "Compare the actual output to determine whether it captures these key facts.",
    - "Evaluate whether the actual output correctly reflects the relationship described in the expected output.",
    - "If the 'actual output' includes additional details beyond what is required, do not increase or decrease the score, as long as those details do not contradict the expected output."
    - "Assign a final score based on alignment with the expected output in terms of both factual accuracy and relational reasoning using rubric below."
    
    Use the following scoring rubric:
    - 1–3 : Response is incorrect or contradicts the expected output; fails to capture the key facts or the core relationship described in the ground truth.
    - 4–6 : The response includes some relevant concepts or facts from the expected output, but the main relationship is missing, incorrect, contradicted, or poorly explained, and it contains major omissions or lacks important contextual details.
    - 7–8 : Most key facts and the main relationship are correctly captured, but there are minor omissions, limited specificity or lack of figure-specific examples.
    - 9–10 : The response fully aligns with the expected output, including all key facts, the correct relational reasoning, and all important contextual details (e.g., specific examples). There are no omissions, no contradictions, and the explanation is clear and consistent.

    Scoring constraints (must be followed strictly):
    - If the core relationship and mechanism are correct, the score MUST be at least 7.
    - If important contextual details (such as figure-specific examples) are missing, the score MUST NOT exceed 8.
    - Missing contextual details alone should NOT reduce the score below 7 if the core relationship is correct.
    - If the response includes incorrect, misleading, or unsupported information about any figure (e.g., wrong components or incorrect interpretation), the score MUST NOT exceed 6.


    Return your evaluation in JSON format with:
    {{
      "score": <integer from 0 to 10>
    }}
    
    Actual Output:
    \"\"\"{actual_output}\"\"\"

    Expected Output (Ground Truth):
    \"\"\"{expected_output}\"\"\"

"""

# ---- helper: call Anthropic with retry/backoff ----
def call_anthropic(payload: dict, max_retries: int = 5, timeout: int = 400) -> dict:
    backoff = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(URL, headers=HEADERS, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            # retry on rate or server errors
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                wait = backoff + random.random() * 0.5
                print(f"[warn] recoverable response {resp.status_code}. retry {attempt}/{max_retries} in {wait:.1f}s")
                time.sleep(wait)
                backoff *= 2
                continue
            # unrecoverable
            raise RuntimeError(f"Request failed {resp.status_code}: {resp.text}")
        except requests.exceptions.Timeout:
            wait = backoff + random.random() * 0.5
            print(f"[warn] timeout. retry {attempt}/{max_retries} in {wait:.1f}s")
            time.sleep(wait)
            backoff *= 2
        except requests.exceptions.RequestException as e:
            wait = backoff + random.random() * 0.5
            print(f"[warn] request exception {e}. retry {attempt}/{max_retries} in {wait:.1f}s")
            time.sleep(wait)
            backoff *= 2
    raise RuntimeError("Retries exhausted when calling Anthropic/Claude")


# ---- helper: parse model output robustly ----
def parse_score_from_text(text: str) -> Dict[str, Any]:
    score = None

    # 1) direct JSON parse
    try:
        json_obj = json.loads(text)
    except Exception:
        json_obj = None

    # 2) fallback: try to extract from fenced code block or first brace block
    if not isinstance(json_obj, dict):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start:end+1]
            try:
                json_obj = json.loads(candidate)
            except Exception:
                json_obj = None

    if isinstance(json_obj, dict):
        raw_score = json_obj.get("score")
        if isinstance(raw_score, (int, float)):
            score = int(round(raw_score))
        elif isinstance(raw_score, str):
            m = re.search(r"\b(10|[0-9])\b", raw_score)
            if m:
                score = int(m.group(1))

    if score is None:
        m = re.search(r"\b(10|[0-9])\b", text)
        score = int(m.group(1)) if m else 0

    score = max(0, min(10, int(score)))

    return {
        "score": score,
    }

# ---- main API: compare two texts ----
def compare_texts(reference: str, candidate: str, type: str) -> Dict[str, Any]:
    """
    Sends reference and candidate to the model, asks for a 0-10 score, and returns parsed result.
    """
    try:
        if type == "relation":
            prompt_template = PROMPT_REL_TEMPLATE
        else:
            prompt_template = PROMPT_KVM_TEMPLATE
    except KeyError:
        raise ValueError(f"Unsupported type: {type}")

    prompt = prompt_template.format(
        actual_output=candidate,
        expected_output=reference
    )

    payload = {
        "model": MODEL_ID,
        "max_tokens": 50,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    raw_resp = call_anthropic(payload)
    # extract model text - Anthropic responses place text at ['content'][0]['text']
    model_text = ""
    try:
        if "content" in raw_resp and isinstance(raw_resp["content"], list) and len(raw_resp["content"]) > 0:
            # Some shapes: content[0]['text'] or content[0]['content'] depending on API
            first = raw_resp["content"][0]
            if isinstance(first, dict):
                model_text = first.get("text") or first.get("content") or ""
            elif isinstance(first, str):
                model_text = first
        else:
            # fallback: stringified body
            model_text = json.dumps(raw_resp)
    except Exception:
        model_text = json.dumps(raw_resp)

    parsed = parse_score_from_text(model_text)
    return parsed
