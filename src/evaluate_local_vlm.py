import base64
import json
import os
from typing import Dict, List, Optional

from openai import OpenAI
from PIL import Image
import io


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_KEY = "EMPTY"

# Default to roughly 9B-class vision-language models where available. Some
# model families do not have an exact 9B multimodal checkpoint, so we use the
# closest commonly-served instruct/chat variant.
MODEL_ALIASES: Dict[str, str] = {
    "Qwen3.5-9B": "Qwen/Qwen3.5-9B",
    "Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct",
    # Reasoning-strengthened via RL/math/problem-solving tuning.
    "Qwen2.5-VL-32B": "Qwen/Qwen2.5-VL-32B-Instruct",
    "InternVL3": "OpenGVLab/InternVL3-9B",
    # Reasoning-oriented InternVL3.5 family.
    "InternVL3.5-14B": "OpenGVLab/InternVL3_5-14B-HF",
    "DeepSeek-VL2-Tiny": "deepseek-ai/deepseek-vl2-tiny",
    "DeepSeek-VL2-Small": "deepseek-ai/deepseek-vl2-small",
    "Llama 4": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "Gemma3-27B": "google/gemma-3-27b-it",
    "Gemma4-26B-A4B": "google/gemma-4-26B-A4B-it",
    "Mistral 3": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "LLaVA": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "Molmo2-8B": "allenai/Molmo2-8B",
    # Hybrid fast/deep thinking multimodal model.
    "MiniCPM-V-4.5": "openbmb/MiniCPM-V-4_5",
    # Explicit thinking/reasoning model.
    "GLM-4.1V-9B-Thinking": "zai-org/GLM-4.1V-9B-Thinking",
    # Explicit reasoning vision model.
    "Phi-4-reasoning-vision-15B": "microsoft/Phi-4-reasoning-vision-15B",
}


def supported_model_names() -> List[str]:
    return sorted(MODEL_ALIASES)


def resolve_model_id(model_name: str) -> str:
    """Resolve a friendly model alias to the served model id.

    Per-model env overrides let you keep the CLI stable even if your local
    server exposes a quantized or renamed checkpoint.
    """
    if os.getenv("LOCAL_VLM_MODEL_ID"):
        return os.environ["LOCAL_VLM_MODEL_ID"]

    env_key = (
        "MODEL_ID_"
        + "".join(ch if ch.isalnum() else "_" for ch in model_name.upper()).strip("_")
    )
    if os.getenv(env_key):
        return os.environ[env_key]
    return MODEL_ALIASES.get(model_name, model_name)


def encode_image(image_path: str) -> str:
    """Open an image and encode it as JPEG base64."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        max_side = int(os.getenv("LOCAL_VLM_IMAGE_MAX_SIDE", "0") or "0")
        if max_side > 0:
            img.thumbnail((max_side, max_side))
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")


def extract_answer(content_str: Optional[str]) -> str:
    if content_str is None:
        return ""

    text = str(content_str or "").strip()
    candidates = [text]

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidates.append("\n".join(lines).strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start:end + 1])

    def stringify_answer(answer) -> str:
        if answer is None:
            return ""
        if isinstance(answer, list):
            return " ".join(map(str, answer)).strip()
        if isinstance(answer, dict):
            return json.dumps(answer).strip()
        return str(answer).strip()

    for candidate in candidates:
        if not candidate:
            continue
        try:
            content = json.loads(candidate)
            if isinstance(content, dict):
                return stringify_answer(content.get("answer", ""))
        except Exception:
            continue

    try:
        return stringify_answer(json.loads(text))
    except Exception:
        return text


def model_disallows_system_role(model_id: str) -> bool:
    model_key = str(model_id or "").lower()
    return "molmo" in model_key


def messages_for_model(model_id: str, messages: List[Dict], current_user_content: List[Dict]) -> tuple[List[Dict], List[Dict]]:
    """Adapt chat history for models with stricter chat templates."""
    if not model_disallows_system_role(model_id):
        return messages, current_user_content

    system_texts = [
        str(message.get("content", "")).strip()
        for message in messages
        if message.get("role") == "system" and message.get("content")
    ]
    adapted_messages = []
    for message in messages:
        if message.get("role") == "system":
            continue

        content = message.get("content")
        if isinstance(content, list):
            content = [
                part
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
        adapted_messages.append({**message, "content": content})

    adapted_current_user_content = list(current_user_content)
    if system_texts and not adapted_messages and adapted_current_user_content:
        first_part = adapted_current_user_content[0]
        if first_part.get("type") == "text":
            first_part = dict(first_part)
            first_part["text"] = "\n\n".join(system_texts + [str(first_part.get("text", ""))])
            adapted_current_user_content[0] = first_part

    return adapted_messages, adapted_current_user_content


def make_chat_completion(client, model_id, messages, question, encoded_fig, figure_file, session):
    current_user_content = [{"type": "text", "text": f"{question}"}]

    if encoded_fig:
        current_user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded_fig}"}
        })

    request_history, request_user_content = messages_for_model(model_id, messages, current_user_content)
    request_messages = request_history + [{"role": "user", "content": request_user_content}]
    seed = os.getenv("LOCAL_VLM_SEED")
    request_kwargs = {
        "model": model_id,
        "messages": request_messages,
        "max_tokens": int(os.getenv("LOCAL_VLM_MAX_TOKENS", "3520")),
        "temperature": float(os.getenv("LOCAL_VLM_TEMPERATURE", "1.0")),
        "top_p": float(os.getenv("LOCAL_VLM_TOP_P", "0.95")),
        "presence_penalty": float(os.getenv("LOCAL_VLM_PRESENCE_PENALTY", "1.5")),
    }
    if seed:
        request_kwargs["seed"] = int(seed)

    print(f"Evaluating with {model_id}...")
    response = client.chat.completions.create(**request_kwargs)

    if request_history:
        history_content = [{"type": "text", "text": f"{question}"}]
    else:
        history_content = [
            part
            for part in request_user_content
            if part.get("type") == "text"
        ]

    keep_image_in_history = not model_disallows_system_role(model_id)
    if keep_image_in_history and encoded_fig and figure_file and figure_file not in session.seen_images:
        history_content = list(history_content)
        history_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded_fig}"}
        })
        session.seen_images.add(figure_file)

    messages.append({"role": "user", "content": history_content})
    messages.append({"role": "assistant", "content": response.choices[0].message.content})

    return response


def evaluate_local_vlm(model_name, question, figure_file, figure_dir, session):
    client = OpenAI(
        base_url=os.getenv("LOCAL_VLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.getenv("LOCAL_VLM_API_KEY", DEFAULT_API_KEY),
        timeout=float(os.getenv("LOCAL_VLM_TIMEOUT", "600")),
        max_retries=int(os.getenv("LOCAL_VLM_MAX_RETRIES", "0")),
    )
    model_id = resolve_model_id(model_name)

    if figure_file:
        file_path = os.path.join(figure_dir, figure_file)
        if os.path.exists(file_path):
            encoded_fig = encode_image(file_path)
        else:
            print(f"File not found: {file_path}")
            encoded_fig = None
    else:
        encoded_fig = None

    response = make_chat_completion(
        client,
        model_id,
        session.messages,
        question,
        encoded_fig,
        figure_file,
        session,
    )

    return extract_answer(response.choices[0].message.content)
