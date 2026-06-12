import json
import os
from typing import Any, Dict, List, Optional

from PIL import Image


MODEL_ID = os.getenv("DEEPSEEK_VL_LEGACY_MODEL_ID", "deepseek-ai/deepseek-vl-7b-chat")
MAX_NEW_TOKENS = int(os.getenv("DEEPSEEK_VL_LEGACY_MAX_NEW_TOKENS", "512"))

_MODEL = None
_PROCESSOR = None
_TOKENIZER = None
_TORCH = None


def _load_model():
    global _MODEL, _PROCESSOR, _TOKENIZER, _TORCH
    if _MODEL is not None:
        return _MODEL, _PROCESSOR, _TOKENIZER, _TORCH

    try:
        import torch
        from transformers import AutoModelForCausalLM
        from deepseek_vl.models import VLChatProcessor
    except ImportError as exc:
        raise ImportError(
            "DeepSeek-VL legacy requires the official DeepSeek-VL package. "
            "Install it with: git clone https://github.com/deepseek-ai/DeepSeek-VL "
            "&& cd DeepSeek-VL && pip install -e ."
        ) from exc

    processor = VLChatProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = model.to(dtype=dtype, device=device).eval()

    _MODEL = model
    _PROCESSOR = processor
    _TOKENIZER = processor.tokenizer
    _TORCH = torch
    return _MODEL, _PROCESSOR, _TOKENIZER, _TORCH


def _extract_answer(content: Optional[str]) -> str:
    if content is None:
        return ""

    try:
        parsed = json.loads(content)
        answer = parsed.get("answer", "")
        if isinstance(answer, list):
            return " ".join(map(str, answer)).strip()
        if isinstance(answer, dict):
            return json.dumps(answer).strip()
        return str(answer or "").strip()
    except Exception:
        return str(content or "").strip()


def _load_pil_images(conversation: List[Dict[str, Any]]) -> List[Image.Image]:
    images = []
    for message in conversation:
        for image_path in message.get("images", []) or []:
            with Image.open(image_path) as image:
                images.append(image.convert("RGB").copy())
    return images


def _legacy_history(session) -> List[Dict[str, Any]]:
    if not hasattr(session, "deepseek_vl_legacy_history"):
        session.deepseek_vl_legacy_history = []
    return session.deepseek_vl_legacy_history


def _question_with_instruction(question: str) -> str:
    return (
        "You are an expert academic tutor designed to answer college-level "
        "textbook questions clearly, accurately, and rigorously. Provide your "
        "answer in a couple of concise sentences. Return your answer in JSON "
        "format using the key 'answer'.\n\n"
        f"Question: {question}"
    )


def evaluate_deepseek_vl_legacy(question, figure_file, figure_dir, session):
    model, processor, tokenizer, torch = _load_model()

    images = []
    prompt = _question_with_instruction(question)
    if figure_file:
        image_path = os.path.join(figure_dir, figure_file)
        if os.path.exists(image_path):
            prompt = f"<image_placeholder>\n{prompt}"
            images.append(image_path)
        else:
            print(f"File not found: {image_path}")

    history = _legacy_history(session)
    conversation = history + [
        {"role": "User", "content": prompt, "images": images},
        {"role": "Assistant", "content": ""},
    ]

    pil_images = _load_pil_images(conversation)
    prepared = processor(
        conversations=conversation,
        images=pil_images,
        force_batchify=True,
    ).to(model.device)

    inputs_embeds = model.prepare_inputs_embeds(**prepared)
    outputs = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=prepared.attention_mask,
        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
    )

    decoded = tokenizer.decode(outputs[0].detach().cpu().tolist(), skip_special_tokens=True)
    answer = _extract_answer(decoded)

    history.append({"role": "User", "content": prompt, "images": images})
    history.append({"role": "Assistant", "content": decoded})

    return answer
