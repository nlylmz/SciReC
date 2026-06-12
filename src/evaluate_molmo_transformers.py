import json
import os
from typing import Any, Dict, List, Optional

from PIL import Image

from src.evaluate_local_vlm import extract_answer


MODEL_ID = os.getenv("MOLMO_MODEL_ID", "allenai/Molmo2-8B")
MAX_NEW_TOKENS = int(
    os.getenv(
        "MOLMO_TRANSFORMERS_MAX_NEW_TOKENS",
        os.getenv("LOCAL_VLM_MAX_TOKENS", "512"),
    )
)

_MODEL = None
_PROCESSOR = None
_TORCH = None


def _load_model():
    global _MODEL, _PROCESSOR, _TORCH
    if _MODEL is not None:
        return _MODEL, _PROCESSOR, _TORCH

    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Molmo Transformers inference requires torch and transformers. "
            "Install the Molmo extras with something like: "
            "pip install 'transformers>=4.57.1' torch pillow einops torchvision accelerate decord2 molmo_utils"
        ) from exc

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        padding_side="left",
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=os.getenv("MOLMO_TRANSFORMERS_DTYPE", "auto"),
        device_map=os.getenv("MOLMO_TRANSFORMERS_DEVICE_MAP", "auto"),
    ).eval()

    _MODEL = model
    _PROCESSOR = processor
    _TORCH = torch
    return _MODEL, _PROCESSOR, _TORCH


def _load_image(image_path: str) -> Image.Image:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        max_side = int(os.getenv("LOCAL_VLM_IMAGE_MAX_SIDE", "0") or "0")
        if max_side > 0:
            image.thumbnail((max_side, max_side))
        return image.copy()


def _history(session) -> List[Dict[str, Any]]:
    if not hasattr(session, "molmo_transformers_messages"):
        session.molmo_transformers_messages = []
    return session.molmo_transformers_messages


def _instruction_text() -> str:
    return (
        "You are an expert academic tutor designed to answer college-level "
        "textbook questions clearly, accurately, and rigorously. Provide your "
        "answer in a couple of concise sentences. Return your answer in JSON "
        "format using the key 'answer'."
    )


def _user_content(question: str, image: Optional[Image.Image], include_instruction: bool) -> List[Dict[str, Any]]:
    text = str(question or "")
    if include_instruction:
        text = f"{_instruction_text()}\n\nQuestion: {text}"

    content: List[Dict[str, Any]] = [dict(type="text", text=text)]
    if image is not None:
        content.append(dict(type="image", image=image))
    return content


def _assistant_content(answer: str) -> List[Dict[str, Any]]:
    return [dict(type="text", text=str(answer or ""))]


def _model_device(model):
    return getattr(model, "device", None) or next(model.parameters()).device


def _move_inputs_to_device(inputs: Dict[str, Any], device):
    moved = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def evaluate_molmo_transformers(question, figure_file, figure_dir, session):
    model, processor, torch = _load_model()

    image = None
    image_key = None
    if figure_file:
        image_path = os.path.join(figure_dir, figure_file)
        if os.path.exists(image_path):
            image = _load_image(image_path)
            image_key = image_path
        else:
            print(f"File not found: {image_path}")

    history = _history(session)
    include_instruction = not history
    request_messages = history + [
        {
            "role": "user",
            "content": _user_content(question, image, include_instruction),
        }
    ]

    inputs = processor.apply_chat_template(
        request_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = _move_inputs_to_device(inputs, _model_device(model))

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].size(1)
    generated_tokens = generated_ids[0, prompt_len:]
    decoded = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)

    history_image = None
    if image is not None and image_key and image_key not in session.seen_images:
        history_image = image
        session.seen_images.add(image_key)

    history.append(
        {
            "role": "user",
            "content": _user_content(question, history_image, include_instruction),
        }
    )
    history.append({"role": "assistant", "content": _assistant_content(decoded)})

    return extract_answer(decoded)
