# DeepSeek-VL Legacy Setup

The original `deepseek-ai/deepseek-vl-7b-chat` checkpoint is multimodal, but it
is not the DeepSeek family listed in vLLM's current supported multimodal table.
Use `DeepSeek-VL2-Tiny` for the vLLM/OpenAI-compatible path.

Use this legacy setup only when you specifically want the older
`deepseek-ai/deepseek-vl-7b-chat` model.

## Install

```bash
git clone https://github.com/deepseek-ai/DeepSeek-VL
cd DeepSeek-VL
pip install -e .
```

The evaluation script also needs `torch`, `transformers`, `Pillow`, and the rest
of this repository's normal dependencies.

## Run

From this repository:

```bash
python3 generate_dynamic_dialogue.py \
  --k path/to/knowledge.json \
  --v path/to/visual.json \
  --r path/to/relation.json \
  --f path/to/figures \
  --model DeepSeek-VL-7B-Legacy
```

Aliases routed to this legacy path:

```text
DeepSeek-VL
DeepSeek-VL-7B
DeepSeek-VL-7B-Legacy
```

To override the checkpoint:

```bash
DEEPSEEK_VL_LEGACY_MODEL_ID=deepseek-ai/deepseek-vl-7b-chat \
python3 generate_dynamic_dialogue.py ...
```

## vLLM-Compatible DeepSeek

For vLLM/OpenAI-compatible serving, use:

```text
DeepSeek-VL2
DeepSeek-VL2-Tiny
```

These route to:

```text
deepseek-ai/deepseek-vl2-tiny
```

Example vLLM server command:

```bash
vllm serve deepseek-ai/deepseek-vl2-tiny \
  --trust-remote-code \
  --hf-overrides '{"architectures":["DeepseekVLV2ForCausalLM"]}'
```
