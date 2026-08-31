
# SciReC: Diagnostic Evaluation of Multimodal Multi-Turn Relational Reasoning with Adaptive Interaction

[![Paper](https://img.shields.io/badge/Paper-SciReC-blue)]() 
[![Homepage](https://img.shields.io/badge/Website-SciReC-green)](https://mentalblackboard.github.io/) 
[![Huggingface](https://img.shields.io/badge/Benchmark-SciReC-orange)](https://huggingface.co/datasets/nlylmz/SciReC)

[Nilay Yilmaz](https://www.linkedin.com/in/nilay-yilmaz/) | Naga Sai Abhiram Kusumba | Stella Wenxing Liu | Yezhou Yang 

---
Relational reasoning requires the process of perceptual understanding, comparing, and integrating the underlying relationships between concepts. This ability consists of multiple categories, such as analogical, structural, and cause-effect, each capturing a different aspect of higher-order understanding. To examine the performance of multimodal large language models (MLLM) on these relational inference tasks, we developed SciReC, a model-adaptive multimodal academic dialog benchmark. As the relational reasoning process involves multiple representations and various factors (visual understanding, exhibiting knowledge, and memory recall), we propose DMRA, a deficit-based diagnostic framework that quantifies the contribution of these components to identify the primary cause of unsuccessful cases. Claude 4.6 achieved the best performance on the overall relational score with 73%, followed by GPT 5.4 with 68%. Performance trends indicate that open-source models achieve their lowest scores on spatial relations, while proprietary models struggle more with hierarchical and sequential relations. Across domains, model performance is lowest on Astronomy and highest on Psychology. The results of DMRA reveal that relational reasoning is the primary source of error across all models, followed by memory limitations.

---

## 💡 Highlights  
- 🔥 **Academic context**: Instead of daily-life conversations, SciReC focuses on university-level subject contexts, including physics, biology, and chemistry, shifting dialogue questions from general settings to knowledge-based domains.
- 🔥 **Adaptive multimodal dialogue**: Unlike prior datasets, our benchmark adjusts the conversation flow according to the models’ evaluated output, which determines the context of the questions. Instead of offline conversations, it provides a dynamic structure that allows flexibility in both the number of images and the number of conversational turns.
- 🔥 **Diagnostic error analysis**: Besides evaluating the model’s relational reasoning capability, we also assess the models’ knowledge gap, visual understanding, and memory retention abilities. These evaluation categories support a diagnostic approach by identifying the underlying causes of failures in relational reasoning tasks. 
---

## Example Relational Reasoning Question
<img src="https://github.com/user-attachments/assets/ec0fb5d2-509f-4c05-93fd-c4a1a5e8863e" width="700" />

## Results

<img src="https://github.com/user-attachments/assets/fd11dbf2-f26f-4bb2-afea-907fb23b598e" width="700" />


## 🔧 Usage 

This repo evaluates multimodal models on multi-turn textbook figure/relation
questions. The evaluated model answers each question, and `scoring.py` judges
the answer against the ground truth.

The dialogue inside one chapter/file is intentionally sequential because it
uses chat history, seen images, memory questions, validation questions, and
relation-specific grounding. For speed, use parallelism across independent JSON
files/chapters.

### Benchmark

The SciReC dataset is hosted on HuggingFace. You can access the benchmark data using the following codes.

```python
from datasets import load_dataset

visual = load_dataset("nlylmz/SciReC", "visual", split="train")
knowledge = load_dataset("nlylmz/SciReC", "knowledge", split="train")
relational = load_dataset("nlylmz/SciReC", "relational", split="train")
memory = load_dataset("nlylmz/SciReC", "memory", split="train")
memory_validation = load_dataset("nlylmz/SciReC", "memory_validation", split="train")
```


## Files
- `find_relations.py`: Extract relations from the textbook, create relational, memory, and memory validation questions
- `generate_visual_QA.py`: Create vision-based questions from the textbook.
- `create_knowledge_QA.py`: Create knowledge questions from the textbook.
- `generate_dynamic_dialogue.py`: Core sequential evaluation driver.
- `DMRA_cause_analysis.py`: Generates a console report summarizing model performance.
- `evaluate_local_vlm.py`: OpenAI-compatible local VLM client used with vLLM.
- `run_all_vlm_evals.sh`: Starts one vLLM server per model and runs evaluation.
- `run_parallel_dynamic_dialogue.py`: Parallelizes across independent JSON trios.
- `.env.example`: Environment template.
- `DEEPSEEK_VL_LEGACY_SETUP.md`: Setup notes for old non-vLLM DeepSeek-VL.

## Input Layout

The evaluator expects three JSON sources. Each source can be either a single
JSON file or a directory of JSON files:

- Knowledge questions: `--k`
- Visual questions: `--v`
- Relation questions: `--r`

For directory runs, all three arguments must be directories and files are
matched by stem:

```text
knowledge/knowledge_textbook_folder
visual/visual_textbook_folder
relation/relation_textbook_folder
```

Figures are read from `--f`, defaulting to `figures`.

## Environment

Create a local env file:

```bash
cp .env.example .env
```

Useful defaults for one A100 80GB:

```bash
EXTRA_VLLM_ARGS="--gpu-memory-utilization 0.9 --dtype bfloat16"
RUNNER_JOBS="1"
```

Use `RUNNER_JOBS="2"` after a baseline run if vLLM and the scorer are stable.

The runner automatically loads `.env`. You can override it with:

```bash
./run_all_vlm_evals.sh ... --env-file path/to/env
```

Or disable env loading:

```bash
./run_all_vlm_evals.sh ... --no-env-file
```

## Supported Models

List model aliases:

```bash
python3 generate_dynamic_dialogue.py --list-models
```

Default vLLM-backed models in `run_all_vlm_evals.sh`:

```text
Qwen3.5-9B
Qwen2.5-VL-7B
Qwen2.5-VL-32B            reasoning-strengthened
InternVL3
InternVL3.5-14B           reasoning-oriented
DeepSeek-VL2-Tiny
DeepSeek-VL2-Small          MoE, 16.1B total / 2.8B active
Llama 4
Gemma3-27B
Gemma4-26B-A4B            MoE, ~4B active
Mistral 3
LLaVA
Molmo2-8B
MiniCPM-V-4.5             reasoning-oriented
GLM-4.1V-9B-Thinking      reasoning model
Phi-4-reasoning-vision-15B reasoning model
```

The older `deepseek-ai/deepseek-vl-7b-chat` path is not vLLM-backed here. Use
`--include-legacy-deepseek` only after following `DEEPSEEK_VL_LEGACY_SETUP.md`.

## Run All vLLM Models

```bash
./run_all_vlm_evals.sh \
  --k path/to/knowledge_dir \
  --v path/to/visual_dir \
  --r path/to/relation_dir \
  --f path/to/figures \
  --outdir model_answers
```

This script starts a vLLM server for one model, waits for it to become ready,
runs evaluation, stops the server, and then moves to the next model.

## Run Selected Models

```bash
./run_all_vlm_evals.sh \
  --k path/to/knowledge_dir \
  --v path/to/visual_dir \
  --r path/to/relation_dir \
  --f path/to/figures \
  --models "InternVL3,DeepSeek-VL2-Tiny,LLaVA"
```
Example run: 
```bash
./run_all_vlm_evals.sh \
  --k knowledge_questions/Organic_Chemistry \
  --v visual_questions/Organic_Chemistry \
  --r relational_questions/Organic_Chemistry \
  --f figures/Organic_Chemistry \
  --models InternVL3
```

You can also set the same subset in `.env`:

```bash
MODELS="InternVL3,DeepSeek-VL2-Tiny,LLaVA"
```

## Parallel File-Level Evaluation

To process multiple independent JSON trios concurrently for each model:

```bash
./run_all_vlm_evals.sh \
  --k path/to/knowledge_dir \
  --v path/to/visual_dir \
  --r path/to/relation_dir \
  --f path/to/figures \
  --models "InternVL3" \
  --jobs 2
```

For one A100 80GB, start with `--jobs 1` or `--jobs 2`. Try `--jobs 4` only if
GPU utilization is low and the scorer is not rate-limiting.

You can also run the parallel driver directly against an already-running vLLM
server:

```bash
LOCAL_VLM_BASE_URL="http://127.0.0.1:8000/v1" \
python3 run_parallel_dynamic_dialogue.py \
  --k path/to/knowledge_dir \
  --v path/to/visual_dir \
  --r path/to/relation_dir \
  --f path/to/figures \
  --model InternVL3 \
  --outdir model_answers \
  --jobs 2
```

## Single Model / Files Or Directories

If you already have a vLLM server running:

```bash
LOCAL_VLM_BASE_URL="http://127.0.0.1:8000/v1" \
python3 generate_dynamic_dialogue.py \
  --k path/to/knowledge.json \
  --v path/to/visual.json \
  --r path/to/relation.json \
  --f path/to/figures \
  --model InternVL3 \
  --outdir model_answers
```

The same command also accepts directories. In that mode, relation JSON files
drive the run, and matching knowledge/visual files are found by filename stem:

```bash
LOCAL_VLM_BASE_URL="http://127.0.0.1:8000/v1" \
python3 generate_dynamic_dialogue.py \
  --k path/to/knowledge_dir \
  --v path/to/visual_dir \
  --r path/to/relation_dir \
  --f path/to/figures \
  --model InternVL3 \
  --outdir model_answers
```

## Outputs

Results are separated by model:

```text
model_answers/
  InternVL3/
    chapter_01_transcript_InternVL3.json
    chapter_01_relation_scores_InternVL3.json
    vllm_logs/
  LLaVA/
    chapter_01_transcript_LLaVA.json
    chapter_01_relation_scores_LLaVA.json
    vllm_logs/
```

Transcript files contain every asked question, model answer, ground truth,
score, and justification. Relation score files summarize relation-level scores
and fallback grounding/memory scores.

## Scoring

`scoring.py` currently uses Claude via Bedrock-style configuration inside the
file. Make sure the scoring credentials/model configuration are valid before
starting long runs. If scoring is slow or rate-limited, increasing `--jobs` may
not improve total runtime.

## Troubleshooting

- If vLLM fails to start, inspect `model_answers/<model>/vllm_logs/*.log`.
- If outputs are missing for a chapter, check whether knowledge/visual/relation
  JSON filenames have matching stems.
- If runs are slow, first confirm whether vLLM generation or scoring is the
  bottleneck.
- If using raw served model IDs with `/`, output folders are sanitized, e.g.
  `OpenGVLab/InternVL3-9B` becomes `OpenGVLab_InternVL3-9B`.


##  Analysis Results

Running `DMRA_cause_analysis.py` generates a console report showing:

- Overall accuracy.
- Performance by relation type.
- Performance by textbook domain.
- Primary and secondary error causes.
- The number of missing or unanswered predictions.

The report provides a quick overview of model performance and common sources of errors.

## 🖋️ Citation  

```
@misc{yilmaz2026scirecdiagnosticevaluationmultimodal,
      title={SciReC: Diagnostic Evaluation of Multimodal, Multi-Turn Relational Reasoning with Adaptive Interaction}, 
      author={Nilay Yilmaz and Naga Sai Abhiram Kusumba and Stella Wenxing Liu and Yezhou Yang},
      year={2026},
      eprint={2608.27461},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.27461}, 
}
```
