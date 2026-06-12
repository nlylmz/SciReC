export ANTHROPIC_API_KEY="<API_KEY>"

CUDA_VISIBLE_DEVICES=0 \
VLLM_PORT=8000 \
EXTRA_VLLM_ARGS="--dtype bfloat16 --gpu-memory-utilization 0.85 --max-num-batched-tokens 65536 --max-model-len 32768 --max-num-seqs 1" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Astronomy2e \
  --v visual_questions/Astronomy2e \
  --r relational_questions/Astronomy2e \
  --f figures/Astronomy2e \
  --models "Molmo2-8B" \
  --jobs 1