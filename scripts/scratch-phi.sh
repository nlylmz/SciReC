export CUDA_VISIBLE_DEVICES=1
export VLLM_PORT=8005

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Astronomy2e \
  --v visual_questions/Astronomy2e \
  --r relational_questions/Astronomy2e \
  --f figures/Astronomy2e \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1 \
  --resume


CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Behavioral_Neuroscience \
  --v visual_questions/Behavioral_Neuroscience \
  --r relational_questions/Behavioral_Neuroscience \
  --f figures/Behavioral_Neuroscience \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Biology2e \
  --v visual_questions/Biology2e \
  --r relational_questions/Biology2e \
  --f figures/Biology2e \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Calculus_Vol1 \
  --v visual_questions/Calculus_Vol1 \
  --r relational_questions/Calculus_Vol1 \
  --f figures/Calculus_Vol1 \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Calculus_Vol2 \
  --v visual_questions/Calculus_Vol2 \
  --r relational_questions/Calculus_Vol2 \
  --f figures/Calculus_Vol2 \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1


CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Calculus_Vol3 \
  --v visual_questions/Calculus_Vol3 \
  --r relational_questions/Calculus_Vol3 \
  --f figures/Calculus_Vol3 \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Chemistry2e \
  --v visual_questions/Chemistry2e \
  --r relational_questions/Chemistry2e \
  --f figures/Chemistry2e \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Economics3e \
  --v visual_questions/Economics3e \
  --r relational_questions/Economics3e \
  --f figures/Economics3e \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Organic_Chemistry\
  --v visual_questions/Organic_Chemistry\
  --r relational_questions/Organic_Chemistry\
  --f figures/Organic_Chemistry\
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/Psychology2e \
  --v visual_questions/Psychology2e \
  --r relational_questions/Psychology2e \
  --f figures/Psychology2e \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/University_Physics_Vol1 \
  --v visual_questions/University_Physics_Vol1 \
  --r relational_questions/University_Physics_Vol1 \
  --f figures/University_Physics_Vol1 \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1

CUDA_VISIBLE_DEVICES=1 \
EXTRA_VLLM_ARGS="--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.95 --enable-prefix-caching" \
bash run_all_vlm_evals.sh \
  --k knowledge_questions/University_Physics_Vol2 \
  --v visual_questions/University_Physics_Vol2 \
  --r relational_questions/University_Physics_Vol2 \
  --f figures/University_Physics_Vol2 \
  --models "Phi-4-reasoning-vision-15B" \
  --jobs 1