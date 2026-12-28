python preprocess_thinking.py \
  --in_dir /workspace/data/cett_tokens_qwen3 \
  --jsonl_in data/regen_with_prompt_with_altruism.jsonl \
  --out_pt /workspace/data/dataset_thinking_qwen3.pt \
  --model_path /workspace/data/models/Qwen3-8B \
  --dtype fp16 \
  --use_memmap
