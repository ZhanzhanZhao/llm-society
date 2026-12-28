python reconstruct_and_regen.py \
  --in_jsonl ./data/qwen3_8b_altruism.jsonl \
  --out_jsonl ./data/regen_with_prompt_qwen3.jsonl \
  --model_path /workspace/data/models/Qwen3-8B \
  --limit 2000 \
  --max_batches 30
