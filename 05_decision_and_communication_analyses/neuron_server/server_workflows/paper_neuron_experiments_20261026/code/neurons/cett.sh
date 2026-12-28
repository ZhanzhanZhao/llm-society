python extract_cett.py \
  --jsonl_in /root/neurons/data/regen_with_prompt_qwen3.jsonl \
  --out_dir /workspace/data/cett_tokens_qwen3 \
  --model_path /workspace/data/models/Qwen3-8B \
  --device auto \
  --layers all \
  --dtype fp16 \
  --print_every 10
