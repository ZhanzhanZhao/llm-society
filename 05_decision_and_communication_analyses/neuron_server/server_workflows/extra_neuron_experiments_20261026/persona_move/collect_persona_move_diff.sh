#!/usr/bin/env bash
# Scheme A (move-diff): keep contrasting pairs, resample same-move settings on the same setting.
#
# Resume: reads OUT_JSONL for the last row with pair_attempt (successful resample),
# then continues from the *next* setting in the 611 same-move queue (settings file order).
# Seed pairs (~389 originally different) have no pair_attempt and are ignored for cursor.
set -euo pipefail

SETTINGS_JSONL="${SETTINGS_JSONL:-data/schelling_settings_1000_50.jsonl}"
SRC_JSONL="${SRC_JSONL:-data/persona_pairs.jsonl}"
OUT_JSONL="${OUT_JSONL:-data/persona_pairs_move_diff.jsonl}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
MAX_PAIR_RETRIES="${MAX_PAIR_RETRIES:-10}"
TEMPERATURE="${TEMPERATURE:-1.0}"
# RETRY_MISSING=1: skip cursor resume; only retry same-move settings not yet in OUT_JSONL
RETRY_MISSING="${RETRY_MISSING:-0}"
LIMIT="${LIMIT:-0}"

# Seed output with pairs that already have different moves (no GPU needed).
if [[ ! -f "${OUT_JSONL}" ]]; then
  echo "[Seed] copying move-diff pairs from ${SRC_JSONL} -> ${OUT_JSONL}"
  python3 - "${SRC_JSONL}" "${OUT_JSONL}" <<'PY'
import json, sys
from collections import defaultdict

src, out = sys.argv[1], sys.argv[2]
groups = defaultdict(dict)
with open(src, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = str(rec.get("pair_id") or rec.get("setting_id") or "")
        persona = rec.get("persona")
        if pid and persona:
            groups[pid][str(persona)] = rec

n = 0
with open(out, "w", encoding="utf-8") as fout:
    for pid, personas in groups.items():
        if "prosocial" not in personas or "egoist" not in personas:
            continue
        if int(personas["prosocial"]["move_to_block"]) == int(personas["egoist"]["move_to_block"]):
            continue
        for rec in (personas["prosocial"], personas["egoist"]):
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
print(f"[Seed] wrote {n} records ({n//2} contrasting pairs)")
PY
fi

resume_extra=()
if [[ "${RETRY_MISSING}" != "1" ]]; then
  resume_extra+=(--resume_from_last_rescued)
else
  echo "[Mode] RETRY_MISSING=1: retry all same-move settings missing from ${OUT_JSONL} (no cursor skip)"
fi

python collect_persona_dataset.py \
  --settings_jsonl "${SETTINGS_JSONL}" \
  --out_jsonl "${OUT_JSONL}" \
  --model_path "${MODEL_PATH}" \
  --limit_settings "${LIMIT}" \
  --max_retries 3 \
  --require_move_diff \
  --max_pair_retries "${MAX_PAIR_RETRIES}" \
  --temperature "${TEMPERATURE}" \
  --resample_same_move_from "${SRC_JSONL}" \
  --resume \
  "${resume_extra[@]}"
