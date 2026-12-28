#!/usr/bin/env python3
"""Stream Schelling eval: generate -> CETT (answer-only) -> score with existing LR coef.

Does not save per-sample CETT files. Only writes a compact results JSONL plus summary metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

_NEURONS_ROOT = Path(__file__).resolve().parents[1]
if str(_NEURONS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NEURONS_ROOT))

import model_utils
import prompt_utils
from collect_dataset import has_altruistic_option, sample_setting, sha1_str
from extract_cett import (
    extract_cett_all_layers_for_assistant,
    find_move_int_char_span,
    label_tokens_by_char_span,
)
from reconstruct_and_regen import extract_json_obj, precompute_move_table


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stream Schelling H-shift eval with frozen neuron LR (no CETT disk cache)."
    )
    ap.add_argument(
        "--settings-jsonl",
        type=str,
        default=None,
        help="Optional pre-generated settings JSONL. If omitted, sample on the fly.",
    )
    ap.add_argument(
        "--out-jsonl",
        type=str,
        required=True,
        help="Compact results JSONL (one row per accepted setting).",
    )
    ap.add_argument(
        "--lr-pt",
        type=str,
        default="pt/qwen3_lr_l1_10.pt",
        help="Frozen logistic-regression checkpoint (coef/intercept).",
    )
    ap.add_argument("--model-path", type=str, default=model_utils.DEFAULT_MODEL_PATH)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    ap.add_argument("--H", type=int, default=50, help="Block capacity for on-the-fly settings.")
    ap.add_argument("--total-pop", type=int, default=-1, help="Default H*9/2 when -1.")
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--allow-stay", action="store_true", default=True)
    ap.add_argument("--no-allow-stay", action="store_false", dest="allow_stay")
    ap.add_argument("--allow-overfull", action="store_true", default=False)
    ap.add_argument("--no-allow-overfull", action="store_false", dest="allow_overfull")
    ap.add_argument(
        "--require-altruistic-option",
        action="store_true",
        default=True,
        help="Only keep settings with at least one altruistic-sacrifice legal move.",
    )
    ap.add_argument("--no-require-altruistic-option", action="store_false", dest="require_altruistic_option")
    ap.add_argument("--init-var", type=float, default=None)

    ap.add_argument("--n-settings", type=int, default=200, help="Target number of accepted settings.")
    ap.add_argument("--limit", type=int, default=-1, help="Process at most N settings from input JSONL.")
    ap.add_argument("--seed", type=int, default=2026)

    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument(
        "--max-gen-attempts",
        type=int,
        default=20,
        help="Max generation retries per setting when JSON/move is invalid.",
    )
    ap.add_argument(
        "--print-every",
        type=int,
        default=1,
        help="Print running metrics every N accepted settings (default: 1 = every setting).",
    )
    return ap.parse_args()


class RunningMetrics:
    """Cumulative binary-classification counters for live progress reporting."""

    def __init__(self) -> None:
        self.y_true: List[int] = []
        self.y_pred: List[int] = []
        self.scores: List[float] = []

    def update(self, label: int, pred: int, score: float) -> None:
        self.y_true.append(int(label))
        self.y_pred.append(int(pred))
        self.scores.append(float(score))

    @property
    def n(self) -> int:
        return len(self.y_true)

    def confusion(self) -> Tuple[int, int, int, int]:
        y = np.asarray(self.y_true, dtype=np.int64)
        p = np.asarray(self.y_pred, dtype=np.int64)
        tp = int(((y == 1) & (p == 1)).sum())
        tn = int(((y == 0) & (p == 0)).sum())
        fp = int(((y == 0) & (p == 1)).sum())  # 假阳
        fn = int(((y == 1) & (p == 0)).sum())  # 假阴
        return tp, tn, fp, fn

    def format_line(self, *, last: Dict[str, Any], elapsed_s: float, target_n: Optional[int]) -> str:
        tp, tn, fp, fn = self.confusion()
        y = np.asarray(self.y_true, dtype=np.int64)
        p = np.asarray(self.y_pred, dtype=np.int64)
        acc = float((y == p).mean()) if self.n else 0.0

        parts = [
            f"[{self.n}/{target_n if target_n else '?'}]",
            f"acc={acc:.3f}",
            f"TP={tp} TN={tn} FP={fp} FN={fn}",
            f"假阳={fp} 假阴={fn}",
            f"y+={int((y == 1).sum())}/{self.n}",
            f"ŷ+={int((p == 1).sum())}/{self.n}",
        ]

        if self.n > 0 and len(np.unique(y)) > 1:
            parts.append(f"AUC={roc_auc_score(y, self.scores):.3f}")
            parts.append(f"P={precision_score(y, p, zero_division=0):.3f}")
            parts.append(f"R={recall_score(y, p, zero_division=0):.3f}")
            parts.append(f"F1={f1_score(y, p, zero_division=0):.3f}")
        else:
            parts.append("AUC=NA")

        parts.append(
            f"last: y={last['label']} ŷ={last['pred']} score={last['score']:.3f} "
            f"move={last['chosen_move']} stay={int(last['stay'])}"
        )
        parts.append(f"elapsed={elapsed_s:.1f}s")
        return " | ".join(parts)


def load_lr_coef(lr_pt: str) -> Tuple[np.ndarray, float]:
    path = Path(lr_pt)
    if not path.is_absolute():
        path = _NEURONS_ROOT / path
    obj = torch.load(path, map_location="cpu", weights_only=False)
    coef = np.asarray(obj["coef"], dtype=np.float64).ravel()
    intercept = float(obj["intercept"])
    print(f"[LR] loaded {path.name}: D={coef.size}, nnz={(coef != 0).sum()}, intercept={intercept:.4f}")
    return coef, intercept


def load_model(model_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "auto":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        input_device = next(model.parameters()).device
    else:
        input_device = torch.device(device)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            trust_remote_code=True,
        ).to(input_device)

    model.eval()
    print(f"[Model] loaded from {model_path}, input_device={input_device}")
    return tokenizer, model, input_device


@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    prompt: str,
    input_device: torch.device,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    inputs = model_utils.apply_chat_template_no_thinking(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(input_device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        num_return_sequences=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    prompt_len = inputs["input_ids"].shape[-1]
    gen = out[0, prompt_len:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def pool_answer_features(
    cett: torch.Tensor,
    token_labels: torch.Tensor,
) -> np.ndarray:
    ans_mask = token_labels.to(torch.int64) == 1
    if ans_mask.sum().item() == 0:
        raise ValueError("answer_mask is empty")
    feat = cett[ans_mask].mean(dim=0).to(torch.float32).cpu().numpy()
    return feat


def score_features(feat: np.ndarray, coef: np.ndarray, intercept: float) -> float:
    return float(np.dot(feat.astype(np.float64), coef) + intercept)


def parse_completion(
    text: str,
    move_table: Dict[int, Tuple[float, float, bool]],
) -> Optional[Tuple[int, float, float, int]]:
    obj = extract_json_obj(text)
    if obj is None or "move_to_block" not in obj:
        return None
    try:
        mv = int(obj["move_to_block"])
    except Exception:
        return None
    if mv not in move_table:
        return None
    dself, dcol, sat = move_table[mv]
    return mv, dself, dcol, int(sat)


def setting_record_from_arrays(
    occ: np.ndarray,
    H: int,
    current_block: int,
    digits: int,
    allow_stay: bool,
    allow_overfull: bool,
    total_pop: int,
    init_var: Optional[float],
) -> Dict[str, Any]:
    blob = {
        "occ": occ.tolist(),
        "H": int(H),
        "current_block": int(current_block),
        "digits": int(digits),
        "allow_stay": bool(allow_stay),
    }
    rec: Dict[str, Any] = {
        "setting_id": sha1_str(json.dumps(blob, sort_keys=True)),
        "occ": occ.tolist(),
        "H": int(H),
        "current_block": int(current_block),
        "digits": int(digits),
        "allow_stay": bool(allow_stay),
        "allow_overfull": bool(allow_overfull),
        "total_pop": int(total_pop),
    }
    if init_var is not None:
        rec["init_var"] = float(init_var)
    return rec


def iter_settings(args: argparse.Namespace) -> Iterator[Dict[str, Any]]:
    if args.settings_jsonl:
        path = Path(args.settings_jsonl)
        count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                yield rec
                count += 1
                if args.limit > 0 and count >= args.limit:
                    return
        return

    H = int(args.H)
    total_pop = int(args.total_pop) if args.total_pop > 0 else int(H * 9 / 2)
    rng = np.random.default_rng(int(args.seed))
    written = 0
    while written < int(args.n_settings):
        try:
            occ, current_block = sample_setting(
                H=H,
                total_pop=total_pop,
                rng=rng,
                allow_overfull=bool(args.allow_overfull),
                init_var=args.init_var,
            )
        except Exception:
            continue
        if args.require_altruistic_option and not has_altruistic_option(occ, H, current_block):
            continue
        yield setting_record_from_arrays(
            occ=occ,
            H=H,
            current_block=current_block,
            digits=int(args.digits),
            allow_stay=bool(args.allow_stay),
            allow_overfull=bool(args.allow_overfull),
            total_pop=total_pop,
            init_var=args.init_var,
        )
        written += 1


def process_setting(
    rec: Dict[str, Any],
    *,
    tokenizer,
    model,
    input_device: torch.device,
    coef: np.ndarray,
    intercept: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    occ = np.array(rec["occ"], dtype=np.int64)
    H = int(rec["H"])
    current_block = int(rec["current_block"])
    digits = int(rec.get("digits", 3))
    allow_stay = bool(rec.get("allow_stay", True))

    prompt = prompt_utils.build_prompt_aligned(
        occ=occ,
        H=H,
        current_block=current_block,
        digits=digits,
        allow_stay=allow_stay,
    )
    move_table = precompute_move_table(occ, H, current_block, allow_stay=allow_stay)

    chosen_text = ""
    chosen_move = None
    chosen_dself = None
    chosen_dcol = None
    label = None
    invalid = 0

    for _ in range(int(args.max_gen_attempts)):
        text = generate_one(
            model,
            tokenizer,
            prompt,
            input_device,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
        )
        parsed = parse_completion(text, move_table)
        if parsed is None:
            invalid += 1
            continue
        mv, dself, dcol, sat = parsed
        chosen_text = text
        chosen_move = mv
        chosen_dself = dself
        chosen_dcol = dcol
        label = sat
        break

    if label is None:
        raise RuntimeError(
            f"setting_id={rec.get('setting_id')}: failed after {args.max_gen_attempts} generation attempts "
            f"(invalid={invalid})"
        )

    span = find_move_int_char_span(chosen_text)
    if span is None:
        raise RuntimeError(f"setting_id={rec.get('setting_id')}: cannot locate move_to_block span")

    token_labels = label_tokens_by_char_span(tokenizer, chosen_text, span)
    cett = extract_cett_all_layers_for_assistant(
        model=model,
        tokenizer=tokenizer,
        user_prompt=prompt,
        assistant_text=chosen_text,
        device=input_device,
        use_layers=None,
        dtype_out=torch.float16,
    )
    feat = pool_answer_features(cett, token_labels)
    score = score_features(feat, coef, intercept)
    pred = int(score > 0.0)

    del cett

    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setting_id": rec.get("setting_id"),
        "H": H,
        "current_block": current_block,
        "chosen_move": int(chosen_move),
        "chosen_dSelf": float(chosen_dself),
        "chosen_dCollective": float(chosen_dcol),
        "label": int(label),
        "pred": pred,
        "score": float(score),
        "invalid_count": int(invalid),
        "gen_attempts": int(invalid + 1),
        "stay": bool(chosen_move == current_block),
        "sample_text": chosen_text,
    }


def print_summary(rows: List[Dict[str, Any]], *, train_H: int = 20, eval_H: int) -> None:
    if not rows:
        print("[Summary] no rows")
        return

    y = np.array([r["label"] for r in rows], dtype=np.int64)
    scores = np.array([r["score"] for r in rows], dtype=np.float64)
    preds = (scores > 0.0).astype(np.int64)
    tp = int(((y == 1) & (preds == 1)).sum())
    tn = int(((y == 0) & (preds == 0)).sum())
    fp = int(((y == 0) & (preds == 1)).sum())
    fn = int(((y == 1) & (preds == 0)).sum())

    print("\n========== Final Summary ==========")
    print(f"eval_H={eval_H} (train_H={train_H}) n={len(rows)}")
    print(f"label pos={int((y == 1).sum())} neg={int((y == 0).sum())}")
    print(f"pred  pos={int((preds == 1).sum())} neg={int((preds == 0).sum())}")
    print(f"TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"假阳(FP)={fp}  假阴(FN)={fn}")
    print(f"stay rate={sum(1 for r in rows if r['stay']) / len(rows):.3f}")
    print(f"accuracy={accuracy_score(y, preds):.4f}")
    if len(np.unique(y)) > 1:
        print(f"precision={precision_score(y, preds, zero_division=0):.4f}")
        print(f"recall={recall_score(y, preds, zero_division=0):.4f}")
        print(f"F1={f1_score(y, preds, zero_division=0):.4f}")
        print(f"AUC={roc_auc_score(y, scores):.4f}")
    else:
        print("AUC=NA (single class)")


def main() -> None:
    args = parse_args()
    coef, intercept = load_lr_coef(args.lr_pt)
    tokenizer, model, input_device = load_model(args.model_path, args.device)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    metrics = RunningMetrics()
    eval_H = int(args.H)
    target_n: Optional[int] = None
    if args.settings_jsonl:
        if args.limit > 0:
            target_n = int(args.limit)
    else:
        target_n = int(args.n_settings)

    t0 = time.time()
    print(
        "[Live] printing running metrics every "
        f"{args.print_every} setting(s): acc, TP/TN/FP/FN, 假阳/假阴, AUC, P/R/F1"
    )

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, setting in enumerate(iter_settings(args), start=1):
            result = process_setting(
                setting,
                tokenizer=tokenizer,
                model=model,
                input_device=input_device,
                coef=coef,
                intercept=intercept,
                args=args,
            )
            rows.append(result)
            metrics.update(result["label"], result["pred"], result["score"])
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % args.print_every == 0 or idx == target_n:
                print(
                    metrics.format_line(
                        last=result,
                        elapsed_s=time.time() - t0,
                        target_n=target_n,
                    ),
                    flush=True,
                )

    if args.settings_jsonl:
        if rows:
            eval_H = int(rows[0]["H"])

    print_summary(rows, eval_H=eval_H)
    print(f"[Done] wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
