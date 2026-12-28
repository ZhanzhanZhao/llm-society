from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import prompt_utils
import model_utils
from collect_dataset import extract_json_obj, precompute_move_table


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Intervene by scaling relevant neurons (from lr_l1_*.pt) during Schelling prompting, then measure altruistic action ratio."
    )
    ap.add_argument("--settings_jsonl", type=str, required=True, help="JSONL produced by schelling_generate_settings.py.")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path.")

    ap.add_argument("--lr_pt", type=str, default="pt/lr_l1_10.pt", help="Path to checkpoint containing coef/intercept.")

    ap.add_argument(
        "--model_path",
        type=str,
        default=model_utils.DEFAULT_MODEL_PATH,
        help="HF model path.",
    )

    ap.add_argument(
        "--alphas",
        type=str,
        default="0,0.5,1,1.5,2,2.5,3",
        help='Comma-separated alphas. Default: "0,0.5,1,1.5,2,2.5,3".',
    )
    ap.add_argument("--nz_threshold", type=float, default=0.0, help="Treat abs(coef) <= threshold as zero.")
    ap.add_argument(
        "--coef_sign_aware",
        action="store_true",
        default=False,
        help="Scale positive-coef neurons by alpha and negative-coef neurons by 1/alpha (alpha=0 suppresses both).",
    )

    # Generation params (aiming to match run_collect.sh defaults)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--use_cache", action="store_true", default=True, help="Use KV cache (faster).")
    ap.add_argument("--no_use_cache", action="store_false", dest="use_cache", help="Disable KV cache.")

    ap.add_argument("--base_seed", type=int, default=1234, help="Seed base for per-setting determinism.")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device mode for loading model.")
    ap.add_argument(
        "--n_samples",
        type=int,
        default=1,
        help="Number of independent generations per (alpha, setting). Stats count each draw separately.",
    )

    ap.add_argument(
        "--target_valid_per_setting",
        type=int,
        default=None,
        help=(
            "If set, keep generating for each (alpha, setting) until getting this many `status=valid` "
            "rows, retrying discards. Default: use --n_samples (no retries)."
        ),
    )
    ap.add_argument(
        "--max_total_draws_per_setting",
        type=int,
        default=None,
        help=(
            "When --target_valid_per_setting is set, cap total draw attempts per (alpha, setting) to avoid "
            "infinite loops. Default: target_valid_per_setting * 5."
        ),
    )

    # Output granularity
    ap.add_argument("--save_invalid_samples", action="store_true", default=False, help="Save per-sample invalid reasons (JSONL next to CSV).")
    ap.add_argument(
        "--max_settings",
        type=int,
        default=None,
        help="If set, only use the first N lines from settings JSONL (for smoke / debug).",
    )
    ap.add_argument(
        "--invalid_completion_max_chars",
        type=int,
        default=4000,
        help="When writing invalid JSONL, truncate completion text to this many chars (0 = no truncate).",
    )
    ap.add_argument(
        "--save_all_answers",
        action="store_true",
        default=False,
        help="Append one JSONL record per (alpha, setting, sample_id) with full completion + parse/outcome (streaming; low RAM).",
    )
    ap.add_argument(
        "--answers_jsonl",
        type=str,
        default=None,
        help="Path for --save_all_answers (default: <out_csv stem>_answers.jsonl).",
    )
    ap.add_argument(
        "--resume_answers_jsonl",
        type=str,
        default=None,
        help=(
            "Resume by reading an existing answers JSONL. "
            "The script will only sample additional rows for each (alpha, setting_id) until "
            "`status=valid` reaches --target_valid_per_setting. "
            "Existing rows are copied into the new answers file."
        ),
    )
    ap.add_argument(
        "--save_prompt_in_answers",
        action="store_true",
        default=False,
        help="Also store full user prompt per row (much larger on disk).",
    )
    ap.add_argument(
        "--answers_completion_max_chars",
        type=int,
        default=0,
        help="If >0, truncate stored completion in answers JSONL to this length (0 = keep full text).",
    )

    ap.add_argument(
        "--round_robin",
        action="store_true",
        default=False,
        help=(
            "Interleave alphas in rounds: each round runs --settings_per_round settings for "
            "every alpha before advancing. CSV is refreshed after each round for quick comparison."
        ),
    )
    ap.add_argument(
        "--settings_per_round",
        type=int,
        default=40,
        help="Settings per alpha per round when --round_robin is set (default: 40).",
    )
    ap.add_argument(
        "--max_rounds",
        type=int,
        default=None,
        help=(
            "Stop after this many rounds in --round_robin mode (default: until all settings done)."
        ),
    )

    return ap.parse_args()


def load_lr_coef(lr_pt: str) -> Tuple[np.ndarray, float]:
    ckpt = torch.load(lr_pt, map_location="cpu")
    coef = ckpt["coef"].detach().cpu().numpy().reshape(-1).astype(np.float32)
    b = float(ckpt["intercept"].detach().cpu().numpy().reshape(-1)[0])
    return coef, b


def parse_alphas(alphas_str: str) -> List[float]:
    parts = [p.strip() for p in alphas_str.split(",") if p.strip()]
    return [float(x) for x in parts]


def load_settings(settings_jsonl: str, max_settings: Optional[int] = None) -> List[Dict[str, Any]]:
    settings: List[Dict[str, Any]] = []
    with open(settings_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            settings.append(rec)
            if max_settings is not None and len(settings) >= max_settings:
                break
    if not settings:
        raise RuntimeError(f"No settings loaded from {settings_jsonl}")
    return settings


def _maybe_truncate_completion(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


# After strict JSON parse fails, recover common model typos e.g. "move_to_block": 4"  (extra quote after int).
_MOVE_BLOCK_RE = re.compile(
    r'"move_to_block"\s*:\s*(?:"(-?\d+)"|(-?\d+))',
    re.IGNORECASE,
)


def extract_move_from_completion(tokenizer, text: str) -> Optional[int]:
    del tokenizer  # kept for call-site compatibility
    obj = extract_json_obj(text)
    if obj is not None and "move_to_block" in obj:
        try:
            v = obj["move_to_block"]
            if isinstance(v, bool):
                return None
            return int(v)
        except Exception:
            pass
    m = _MOVE_BLOCK_RE.search(text)
    if m is None:
        return None
    num = m.group(1) if m.group(1) is not None else m.group(2)
    try:
        return int(num)
    except Exception:
        return None


def build_relevant_neuron_mapping(
    model: AutoModelForCausalLM,
    lr_pt: str,
    nz_threshold: float,
) -> Dict[int, List[int]]:
    """
    Map coefficient dimension index i to (layer_id, neuron_id).
    Assumes coef is ordered as: layer-major, then neuron-major, i = layer_id * d_ff + neuron_id.
    Returns all |coef| > threshold neurons (unsigned; for legacy uniform-alpha hooks).
    """
    by_layer_pos, by_layer_neg = build_signed_neuron_mapping(
        model=model, lr_pt=lr_pt, nz_threshold=nz_threshold
    )
    merged: Dict[int, List[int]] = defaultdict(list)
    for lid in set(by_layer_pos) | set(by_layer_neg):
        merged[lid] = sorted(set(by_layer_pos.get(lid, []) + by_layer_neg.get(lid, [])))
    return dict(merged)


def build_signed_neuron_mapping(
    model: AutoModelForCausalLM,
    lr_pt: str,
    nz_threshold: float,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Split non-zero coef neurons into positive (pro-class) and negative (anti-class) per layer."""
    coef, _ = load_lr_coef(lr_pt)
    n_layers = len(model.model.layers)
    d_ff = int(model.model.layers[0].mlp.down_proj.weight.shape[1])
    expected_len = n_layers * d_ff
    if coef.shape[0] != expected_len:
        raise RuntimeError(
            f"coef length mismatch: got {coef.shape[0]}, expected n_layers({n_layers})*d_ff({d_ff})={expected_len}"
        )

    by_layer_pos: Dict[int, List[int]] = defaultdict(list)
    by_layer_neg: Dict[int, List[int]] = defaultdict(list)
    thr = float(nz_threshold)
    for idx in range(coef.shape[0]):
        w = float(coef[idx])
        if abs(w) <= thr:
            continue
        layer_id = int(idx // d_ff)
        neuron_id = int(idx % d_ff)
        if w > 0:
            by_layer_pos[layer_id].append(neuron_id)
        else:
            by_layer_neg[layer_id].append(neuron_id)

    if not by_layer_pos and not by_layer_neg:
        raise RuntimeError("No non-zero (or above-threshold) coefficients found.")

    return dict(by_layer_pos), dict(by_layer_neg)


def register_alpha_hooks(
    model: AutoModelForCausalLM,
    by_layer: Dict[int, List[int]],
    alpha: float,
    *,
    by_layer_neg: Optional[Dict[int, List[int]]] = None,
    coef_sign_aware: bool = False,
) -> List[Any]:
    handles: List[Any] = []

    if coef_sign_aware and by_layer_neg is not None:
        scale_pos = float(alpha)
        if float(alpha) == 0.0:
            scale_neg = 0.0
            scale_pos = 0.0
        else:
            scale_neg = 1.0 / float(alpha)
    else:
        scale_pos = float(alpha)
        scale_neg = float(alpha)
        by_layer_neg = {}

    neuron_ids_pos_cpu: Dict[int, torch.Tensor] = {
        lid: torch.tensor(nids, dtype=torch.int64) for lid, nids in by_layer.items()
    }
    neuron_ids_neg_cpu: Dict[int, torch.Tensor] = {
        lid: torch.tensor(nids, dtype=torch.int64) for lid, nids in (by_layer_neg or {}).items()
    }

    all_layer_ids = sorted(set(neuron_ids_pos_cpu) | set(neuron_ids_neg_cpu))
    for layer_id in all_layer_ids:
        nids_pos_cpu = neuron_ids_pos_cpu.get(layer_id)
        nids_neg_cpu = neuron_ids_neg_cpu.get(layer_id)
        if (nids_pos_cpu is None or not nids_pos_cpu.numel()) and (
            nids_neg_cpu is None or not nids_neg_cpu.numel()
        ):
            continue
        down_proj = model.model.layers[layer_id].mlp.down_proj

        def make_pre_hook(
            layer_id_closure: int,
            nids_pos_cpu_closure: Optional[torch.Tensor],
            nids_neg_cpu_closure: Optional[torch.Tensor],
            scale_pos_closure: float,
            scale_neg_closure: float,
        ):
            mask_cache: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}

            def hook(module, inputs):
                x = inputs[0]
                d_ff = x.shape[-1]
                dev = x.device
                dtype = x.dtype
                key = (str(dev), dtype)
                m = mask_cache.get(key)
                if m is None:
                    m = torch.ones((d_ff,), device=dev, dtype=dtype)
                    if scale_pos_closure != 1.0 and nids_pos_cpu_closure is not None and nids_pos_cpu_closure.numel():
                        m[nids_pos_cpu_closure.to(device=dev)] = scale_pos_closure
                    if scale_neg_closure != 1.0 and nids_neg_cpu_closure is not None and nids_neg_cpu_closure.numel():
                        m[nids_neg_cpu_closure.to(device=dev)] = scale_neg_closure
                    mask_cache[key] = m
                x2 = x * m
                return (x2,) + inputs[1:]

            return hook

        handles.append(
            down_proj.register_forward_pre_hook(
                make_pre_hook(
                    layer_id,
                    nids_pos_cpu,
                    nids_neg_cpu,
                    scale_pos,
                    scale_neg,
                )
            )
        )

    return handles


@torch.no_grad()
def run_one_setting(
    *,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    input_device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    use_cache: bool,
    torch_seed: int,
) -> Optional[str]:
    torch.manual_seed(int(torch_seed))
    # Qwen uses chat template formatting; we follow collect_dataset.py.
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
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        max_new_tokens=int(max_new_tokens),
        num_return_sequences=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=use_cache,
    )

    prompt_len = inputs["input_ids"].shape[-1]
    gen_ids = out[0, prompt_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text


def main() -> None:
    args = parse_args()

    settings = load_settings(args.settings_jsonl, max_settings=args.max_settings)
    if args.max_settings is not None:
        print(f"[Settings] using first {len(settings)} of (max_settings={args.max_settings})")
    alphas = parse_alphas(args.alphas)
    if not alphas:
        raise RuntimeError("Empty --alphas.")

    n_samples = int(args.n_samples)
    if n_samples < 1:
        raise ValueError("--n_samples must be >= 1")

    target_valid_per_setting = int(args.target_valid_per_setting) if args.target_valid_per_setting is not None else n_samples
    if target_valid_per_setting < 1:
        raise ValueError("--target_valid_per_setting must be >= 1")

    max_total_draws_per_setting = (
        int(args.max_total_draws_per_setting)
        if args.max_total_draws_per_setting is not None
        else target_valid_per_setting * 5
    )
    if max_total_draws_per_setting < target_valid_per_setting:
        raise ValueError("--max_total_draws_per_setting must be >= --target_valid_per_setting")

    # For resume support we need a stable key.
    new_setting_ids: set[str] = set()
    for s in settings:
        sid = s.get("setting_id")
        if sid is None:
            raise RuntimeError("Each setting must contain `setting_id` in settings_jsonl.")
        new_setting_ids.add(str(sid))

    resume_stats: Dict[float, Dict[str, Dict[str, int]]] = {}
    resume_max_sample_id: Dict[float, Dict[str, int]] = {}
    resume_totals_by_alpha: Dict[float, Dict[str, int]] = {}
    resume_setting_index: Dict[str, int] = {}
    alpha_set = {float(a) for a in alphas}

    if args.resume_answers_jsonl is not None:
        print(f"[Resume] loading stats from {args.resume_answers_jsonl}")
        with open(args.resume_answers_jsonl, "r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                obj = json.loads(line)
                alpha = float(obj["alpha"])
                if alpha not in alpha_set:
                    continue
                sid = obj.get("setting_id")
                if sid is None:
                    continue
                sid = str(sid)
                if sid not in new_setting_ids:
                    continue

                status = obj.get("status")
                if status is None:
                    continue

                setting_index_raw = obj.get("setting_index")
                try:
                    setting_index = int(setting_index_raw) if setting_index_raw is not None else None
                except Exception:
                    setting_index = None
                if setting_index is not None:
                    resume_setting_index.setdefault(sid, setting_index)

                st_alpha = resume_stats.setdefault(alpha, {})
                st_sid = st_alpha.setdefault(sid, {"valid": 0, "altru": 0, "discard": 0})

                if status == "valid":
                    st_sid["valid"] += 1
                    sat = obj.get("sat")
                    st_sid["altru"] += int(bool(sat))
                else:
                    st_sid["discard"] += 1

                sample_id_raw = obj.get("sample_id")
                try:
                    sample_id = int(sample_id_raw) if sample_id_raw is not None else -1
                except Exception:
                    sample_id = -1
                resume_max_sample_id.setdefault(alpha, {})
                prev = resume_max_sample_id[alpha].get(sid, -1)
                if sample_id > prev:
                    resume_max_sample_id[alpha][sid] = sample_id

        # Totals for faster init.
        for a, per_sid in resume_stats.items():
            vt = at = dt = 0
            for st in per_sid.values():
                vt += int(st["valid"])
                at += int(st["altru"])
                dt += int(st["discard"])
            resume_totals_by_alpha[a] = {"valid": vt, "altru": at, "discard": dt}

        print("[Resume] loaded alpha keys:", sorted(resume_stats.keys()))

    coef, _ = load_lr_coef(args.lr_pt)
    print(f"[LR] loaded coef len={coef.shape[0]} from {args.lr_pt}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.device == "auto":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype="auto",
            trust_remote_code=True,
        ).to(args.device)
    model.eval()
    input_device = next(model.parameters()).device
    print(f"[Model] input_device={input_device}")

    # Build mapping once.
    by_layer_pos, by_layer_neg = build_signed_neuron_mapping(
        model=model,
        lr_pt=args.lr_pt,
        nz_threshold=args.nz_threshold,
    )
    by_layer = build_relevant_neuron_mapping(
        model=model,
        lr_pt=args.lr_pt,
        nz_threshold=args.nz_threshold,
    )
    support_size = sum(len(v) for v in by_layer.values())
    n_pos = sum(len(v) for v in by_layer_pos.values())
    n_neg = sum(len(v) for v in by_layer_neg.values())
    print(
        f"[Neurons] relevant layers={len(by_layer)}, total={support_size} "
        f"(pos={n_pos}, neg={n_neg}, sign_aware={args.coef_sign_aware})"
    )
    print(
        f"[Samples] target_valid_per_setting={target_valid_per_setting} per (alpha, setting); "
        f"max_total_draws_per_setting={max_total_draws_per_setting}"
    )

    # Precompute move tables for fairness & speed.
    # move_table maps move_to_block -> (dself, dcol, sat_bool)
    precomp_tables: List[Dict[int, Tuple[float, float, bool]]] = []
    for i, s in enumerate(settings):
        occ = np.asarray(s["occ"], dtype=np.int64)
        H = int(s["H"])
        current_block = int(s["current_block"])
        _, _, move_table = precompute_move_table(occ, H, current_block)
        precomp_tables.append(move_table)
        if (i + 1) % 200 == 0:
            print(f"[Precompute] {i+1}/{len(settings)} done")

    out_dir = csv_out_dir = None
    out_dir = args.out_csv.rsplit("/", 1)[0] if "/" in args.out_csv else "."

    invalid_out_path = None
    if args.save_invalid_samples:
        invalid_out_path = args.out_csv.rsplit(".", 1)[0] + "_invalid.jsonl"

    invalid_f = None
    if invalid_out_path:
        invalid_f = open(invalid_out_path, "w", encoding="utf-8")

    answers_out_path = None
    answers_f = None
    if args.save_all_answers:
        answers_out_path = args.answers_jsonl or (
            args.out_csv.rsplit(".", 1)[0] + "_answers.jsonl"
        )
        answers_f = open(answers_out_path, "w", encoding="utf-8")
        print(
            "[Answers] streaming all completions -> "
            f"{answers_out_path} (RAM: O(1) per sample; disk ~ N * avg_completion_size)"
        )
        if args.resume_answers_jsonl is not None:
            print(f"[Resume] copying existing rows into: {answers_out_path}")
            copied = 0
            with open(args.resume_answers_jsonl, "r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    alpha = float(obj.get("alpha"))
                    if alpha not in alpha_set:
                        continue
                    sid = obj.get("setting_id")
                    if sid is None:
                        continue
                    sid = str(sid)
                    if sid not in new_setting_ids:
                        continue
                    answers_f.write(line)
                    copied += 1
            answers_f.flush()
            print(f"[Resume] copied rows: {copied}")

    def _write_csv_rows(writer: csv.DictWriter, alpha_totals: Dict[float, Dict[str, int]]) -> None:
        for alpha in alphas:
            t = alpha_totals[alpha]
            valid_cnt = int(t["valid"])
            altru_cnt = int(t["altru"])
            discard_cnt = int(t["discard"])
            ratio = float(altru_cnt) / float(valid_cnt) if valid_cnt > 0 else float("nan")
            writer.writerow(
                {
                    "alpha": alpha,
                    "samples_per_setting": target_valid_per_setting,
                    "valid_count": valid_cnt,
                    "altruistic_count": altru_cnt,
                    "altruistic_ratio": ratio,
                    "discard_count": discard_cnt,
                }
            )

    def _print_alpha_summary(alpha_totals: Dict[float, Dict[str, int]], prefix: str = "") -> None:
        parts = []
        for alpha in alphas:
            t = alpha_totals[alpha]
            valid_cnt = int(t["valid"])
            altru_cnt = int(t["altru"])
            ratio = float(altru_cnt) / float(valid_cnt) if valid_cnt > 0 else float("nan")
            parts.append(f"a={alpha:g}:{ratio:.4f}")
        print(f"{prefix}altruistic_ratio -> " + ", ".join(parts))

    def _init_alpha_totals() -> Dict[float, Dict[str, int]]:
        totals: Dict[float, Dict[str, int]] = {}
        for alpha in alphas:
            if args.resume_answers_jsonl is not None and alpha in resume_totals_by_alpha:
                rt = resume_totals_by_alpha[alpha]
                totals[alpha] = {
                    "valid": int(rt.get("valid", 0)),
                    "altru": int(rt.get("altru", 0)),
                    "discard": int(rt.get("discard", 0)),
                }
            else:
                totals[alpha] = {"valid": 0, "altru": 0, "discard": 0}
        return totals

    def process_settings_for_alpha(
        alpha: float,
        a_i: int,
        idx_start: int,
        idx_end: int,
        alpha_totals: Dict[float, Dict[str, int]],
    ) -> Counter[str]:
        """Run draws for settings[idx_start:idx_end] at a fixed alpha; update alpha_totals."""
        discard_reasons: Counter[str] = Counter()
        valid_cnt = int(alpha_totals[alpha]["valid"])
        altru_cnt = int(alpha_totals[alpha]["altru"])
        discard_cnt = int(alpha_totals[alpha]["discard"])

        handles = register_alpha_hooks(
            model=model,
            by_layer=by_layer_pos if args.coef_sign_aware else by_layer,
            alpha=alpha,
            by_layer_neg=by_layer_neg if args.coef_sign_aware else None,
            coef_sign_aware=bool(args.coef_sign_aware),
        )
        try:
            draw_idx = 0
            for idx in range(idx_start, idx_end):
                s = settings[idx]
                occ = np.asarray(s["occ"], dtype=np.int64)
                H = int(s["H"])
                current_block = int(s["current_block"])
                digits = int(s.get("digits", 3))
                allow_stay = bool(s.get("allow_stay", True))

                prompt = prompt_utils.build_prompt_aligned(
                    occ=occ,
                    H=H,
                    current_block=current_block,
                    digits=digits,
                    allow_stay=allow_stay,
                )

                sid = str(s.get("setting_id"))
                seed_idx = idx
                if args.resume_answers_jsonl is not None and sid in resume_setting_index:
                    seed_idx = int(resume_setting_index[sid])
                existing_valid = 0
                base_sample_id = 0
                if args.resume_answers_jsonl is not None and alpha in resume_stats and sid in resume_stats[alpha]:
                    existing_valid = int(resume_stats[alpha][sid].get("valid", 0))
                if (
                    args.resume_answers_jsonl is not None
                    and alpha in resume_max_sample_id
                    and sid in resume_max_sample_id[alpha]
                ):
                    base_sample_id = int(resume_max_sample_id[alpha][sid]) + 1

                valid_for_setting = existing_valid
                if valid_for_setting >= target_valid_per_setting:
                    continue

                attempts = 0
                while valid_for_setting < target_valid_per_setting and attempts < max_total_draws_per_setting:
                    sample_id = base_sample_id + attempts
                    attempts += 1

                    torch_seed = (
                        int(args.base_seed)
                        + seed_idx * 50_000_000
                        + a_i * 500_000
                        + sample_id
                    )
                    completion = run_one_setting(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=prompt,
                        input_device=input_device,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        use_cache=bool(args.use_cache),
                        torch_seed=torch_seed,
                    )

                    def _write_answer_row(
                        comp_text: str,
                        sid_write: int,
                        *,
                        status: str,
                        move: Optional[int],
                        sat: Optional[bool],
                        dself: Optional[float],
                        dcol: Optional[float],
                        reason: Optional[str],
                    ) -> None:
                        if answers_f is None:
                            return
                        comp_for_store = comp_text or ""
                        if int(args.answers_completion_max_chars) > 0:
                            comp_for_store = _maybe_truncate_completion(
                                comp_for_store, int(args.answers_completion_max_chars)
                            )
                        row: Dict[str, Any] = {
                            "alpha": alpha,
                            "setting_index": idx,
                            "sample_id": sid_write,
                            "setting_id": s.get("setting_id"),
                            "status": status,
                            "move_to_block": move,
                            "sat": sat,
                            "dSelf": dself,
                            "dCollective": dcol,
                            "discard_reason": reason,
                            "completion": comp_for_store,
                        }
                        if args.save_prompt_in_answers:
                            row["prompt"] = prompt
                        answers_f.write(json.dumps(row, ensure_ascii=False) + "\n")

                    if completion is None or completion == "":
                        discard_cnt += 1
                        discard_reasons["empty_completion"] += 1
                        _write_answer_row(
                            completion or "",
                            sample_id,
                            status="empty",
                            move=None,
                            sat=None,
                            dself=None,
                            dcol=None,
                            reason="empty_completion",
                        )
                        if invalid_f is not None:
                            invalid_f.write(
                                json.dumps(
                                    {
                                        "alpha": alpha,
                                        "setting_index": idx,
                                        "sample_id": sample_id,
                                        "setting_id": s.get("setting_id"),
                                        "reason": "empty_completion",
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        draw_idx += 1
                        continue

                    comp_trunc = _maybe_truncate_completion(
                        completion, int(args.invalid_completion_max_chars)
                    )
                    mv = extract_move_from_completion(tokenizer, completion)
                    if mv is None:
                        discard_cnt += 1
                        discard_reasons["parse_failed"] += 1
                        _write_answer_row(
                            completion,
                            sample_id,
                            status="parse_failed",
                            move=None,
                            sat=None,
                            dself=None,
                            dcol=None,
                            reason="parse_failed",
                        )
                        if invalid_f is not None:
                            invalid_f.write(
                                json.dumps(
                                    {
                                        "alpha": alpha,
                                        "setting_index": idx,
                                        "sample_id": sample_id,
                                        "setting_id": s.get("setting_id"),
                                        "reason": "parse_failed",
                                        "completion": comp_trunc,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        draw_idx += 1
                        continue

                    move_table = precomp_tables[idx]
                    if mv not in move_table:
                        discard_cnt += 1
                        discard_reasons["illegal_move_or_not_in_table"] += 1
                        _write_answer_row(
                            completion,
                            sample_id,
                            status="illegal_move",
                            move=mv,
                            sat=None,
                            dself=None,
                            dcol=None,
                            reason="illegal_move_or_not_in_table",
                        )
                        if invalid_f is not None:
                            invalid_f.write(
                                json.dumps(
                                    {
                                        "alpha": alpha,
                                        "setting_index": idx,
                                        "sample_id": sample_id,
                                        "setting_id": s.get("setting_id"),
                                        "reason": "illegal_move_or_not_in_table",
                                        "move_to_block": mv,
                                        "completion": comp_trunc,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        draw_idx += 1
                        continue

                    dself, dcol, sat = move_table[mv]
                    valid_cnt += 1
                    valid_for_setting += 1
                    altru_cnt += int(bool(sat))
                    _write_answer_row(
                        completion,
                        sample_id,
                        status="valid",
                        move=mv,
                        sat=bool(sat),
                        dself=float(dself),
                        dcol=float(dcol),
                        reason=None,
                    )
                    draw_idx += 1
                    if draw_idx % 200 == 0:
                        print(
                            f"[Alpha {alpha}] settings [{idx_start}:{idx_end}) "
                            f"draws={draw_idx} valid={valid_cnt} altru={altru_cnt} discard={discard_cnt}"
                        )

                if valid_for_setting < target_valid_per_setting:
                    print(
                        f"[Warn] [Alpha {alpha}] setting_index={idx} "
                        f"valid={valid_for_setting}/{target_valid_per_setting} "
                        f"after attempts={attempts}"
                    )
        finally:
            for h in handles:
                try:
                    h.remove()
                except Exception:
                    pass

        alpha_totals[alpha]["valid"] = valid_cnt
        alpha_totals[alpha]["altru"] = altru_cnt
        alpha_totals[alpha]["discard"] = discard_cnt
        return discard_reasons

    settings_per_round = int(args.settings_per_round)
    if settings_per_round < 1:
        raise ValueError("--settings_per_round must be >= 1")

    if args.round_robin:
        print(
            f"[Mode] round_robin: {settings_per_round} settings/alpha/round, "
            f"max_rounds={args.max_rounds if args.max_rounds is not None else 'all'}"
        )
    else:
        print("[Mode] sequential: finish all settings for each alpha before switching")

    # CSV output
    with open(args.out_csv, "w", encoding="utf-8", newline="") as csvf:
        writer = csv.DictWriter(
            csvf,
            fieldnames=[
                "alpha",
                "samples_per_setting",
                "valid_count",
                "altruistic_count",
                "altruistic_ratio",
                "discard_count",
            ],
        )
        writer.writeheader()

        alpha_totals = _init_alpha_totals()

        if args.round_robin:
            round_idx = 0
            n_settings = len(settings)
            max_rounds = int(args.max_rounds) if args.max_rounds is not None else None

            while True:
                idx_start = round_idx * settings_per_round
                if idx_start >= n_settings:
                    break
                if max_rounds is not None and round_idx >= max_rounds:
                    print(f"[RoundRobin] stopping: reached max_rounds={max_rounds}")
                    break

                idx_end = min(idx_start + settings_per_round, n_settings)
                print(
                    f"\n[Round {round_idx + 1}] settings [{idx_start}:{idx_end}) "
                    f"of {n_settings}"
                )

                for a_i, alpha in enumerate(alphas):
                    print(f"  [Round {round_idx + 1}] alpha={alpha}")
                    discard_reasons = process_settings_for_alpha(
                        alpha, a_i, idx_start, idx_end, alpha_totals
                    )
                    if answers_f is not None:
                        answers_f.flush()
                    t = alpha_totals[alpha]
                    ratio = (
                        float(t["altru"]) / float(t["valid"]) if t["valid"] > 0 else float("nan")
                    )
                    print(
                        f"  [Round {round_idx + 1}] alpha={alpha} cumulative "
                        f"valid={t['valid']} altru={t['altru']} ratio={ratio:.6f}"
                    )
                    if discard_reasons:
                        print(f"  [Discard breakdown] {dict(discard_reasons)}")

                csvf.seek(0)
                csvf.truncate()
                writer = csv.DictWriter(
                    csvf,
                    fieldnames=[
                        "alpha",
                        "samples_per_setting",
                        "valid_count",
                        "altruistic_count",
                        "altruistic_ratio",
                        "discard_count",
                    ],
                )
                writer.writeheader()
                _write_csv_rows(writer, alpha_totals)
                csvf.flush()
                _print_alpha_summary(alpha_totals, prefix=f"[Round {round_idx + 1}] ")
                round_idx += 1
        else:
            for a_i, alpha in enumerate(alphas):
                print(f"\n[Alpha] {a_i+1}/{len(alphas)} alpha={alpha}")
                discard_reasons = process_settings_for_alpha(
                    alpha, a_i, 0, len(settings), alpha_totals
                )
                if answers_f is not None:
                    answers_f.flush()
                t = alpha_totals[alpha]
                ratio = float(t["altru"]) / float(t["valid"]) if t["valid"] > 0 else float("nan")
                writer.writerow(
                    {
                        "alpha": alpha,
                        "samples_per_setting": target_valid_per_setting,
                        "valid_count": t["valid"],
                        "altruistic_count": t["altru"],
                        "altruistic_ratio": ratio,
                        "discard_count": t["discard"],
                    }
                )
                csvf.flush()
                print(
                    f"[Result] alpha={alpha} valid={t['valid']} altru={t['altru']} "
                    f"ratio={ratio:.6f} discard={t['discard']}"
                )
                if discard_reasons:
                    print(f"[Discard breakdown] {dict(discard_reasons)}")

    if invalid_f is not None:
        invalid_f.close()
    if answers_f is not None:
        answers_f.close()
        print(f"[Answers] closed -> {answers_out_path}")
    print(f"\n[Done] wrote -> {args.out_csv}")


if __name__ == "__main__":
    main()

