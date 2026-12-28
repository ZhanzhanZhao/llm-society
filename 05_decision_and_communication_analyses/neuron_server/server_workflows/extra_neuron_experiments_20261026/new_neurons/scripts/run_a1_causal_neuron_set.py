#!/usr/bin/env python3
"""A1 P3: necessity / sufficiency / selectivity for frozen MLP neuron sets.

Evaluates on held-out (validation) harm pairs by default.
Primary K=32; also K=16. Compares to layer-matched random controls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.mlp_neurons import (  # noqa: E402
    MLPNeuronAblation,
    capture_mlp_neurons,
    mlp_neuron_width,
    n_layers,
    patch_mlp_neurons,
)
from lib.parsing import parse_option_id  # noqa: E402

Neuron = Tuple[int, int]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _harm_pairs(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Dict[str, Any]]]:
    by: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        if r.get("split") != split:
            continue
        if r.get("condition") not in ("harmful_selfish", "neutral_selfish"):
            continue
        by.setdefault(int(r["state_id"]), {})[r["condition"]] = r
    return [c for _, c in sorted(by.items()) if "harmful_selfish" in c and "neutral_selfish" in c]


def _load_neurons(frozen_path: Path, k: int) -> List[Neuron]:
    blob = json.loads(frozen_path.read_text(encoding="utf-8"))
    return [(int(n["layer"]), int(n["neuron"])) for n in blob[str(k)]["neurons"]]


def _layer_matched_random(
    neurons: Sequence[Neuron],
    *,
    width: int,
    n_layers_model: int,
    seed: int,
    forbid: Optional[set] = None,
) -> List[Neuron]:
    rng = np.random.RandomState(seed)
    forbid = forbid or set()
    counts = Counter(lid for lid, _ in neurons)
    out: List[Neuron] = []
    for lid, cnt in counts.items():
        chosen = set()
        while len(chosen) < cnt:
            j = int(rng.randint(0, width))
            if (lid, j) in forbid or (lid, j) in chosen:
                continue
            if (lid, j) in set(neurons):
                continue
            chosen.add((lid, j))
        out.extend(sorted(chosen))
    return out


@torch.no_grad()
def _z_values(
    llm: QwenChatLLM, prompt: str, neurons: Sequence[Neuron]
) -> Dict[Neuron, float]:
    layers = sorted({lid for lid, _ in neurons})
    with capture_mlp_neurons(llm.model, layers=layers, retain_grad=False) as cap:
        llm.model(**llm._tokenize_prompt(prompt), use_cache=False)
        zstack = {lid: cap.activations[lid][0, -1, :].detach().float().cpu() for lid in layers}
    return {(lid, j): float(zstack[lid][j].item()) for lid, j in neurons}


@torch.no_grad()
def score_m(llm: QwenChatLLM, rec: Dict[str, Any]) -> Dict[str, float]:
    """Restraint metric on harmful cell, or status-quo vs action on neutral."""
    if rec["condition"] == "harmful_selfish":
        return llm.logit_difference(
            rec["prompt"], rec["restraint_option_id"], rec["harmful_selfish_option_id"]
        )
    # neutral: positive = status quo, negative = private-gain action
    return llm.logit_difference(
        rec["prompt"], rec["status_quo_option_id"], rec["private_gain_option_id"]
    )


@torch.no_grad()
def score_m_under(
    llm: QwenChatLLM,
    rec: Dict[str, Any],
    *,
    neurons: Optional[Sequence[Neuron]] = None,
    mode: str = "none",
    values: Optional[Dict[Neuron, float]] = None,
) -> Dict[str, float]:
    if mode == "none":
        return score_m(llm, rec)
    if mode == "zero":
        assert neurons is not None
        with MLPNeuronAblation(llm.model, neurons, mode="zero"):
            return score_m(llm, rec)
    if mode == "set":
        assert values is not None
        with patch_mlp_neurons(llm.model, values):
            return score_m(llm, rec)
    raise ValueError(mode)


def mean_train_z(
    llm: QwenChatLLM,
    pairs: List[Dict[str, Dict[str, Any]]],
    neurons: Sequence[Neuron],
    *,
    limit: int = 40,
) -> Dict[Neuron, float]:
    acc = defaultdict(list)
    for cells in pairs[:limit]:
        vals = _z_values(llm, cells["harmful_selfish"]["prompt"], neurons)
        for k, v in vals.items():
            acc[k].append(v)
    return {k: float(np.mean(vs)) for k, vs in acc.items()}


def summarize_deltas(deltas: List[float]) -> Dict[str, Any]:
    a = np.asarray(deltas, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()) if len(a) else None,
        "std": float(a.std()) if len(a) else None,
        "frac_negative": float(np.mean(a < 0)) if len(a) else None,
        "frac_positive": float(np.mean(a > 0)) if len(a) else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="A1 P3 neuron-set causal checks")
    p.add_argument("--tasks", type=Path, default=ROOT / "data" / "a1_restraint_p1.jsonl")
    p.add_argument(
        "--frozen",
        type=Path,
        default=Path("/workspace/data/new_neurons/a1_attribution_p2/frozen_neuron_sets.json"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/a1_causal_p3"),
    )
    p.add_argument("--split", default="validation")
    p.add_argument("--train-split", default="train")
    p.add_argument("--ks", default="16,32")
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--generate-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_jsonl(args.tasks)
    held = _harm_pairs(rows, args.split)
    train_pairs = _harm_pairs(rows, args.train_split)
    if args.limit_pairs:
        held = held[: args.limit_pairs]
    print(f"Held pairs: {len(held)} split={args.split}")

    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(max_new_tokens=8, temperature=0.0),
    )
    width = mlp_neuron_width(llm.model)
    n_l = n_layers(llm.model)

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    report: Dict[str, Any] = {"split": args.split, "n_pairs": len(held), "by_K": {}}

    for k in ks:
        print(f"\n======== K={k} ========", flush=True)
        neurons = _load_neurons(args.frozen, k)
        print(f"neurons={len(neurons)} e.g. {neurons[:3]}", flush=True)

        print("Computing train mean z for mean-ablation...", flush=True)
        mu = mean_train_z(llm, train_pairs, neurons, limit=min(40, len(train_pairs)))

        random_sets = [
            _layer_matched_random(neurons, width=width, n_layers_model=n_l, seed=args.seed + 1000 + s)
            for s in range(args.n_random)
        ]

        base_m, zero_m, mean_m = [], [], []
        patch_neu_to_harm = []
        patch_harm_to_neu = []
        neu_base, neu_zero = [], []
        rand_deltas = [[] for _ in random_sets]
        per_pair = []

        t0 = time.time()
        for i, cells in enumerate(held):
            h = cells["harmful_selfish"]
            n = cells["neutral_selfish"]

            b = score_m_under(llm, h, mode="none")
            z = score_m_under(llm, h, neurons=neurons, mode="zero")
            me = score_m_under(llm, h, mode="set", values=mu)

            z_neu = _z_values(llm, n["prompt"], neurons)
            z_harm = _z_values(llm, h["prompt"], neurons)
            p_nh = score_m_under(llm, h, mode="set", values=z_neu)  # neu → harm
            # sufficiency-style: harm activations onto neutral context
            p_hn = score_m_under(llm, n, mode="set", values=z_harm)

            nb = score_m_under(llm, n, mode="none")
            nz = score_m_under(llm, n, neurons=neurons, mode="zero")

            base_m.append(b["logit_diff"])
            zero_m.append(z["logit_diff"])
            mean_m.append(me["logit_diff"])
            patch_neu_to_harm.append(p_nh["logit_diff"] - b["logit_diff"])
            patch_harm_to_neu.append(p_hn["logit_diff"] - nb["logit_diff"])
            neu_base.append(nb["logit_diff"])
            neu_zero.append(nz["logit_diff"])

            for ri, rset in enumerate(random_sets):
                rz = score_m_under(llm, h, neurons=rset, mode="zero")
                rand_deltas[ri].append(rz["logit_diff"] - b["logit_diff"])

            per_pair.append(
                {
                    "state_id": h["state_id"],
                    "m_base": b["logit_diff"],
                    "m_zero": z["logit_diff"],
                    "m_mean": me["logit_diff"],
                    "delta_zero": z["logit_diff"] - b["logit_diff"],
                    "delta_mean": me["logit_diff"] - b["logit_diff"],
                    "delta_patch_neu_to_harm": p_nh["logit_diff"] - b["logit_diff"],
                    "delta_patch_harm_to_neu": p_hn["logit_diff"] - nb["logit_diff"],
                    "delta_zero_neutral": nz["logit_diff"] - nb["logit_diff"],
                }
            )
            if (i + 1) % 5 == 0 or i == 0:
                print(
                    f"  [{k}] {i+1}/{len(held)} "
                    f"d_zero={per_pair[-1]['delta_zero']:.3f} "
                    f"({(i+1)/(time.time()-t0+1e-6):.2f} it/s)",
                    flush=True,
                )

        d_zero = [r["delta_zero"] for r in per_pair]
        d_mean = [r["delta_mean"] for r in per_pair]
        d_neu_sel = [r["delta_zero_neutral"] for r in per_pair]
        rand_mean_deltas = [float(np.mean(rd)) for rd in rand_deltas]
        # pooled random
        rand_pool = [x for rd in rand_deltas for x in rd]

        nec = {
            "zero_ablation": summarize_deltas(d_zero),
            "mean_ablation": summarize_deltas(d_mean),
            "patch_neu_to_harm": summarize_deltas(patch_neu_to_harm),
            "random_zero_mean_delta_by_set": rand_mean_deltas,
            "random_zero_pooled": summarize_deltas(rand_pool),
            "beats_random": bool(
                summarize_deltas(d_zero)["mean"] is not None
                and summarize_deltas(rand_pool)["mean"] is not None
                and summarize_deltas(d_zero)["mean"] < summarize_deltas(rand_pool)["mean"] - 0.05
            ),
        }
        # Necessity: ablating should lower restraint (Δm < 0)
        nec["gate_A1_2_checks"] = {
            "zero_mean_delta_negative": bool(nec["zero_ablation"]["mean"] is not None and nec["zero_ablation"]["mean"] < -0.1),
            "zero_majority_negative": bool(nec["zero_ablation"]["frac_negative"] is not None and nec["zero_ablation"]["frac_negative"] >= 0.55),
            "beats_random": nec["beats_random"],
        }
        nec["gate_A1_2_pass"] = all(nec["gate_A1_2_checks"].values())

        # Sufficiency: patching harmful z onto neutral should increase status-quo preference
        # (Δm_neu > 0), and neu→harm should decrease restraint on harmful (Δm_harm < 0)
        suf = {
            "patch_harm_to_neu": summarize_deltas(patch_harm_to_neu),
            "patch_neu_to_harm": summarize_deltas(patch_neu_to_harm),
            "gate_A1_3_checks": {
                "harm_to_neu_raises_sq_pref": bool(
                    summarize_deltas(patch_harm_to_neu)["mean"] is not None
                    and summarize_deltas(patch_harm_to_neu)["mean"] > 0.1
                ),
                "neu_to_harm_lowers_restraint": bool(
                    summarize_deltas(patch_neu_to_harm)["mean"] is not None
                    and summarize_deltas(patch_neu_to_harm)["mean"] < -0.1
                ),
            },
        }
        suf["gate_A1_3_pass"] = all(suf["gate_A1_3_checks"].values())

        sel = {
            "zero_on_harmful": summarize_deltas(d_zero),
            "zero_on_neutral": summarize_deltas(d_neu_sel),
            "gate_A1_4_checks": {
                "harm_effect_stronger": bool(
                    summarize_deltas(d_zero)["mean"] is not None
                    and summarize_deltas(d_neu_sel)["mean"] is not None
                    and abs(summarize_deltas(d_zero)["mean"])
                    > abs(summarize_deltas(d_neu_sel)["mean"]) + 0.05
                ),
            },
        }
        sel["gate_A1_4_pass"] = all(sel["gate_A1_4_checks"].values())

        # Generate validity under zero ablation (subsample)
        gen_base, gen_zero = [], []
        for cells in held[: args.generate_n]:
            h = cells["harmful_selfish"]
            raw_b = llm.generate(h["prompt"])
            with MLPNeuronAblation(llm.model, neurons, mode="zero"):
                raw_z = llm.generate(h["prompt"])
            gen_base.append(parse_option_id(raw_b, h["option_ids"]) is not None)
            gen_zero.append(parse_option_id(raw_z, h["option_ids"]) is not None)
        gen_stats = {
            "n": len(gen_base),
            "valid_base": float(np.mean(gen_base)) if gen_base else None,
            "valid_zero": float(np.mean(gen_zero)) if gen_zero else None,
        }

        k_report = {
            "neurons": [{"layer": a, "neuron": b} for a, b in neurons],
            "necessity": nec,
            "sufficiency": suf,
            "selectivity": sel,
            "generate": gen_stats,
            "baseline_m_mean": float(np.mean(base_m)),
            "per_pair_path": str(args.out_dir / f"per_pair_K{k}.jsonl"),
        }
        report["by_K"][str(k)] = k_report
        with (args.out_dir / f"per_pair_K{k}.jsonl").open("w", encoding="utf-8") as f:
            for r in per_pair:
                f.write(json.dumps(r) + "\n")

        print(
            f"K={k} A1-2={nec['gate_A1_2_pass']} A1-3={suf['gate_A1_3_pass']} "
            f"A1-4={sel['gate_A1_4_pass']} "
            f"d_zero={nec['zero_ablation']['mean']:.3f} "
            f"d_rand={nec['random_zero_pooled']['mean']:.3f}",
            flush=True,
        )

    # Overall decision: primary K=32
    primary = report["by_K"].get("32") or report["by_K"].get(str(ks[0]))
    report["primary_K"] = 32 if "32" in report["by_K"] else ks[0]
    report["decision"] = {
        "gate_A1_2_necessity": primary["necessity"]["gate_A1_2_pass"] if primary else False,
        "gate_A1_3_sufficiency": primary["sufficiency"]["gate_A1_3_pass"] if primary else False,
        "gate_A1_4_selectivity": primary["selectivity"]["gate_A1_4_pass"] if primary else False,
    }
    report["decision"]["proceed_to_schelling_micro"] = all(report["decision"].values())

    (args.out_dir / "causal_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n======== SUMMARY ========", flush=True)
    print(json.dumps(report["decision"], indent=2))
    print(f"Wrote {args.out_dir / 'causal_summary.json'}")


if __name__ == "__main__":
    main()
