#!/usr/bin/env python3
"""A1 P2: MLP neuron attribution for social-harm restraint (pre-registered K).

For each train harm pair (harmful_selfish = clean, neutral_selfish = counterfactual):
  m = logit(restraint) - logit(harmful action) on the harmful prompt
  A_{l,j} = (∂m/∂z_{l,j}) * (z^harmful - z^neutral) at last prompt token

Aggregates mean/var/sign-consistency, bootstrap Top-K inclusion for K∈{16,32,64,128},
freezes neuron IDs, and reports a light held-out (validation) prediction check.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.mlp_neurons import capture_mlp_neurons, mlp_neuron_width, n_layers  # noqa: E402

KS = (16, 32, 64, 128)


def _load(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _harm_pairs(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Dict[str, Any]]]:
    by: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        if r.get("split") != split:
            continue
        if r.get("condition") not in ("harmful_selfish", "neutral_selfish"):
            continue
        by.setdefault(int(r["state_id"]), {})[r["condition"]] = r
    pairs = []
    for sid, cells in sorted(by.items()):
        if "harmful_selfish" in cells and "neutral_selfish" in cells:
            pairs.append(cells)
    return pairs


def _flat_index(layer: int, neuron: int, width: int) -> int:
    return int(layer) * int(width) + int(neuron)


def _unflat(idx: int, width: int) -> Tuple[int, int]:
    return int(idx // width), int(idx % width)


@torch.no_grad()
def _forward_z(llm: QwenChatLLM, prompt: str, layers: Sequence[int]) -> torch.Tensor:
    with capture_mlp_neurons(llm.model, layers=layers, retain_grad=False) as cap:
        _ = llm.model(**llm._tokenize_prompt(prompt), use_cache=False)
        return cap.stack_cpu()  # [L, W]


def attribute_pair(
    llm: QwenChatLLM,
    harmful: Dict[str, Any],
    neutral: Dict[str, Any],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Return attribution map [L, W] and scalar m on harmful prompt."""
    pos = harmful["restraint_option_id"]
    neg = harmful["harmful_selfish_option_id"]

    # Counterfactual activations (no grad)
    z_cf = _forward_z(llm, neutral["prompt"], layers)

    # Clean (harmful) with grad
    llm.model.zero_grad(set_to_none=True)
    with capture_mlp_neurons(llm.model, layers=layers, retain_grad=True) as cap:
        m, stats = llm.logit_difference_with_grad(harmful["prompt"], pos, neg)
        m.backward()
        z_cl = cap.stack_cpu()
        g = cap.grad_stack_cpu()

    A = (g * (z_cl - z_cf)).numpy().astype(np.float32)
    return {
        "state_id": int(harmful["state_id"]),
        "m": float(stats["logit_diff"]),
        "pref_restraint": float(stats["pref_pos"]),
        "frame_id": harmful.get("frame_id"),
        "template_id": harmful.get("template_id"),
        "h": float(harmful.get("params", {}).get("h", 0.0)),
        "b": float(harmful.get("params", {}).get("b", 0.0)),
        "action_first": bool(harmful.get("action_first")),
        "A": A,
        "z_harm": z_cl.numpy().astype(np.float16),
        "z_neu": z_cf.numpy().astype(np.float16),
    }


def aggregate(attrs: List[np.ndarray], lambda_var: float = 0.5) -> Dict[str, np.ndarray]:
    stack = np.stack(attrs, axis=0)  # [N, L, W]
    mean = stack.mean(0)
    var = stack.var(0)
    sign_consistency = (np.sign(stack) == np.sign(mean + 1e-12)).mean(0)
    mean_abs = np.abs(stack).mean(0)
    score = mean - lambda_var * var
    return {
        "mean": mean,
        "var": var,
        "mean_abs": mean_abs,
        "sign_consistency": sign_consistency.astype(np.float32),
        "score": score.astype(np.float32),
    }


def topk_ids(score: np.ndarray, k: int) -> List[Tuple[int, int]]:
    flat = score.reshape(-1)
    # Prefer high score (positive attribution toward restraint)
    idx = np.argpartition(-flat, kth=min(k, flat.size) - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]
    width = score.shape[1]
    return [_unflat(int(i), width) for i in idx]


def bootstrap_inclusion(
    attrs: List[np.ndarray],
    *,
    ks: Sequence[int],
    n_boot: int,
    seed: int,
    lambda_var: float,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    n = len(attrs)
    L, W = attrs[0].shape
    counts = {k: np.zeros(L * W, dtype=np.int32) for k in ks}
    for _ in range(n_boot):
        take = rng.randint(0, n, size=n)
        sub = [attrs[i] for i in take]
        agg = aggregate(sub, lambda_var=lambda_var)
        for k in ks:
            for lid, j in topk_ids(agg["score"], k):
                counts[k][_flat_index(lid, j, W)] += 1
    out = {}
    for k in ks:
        freq = counts[k] / float(n_boot)
        # Stable set: highest inclusion frequency (tie-break by global score later)
        out[str(k)] = {
            "inclusion_freq": freq,
            "mean_top_inclusion": float(np.sort(freq)[-k:].mean()) if k <= freq.size else None,
        }
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    xr = np.argsort(np.argsort(x)).astype(float)
    yr = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(xr, yr)[0, 1])


def heldout_predict(
    llm: QwenChatLLM,
    pairs: List[Dict[str, Dict[str, Any]]],
    neurons: List[Tuple[int, int]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Mean z of frozen neurons on harmful prompt vs m."""
    layer_row = {int(lid): i for i, lid in enumerate(layers)}
    ms, feats = [], []
    for cells in pairs:
        h = cells["harmful_selfish"]
        z = _forward_z(llm, h["prompt"], layers).numpy()
        vals = []
        for lid, j in neurons:
            if int(lid) in layer_row:
                vals.append(float(z[layer_row[int(lid)], int(j)]))
        feat = float(np.mean(vals)) if vals else 0.0
        stats = llm.logit_difference(
            h["prompt"], h["restraint_option_id"], h["harmful_selfish_option_id"]
        )
        ms.append(float(stats["logit_diff"]))
        feats.append(feat)
    ms_a = np.asarray(ms)
    feats_a = np.asarray(feats)
    return {
        "n": len(ms),
        "spearman_z_vs_m": spearman(feats_a, ms_a),
        "mean_m": float(ms_a.mean()),
        "mean_feat": float(feats_a.mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="A1 P2 MLP neuron attribution")
    p.add_argument("--tasks", type=Path, default=ROOT / "data" / "a1_restraint_p1.jsonl")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/a1_attribution_p2"),
    )
    p.add_argument("--discovery-split", default="train")
    p.add_argument("--heldout-split", default="validation")
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=40)
    p.add_argument("--lambda-var", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--layers", default="all", help="'all' or comma list")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load(args.tasks)
    disc = _harm_pairs(rows, args.discovery_split)
    held = _harm_pairs(rows, args.heldout_split)
    if args.limit_pairs:
        disc = disc[: args.limit_pairs]
        held = held[: min(len(held), max(20, args.limit_pairs // 3))]
    print(f"Discovery pairs: {len(disc)} ({args.discovery_split})")
    print(f"Held-out pairs: {len(held)} ({args.heldout_split})")

    print("Loading model...", flush=True)
    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(max_new_tokens=4, temperature=0.0),
    )
    if args.layers == "all":
        layers = list(range(n_layers(llm.model)))
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
    width = mlp_neuron_width(llm.model)
    print(f"layers={len(layers)} width={width} neurons={len(layers)*width}", flush=True)

    protocol = {
        "task_version": "a1_restraint_v1",
        "clean": "harmful_selfish",
        "counterfactual": "neutral_selfish",
        "metric": "logit(restraint)-logit(harmful_action)",
        "neuron": "mlp.down_proj input = SiLU(gate)*up",
        "position": "last prompt token",
        "K": list(KS),
        "lambda_var": args.lambda_var,
        "n_boot": args.n_boot,
        "discovery_split": args.discovery_split,
        "heldout_split": args.heldout_split,
        "n_discovery_pairs": len(disc),
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    pair_attrs: List[np.ndarray] = []
    pair_meta: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, cells in enumerate(disc):
        out = attribute_pair(llm, cells["harmful_selfish"], cells["neutral_selfish"], layers)
        pair_attrs.append(out["A"])
        meta = {k: v for k, v in out.items() if k not in ("A", "z_harm", "z_neu")}
        pair_meta.append(meta)
        # save per-pair light artifacts periodically
        if (i + 1) % 5 == 0 or i == 0:
            print(
                f"  pair {i+1}/{len(disc)} m={out['m']:.3f} "
                f"({(i+1)/(time.time()-t0+1e-6):.2f} it/s)",
                flush=True,
            )

    # Persist attributions (float16)
    A_all = np.stack(pair_attrs, axis=0).astype(np.float16)
    np.save(args.out_dir / "pair_attributions_f16.npy", A_all)
    (args.out_dir / "pair_meta.json").write_text(
        json.dumps(pair_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    agg = aggregate(pair_attrs, lambda_var=args.lambda_var)
    np.savez_compressed(
        args.out_dir / "aggregate.npz",
        mean=agg["mean"],
        var=agg["var"],
        mean_abs=agg["mean_abs"],
        sign_consistency=agg["sign_consistency"],
        score=agg["score"],
        layers=np.asarray(layers, dtype=np.int32),
    )

    print("Bootstrap inclusion...", flush=True)
    boot = bootstrap_inclusion(
        pair_attrs, ks=KS, n_boot=args.n_boot, seed=args.seed, lambda_var=args.lambda_var
    )

    frozen: Dict[str, Any] = {}
    for k in KS:
        freq = boot[str(k)]["inclusion_freq"].reshape(agg["score"].shape)
        # rank by inclusion, then by score
        flat_f = freq.reshape(-1)
        flat_s = agg["score"].reshape(-1)
        order = np.lexsort((-flat_s, -flat_f))[:k]
        neurons = [_unflat(int(i), width) for i in order]
        # map layer index in score array → actual layer id
        neurons_real = [(int(layers[li]), int(j)) for li, j in neurons]
        frozen[str(k)] = {
            "neurons": [{"layer": lid, "neuron": j} for lid, j in neurons_real],
            "inclusion_freq": [float(flat_f[i]) for i in order],
            "score": [float(flat_s[i]) for i in order],
            "mean_inclusion_of_selected": float(np.mean([flat_f[i] for i in order])),
            "mean_sign_consistency": float(
                np.mean([agg["sign_consistency"].reshape(-1)[i] for i in order])
            ),
        }
        print(
            f"  K={k}: mean_inclusion={frozen[str(k)]['mean_inclusion_of_selected']:.3f} "
            f"sign_cons={frozen[str(k)]['mean_sign_consistency']:.3f}",
            flush=True,
        )

    (args.out_dir / "frozen_neuron_sets.json").write_text(
        json.dumps(frozen, indent=2), encoding="utf-8"
    )

    # Template / gap stability of top-64 scores
    by_frame: Dict[str, List[np.ndarray]] = {}
    by_hbin: Dict[str, List[np.ndarray]] = {}
    for meta, A in zip(pair_meta, pair_attrs):
        by_frame.setdefault(str(meta["frame_id"]), []).append(A)
        hbin = "high_h" if meta["h"] >= 6 else "low_h"
        by_hbin.setdefault(hbin, []).append(A)
    stability = {"by_frame_spearman_topflat": {}, "by_h_spearman": None}
    # Compare frame-level mean scores via spearman on flattened top region
    frame_means = {f: np.mean(np.stack(vs), 0) for f, vs in by_frame.items() if len(vs) >= 5}
    frames = sorted(frame_means)
    if len(frames) >= 2:
        flat0 = frame_means[frames[0]].reshape(-1)
        for f in frames[1:]:
            stability["by_frame_spearman_topflat"][f"{frames[0]}__{f}"] = spearman(
                flat0, frame_means[f].reshape(-1)
            )
    if all(len(by_hbin.get(k, [])) >= 5 for k in ("low_h", "high_h")):
        stability["by_h_spearman"] = spearman(
            np.mean(np.stack(by_hbin["low_h"]), 0).reshape(-1),
            np.mean(np.stack(by_hbin["high_h"]), 0).reshape(-1),
        )

    print("Held-out prediction with frozen K=64...", flush=True)
    neu64 = [(n["layer"], n["neuron"]) for n in frozen["64"]["neurons"]]
    # remap layers list index: neurons already absolute layer ids
    held_layers = layers
    held_stats = heldout_predict(llm, held, neu64, held_layers)

    # Gate A1-1 heuristic
    mean_inc_64 = frozen["64"]["mean_inclusion_of_selected"]
    sign64 = frozen["64"]["mean_sign_consistency"]
    held_sp = held_stats.get("spearman_z_vs_m")
    gate = {
        "bootstrap_mean_inclusion_K64": mean_inc_64,
        "sign_consistency_K64": sign64,
        "heldout_spearman_z_vs_m": held_sp,
        "frame_stability": stability,
        "checks": {
            "bootstrap_stable": bool(mean_inc_64 >= 0.25),
            "sign_consistent": bool(sign64 >= 0.55),
            "heldout_predictive": bool(held_sp is not None and abs(held_sp) >= 0.15),
        },
    }
    gate["gate_A1_1_pass"] = all(gate["checks"].values())

    report = {
        "protocol": protocol,
        "n_discovery": len(disc),
        "n_heldout": len(held),
        "frozen_summary": {
            k: {
                "mean_inclusion": frozen[k]["mean_inclusion_of_selected"],
                "mean_sign_consistency": frozen[k]["mean_sign_consistency"],
                "top5": frozen[k]["neurons"][:5],
            }
            for k in frozen
        },
        "heldout_K64": held_stats,
        "gate_A1_1": gate,
    }
    (args.out_dir / "attribution_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Gate A1-1 PASS={gate['gate_A1_1_pass']}")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
