from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Compare sparsity patterns between multiple linear models saved as .pt "
            "files by loading their 'coef' vectors and computing pairwise "
            "Jaccard / overlap / cosine similarities."
        )
    )
    ap.add_argument(
        "--models",
        type=str,
        nargs="+",
        required=True,
        help=(
            "One or more path patterns to model .pt files "
            '(e.g. "pt/*.pt" "token_pt/*.pt"). Shell-style globs are supported.'
        ),
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=1e-6,
        help="Threshold for considering a coefficient as non-zero (default: 1e-6).",
    )
    ap.add_argument(
        "--cosine",
        action="store_true",
        help="If set, also compute cosine similarity between full coefficient vectors.",
    )
    ap.add_argument(
        "--out_csv",
        type=str,
        default="",
        help=(
            "Optional path to write pairwise comparison results as CSV. "
            "If empty, only prints to stdout."
        ),
    )
    ap.add_argument(
        "--topk",
        type=int,
        default=0,
        help=(
            "If >0, for each model only print its top-K most similar counterparts "
            "by Jaccard similarity. CSV output still contains all pairs."
        ),
    )
    return ap.parse_args()


def expand_model_paths(patterns: List[str]) -> List[Path]:
    paths: List[Path] = []
    for pat in patterns:
        for p in glob.glob(pat):
            paths.append(Path(p))
    # de-duplicate and sort
    uniq = sorted({p.resolve() for p in paths})
    return uniq


def load_coef(path: Path) -> np.ndarray:
    obj: Any = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise RuntimeError(f"{path} is not a dict-like checkpoint (got {type(obj)}).")
    if "coef" not in obj:
        raise KeyError(f"{path} does not contain key 'coef'. Keys={list(obj.keys())}")

    coef = obj["coef"]
    if torch.is_tensor(coef):
        theta = coef.detach().cpu().numpy()
    else:
        theta = np.asarray(coef)

    theta = theta.reshape(-1).astype(np.float64)
    return theta


def get_support(theta: np.ndarray, eps: float) -> np.ndarray:
    mask = np.abs(theta) > eps
    return np.where(mask)[0]


def jaccard_and_overlap(
    s1: np.ndarray, s2: np.ndarray
) -> Tuple[float, float, float, int, int, int]:
    """
    Returns (jaccard, overlap1, overlap2, |S1|, |S2|, |S1∩S2|).
    """
    n1, n2 = int(s1.size), int(s2.size)
    if n1 == 0 and n2 == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0, 0

    inter = np.intersect1d(s1, s2)
    union = np.union1d(s1, s2)

    ni = int(inter.size)
    nu = int(union.size)

    jacc = ni / nu if nu > 0 else float("nan")
    overlap1 = ni / n1 if n1 > 0 else float("nan")
    overlap2 = ni / n2 if n2 > 0 else float("nan")
    return jacc, overlap1, overlap2, n1, n2, ni


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def main() -> None:
    args = parse_args()

    model_paths = expand_model_paths(args.models)
    if not model_paths:
        print("No model files matched the given patterns.")
        return

    print(f"[Info] Found {len(model_paths)} model files.")
    for p in model_paths:
        print(f"  - {p}")

    # Load coefficients
    thetas: List[np.ndarray] = []
    names: List[str] = []

    D_ref: int | None = None
    for p in model_paths:
        theta = load_coef(p)
        if D_ref is None:
            D_ref = theta.shape[0]
        elif theta.shape[0] != D_ref:
            raise RuntimeError(
                f"Dim mismatch: {model_paths[0]} has D={D_ref}, "
                f"but {p} has D={theta.shape[0]}"
            )
        thetas.append(theta)
        names.append(p.name)

    assert D_ref is not None
    D = D_ref
    n_models = len(thetas)

    print(f"\n[Info] All models have dimension D={D}. eps={args.eps}")

    # Compute supports and basic sparsity stats
    supports: List[np.ndarray] = []
    nnz_list: List[int] = []
    for name, theta in zip(names, thetas):
        s = get_support(theta, eps=args.eps)
        supports.append(s)
        nnz = int(s.size)
        nnz_list.append(nnz)
        nnz_ratio = nnz / D if D > 0 else float("nan")
        print(f"  {name}: nnz={nnz}, nnz_ratio={nnz_ratio:.4f}")

    if n_models < 2:
        print("\n[Warn] Only one model provided; pairwise comparison requires >=2 models.")
        return

    # Pairwise comparisons
    rows: List[Dict[str, Any]] = []
    print("\n[Pairwise similarities]")
    for i in range(n_models):
        for j in range(i + 1, n_models):
            s1, s2 = supports[i], supports[j]
            jacc, ov1, ov2, n1, n2, ni = jaccard_and_overlap(s1, s2)
            row: Dict[str, Any] = {
                "model_i": names[i],
                "model_j": names[j],
                "jaccard": jacc,
                "overlap_i": ov1,
                "overlap_j": ov2,
                "nnz_i": n1,
                "nnz_j": n2,
                "nnz_intersection": ni,
            }
            if args.cosine:
                cos = cosine_similarity(thetas[i], thetas[j])
                row["cosine"] = cos
            rows.append(row)

    # Optionally restrict printed output to top-K neighbors per model by Jaccard
    if args.topk > 0:
        # build adjacency list per model index
        by_i: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {i: [] for i in range(n_models)}
        for r in rows:
            i = names.index(r["model_i"])
            j = names.index(r["model_j"])
            by_i[i].append((j, r))

        for i in range(n_models):
            pairs = by_i[i]
            if not pairs:
                continue
            pairs_sorted = sorted(pairs, key=lambda x: (x[1]["jaccard"] if x[1]["jaccard"] == x[1]["jaccard"] else -1.0), reverse=True)
            print(f"\n[Top-{args.topk} neighbors for {names[i]} by Jaccard]")
            for _, r in pairs_sorted[: args.topk]:
                line = (
                    f"{r['model_i']} vs {r['model_j']}: "
                    f"J={r['jaccard']:.3f} "
                    f"(overlap_i={r['overlap_i']:.3f}, overlap_j={r['overlap_j']:.3f}, "
                    f"nnz_i={r['nnz_i']}, nnz_j={r['nnz_j']}, inter={r['nnz_intersection']})"
                )
                if args.cosine and "cosine" in r:
                    line += f", cos={r['cosine']:.3f}"
                print(line)
    else:
        # print all pairs
        for r in rows:
            line = (
                f"{r['model_i']} vs {r['model_j']}: "
                f"J={r['jaccard']:.3f} "
                f"(overlap_i={r['overlap_i']:.3f}, overlap_j={r['overlap_j']:.3f}, "
                f"nnz_i={r['nnz_i']}, nnz_j={r['nnz_j']}, inter={r['nnz_intersection']})"
            )
            if args.cosine and "cosine" in r:
                line += f", cos={r['cosine']:.3f}"
            print(line)

    # Optional CSV output
    if args.out_csv:
        fieldnames = [
            "model_i",
            "model_j",
            "jaccard",
            "overlap_i",
            "overlap_j",
            "nnz_i",
            "nnz_j",
            "nnz_intersection",
        ]
        if args.cosine:
            fieldnames.append("cosine")
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"\n[Done] Wrote {len(rows)} pairwise rows to {out_path}")


if __name__ == "__main__":
    main()

