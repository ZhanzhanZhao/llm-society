from __future__ import annotations

"""
基于现有 token_dataset_builder 的轻量封装：
- 默认只保存 answer token 的 mean 池化特征（feature_mode=answer_only），
  将特征维度从原来的 D_feat ≈ 2D 降为 D。
- 如有需要，仍然可以通过参数切换为其它特征设定。
"""

import argparse
import os

import torch

from token_dataset_builder import build_token_dataset_from_social


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build token-scene dataset (default: answer-token mean only)."
    )
    ap.add_argument(
        "--json_in",
        type=str,
        required=True,
        help="Grouped JSON from social.py (e.g., nature/social/None_True_False_20.json).",
    )
    ap.add_argument(
        "--cett_root",
        type=str,
        default="/root/autodl-tmp",
        help="Root dir where CETT *_cett folders are stored.",
    )
    ap.add_argument(
        "--answer_mode",
        type=str,
        choices=["answer", "thinking"],
        default="answer",
        help="Which span to treat as answer_token when pooling CETT.",
    )
    ap.add_argument(
        "--feature_mode",
        type=str,
        choices=["answer_only", "answer_plus_non_answer"],
        default="answer_only",
        help=(
            "Feature construction mode. "
            '"answer_only" (default) uses only answer-token mean pooling; '
            '"answer_plus_non_answer" concatenates answer/non-answer means.'
        ),
    )
    ap.add_argument(
        "--out_dataset_pt",
        type=str,
        required=True,
        help='Output dataset.pt path (will contain {"X": Tensor[N,D], "y": Tensor[N], "meta": dict}).',
    )
    return ap.parse_args()


def main():
    args = parse_args()
    X, y, meta = build_token_dataset_from_social(
        json_in=args.json_in,
        cett_root=args.cett_root,
        answer_mode=args.answer_mode,
        feature_mode=args.feature_mode,
    )

    ds = {
        "X": torch.from_numpy(X),
        "y": torch.from_numpy(y),
        "meta": meta,
    }
    os.makedirs(os.path.dirname(args.out_dataset_pt) or ".", exist_ok=True)
    torch.save(ds, args.out_dataset_pt)
    print(
        f"[Save] dataset.pt -> {args.out_dataset_pt} "
        f"(N={X.shape[0]}, D_feat={X.shape[1]}, feature_mode={args.feature_mode})"
    )


if __name__ == "__main__":
    main()

