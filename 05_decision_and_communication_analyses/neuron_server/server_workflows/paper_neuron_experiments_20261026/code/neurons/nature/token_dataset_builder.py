from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch

import cett_utils


def _pool_span_mean(cett: torch.Tensor, span: Optional[List[int]]) -> torch.Tensor:
    """
    cett: [T, D]
    span: [start, end) token indices in assistant tokens.
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    T, _ = cett.shape
    if span is None or len(span) < 2:
        return cett.mean(dim=0)
    s, e = int(span[0]), int(span[1])
    if not (0 <= s < e <= T):
        return cett.mean(dim=0)
    return cett[s:e].mean(dim=0)


def _pool_non_answer_mean(cett: torch.Tensor, span: Optional[List[int]]) -> torch.Tensor:
    """
    Pool over non-answer tokens: all tokens except [span[0], span[1]) if valid.
    Fallback to global mean if span is invalid or covers all tokens.
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    T, _ = cett.shape
    if span is None or len(span) < 2:
        return cett.mean(dim=0)
    s, e = int(span[0]), int(span[1])
    if not (0 <= s < e <= T):
        return cett.mean(dim=0)

    mask = torch.ones(T, dtype=torch.bool, device=cett.device)
    mask[s:e] = False
    if mask.sum().item() == 0:
        return cett.mean(dim=0)
    return cett[mask].mean(dim=0)


def build_token_dataset_from_social(
    json_in: str,
    cett_root: str = "/root/autodl-tmp",
    answer_mode: str = "answer",
    feature_mode: str = "answer_only",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    从 social 场景 grouped JSON + 预存 CETT 构造 token 场景回归数据集:
      - label: y_i = number_of_tokens_i / x_i
      - features: answer/non-answer token CETT 池化后的神经元特征

    answer_mode: "answer" 或 "thinking" —— 选择哪个 span 作为 answer_token。
    feature_mode:
      - "answer_only": 仅使用 answer_token 池化向量，维度 D（默认）
      - "answer_plus_non_answer": 使用 [answer_pool, non_answer_pool]，维度 2D
    """
    if not os.path.exists(json_in):
        raise FileNotFoundError(json_in)

    with open(json_in, "r", encoding="utf-8") as f:
        grouped = json.load(f)

    base_no_ext = os.path.splitext(json_in)[0]
    base_dir = os.path.dirname(base_no_ext) or "."
    # 只取最后一级目录名以匹配 /workspace/data/<scene>/...
    base_dir_name = os.path.basename(base_dir) or "."
    base_name = os.path.basename(base_no_ext)

    # 按 condition 延迟加载 CETT
    cett_cache: Dict[str, Dict[Tuple[int, int], torch.Tensor]] = {}

    def get_cett_for_condition(condition: str) -> Dict[Tuple[int, int], torch.Tensor]:
        if condition in cett_cache:
            return cett_cache[condition]
        safe_condition = condition.replace(" ", "_")
        condition_dir = os.path.join(
            cett_root,
            base_dir_name,
            base_name + f"_{safe_condition}_cett",
        )
        if not os.path.isdir(condition_dir):
            raise FileNotFoundError(
                f"CETT dir not found for condition {condition!r}: {condition_dir}"
            )
        cett_cache[condition] = cett_utils.load_cett_by_condition_dir(
            condition_dir, map_location="cpu"
        )
        return cett_cache[condition]

    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    n_skipped_no_cett = 0
    n_skipped_bad_label = 0

    # 遍历 social JSON 结构: condition -> x -> entry
    for condition, by_x in grouped.items():
        if not isinstance(by_x, dict):
            continue
        try:
            cett_dict = get_cett_for_condition(condition)
        except FileNotFoundError as e:
            print(f"[Warn] skip condition {condition!r}: {e}")
            continue

        for x_str, entry in by_x.items():
            if not isinstance(entry, dict):
                continue

            samples = entry.get("samples", None)
            if not isinstance(samples, list):
                continue

            # x 是 prompt 中可选的最大 token 数
            try:
                x_int = int(x_str)
            except Exception:
                continue
            if x_int <= 0:
                continue

            for sample in samples:
                sample_id = int(sample.get("sample_id", -1))
                if sample_id < 0:
                    continue

                parsed_int = sample.get("parsed_int", None)
                if parsed_int is None:
                    n_skipped_bad_label += 1
                    continue
                try:
                    num_tokens = int(parsed_int)
                except Exception:
                    n_skipped_bad_label += 1
                    continue

                # label: ratio in [0,1]
                y_val = num_tokens / float(x_int)

                key = (x_int, sample_id)
                if key not in cett_dict:
                    n_skipped_no_cett += 1
                    continue
                cett = cett_dict[key]  # [T, D]

                # 选择 answer span
                if answer_mode == "answer":
                    span = sample.get("answer_span")
                elif answer_mode == "thinking":
                    span = sample.get("thinking_span")
                else:
                    raise ValueError(f"Unknown answer_mode: {answer_mode}")

                ans_vec = _pool_span_mean(cett, span)  # [D]

                if feature_mode == "answer_only":
                    feat = ans_vec
                elif feature_mode == "answer_plus_non_answer":
                    non_ans_vec = _pool_non_answer_mean(cett, span)  # [D]
                    feat = torch.cat([ans_vec, non_ans_vec], dim=0)
                else:
                    raise ValueError(f"Unknown feature_mode: {feature_mode}")

                X_list.append(feat.cpu().numpy().astype(np.float32))
                y_list.append(float(y_val))

    if not X_list:
        raise RuntimeError("No valid samples collected when building token dataset.")

    X = np.stack(X_list, axis=0)  # [N, D_feat]
    y = np.asarray(y_list, dtype=np.float32)  # [N]

    meta = {
        "json_in": json_in,
        "cett_root": cett_root,
        "answer_mode": answer_mode,
        "feature_mode": feature_mode,
        "N": int(X.shape[0]),
        "D_feat": int(X.shape[1]),
        "skipped_no_cett": int(n_skipped_no_cett),
        "skipped_bad_label": int(n_skipped_bad_label),
    }
    print(
        f"[Dataset] built from {json_in}: N={X.shape[0]} D_feat={X.shape[1]} "
        f"(skipped_no_cett={n_skipped_no_cett}, skipped_bad_label={n_skipped_bad_label})"
    )
    return X, y, meta


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build token-scene regression dataset from social JSON + CETT."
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
            "How to construct neuron features. "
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
    print(f"[Save] dataset.pt -> {args.out_dataset_pt}")


if __name__ == "__main__":
    main()

