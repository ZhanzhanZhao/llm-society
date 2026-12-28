# build_train_dataset.py
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch


FNAME_RE = re.compile(r"^(?P<line>\d+)_(?P<label>[01])_(?P<T>\d+)\.pt$")


def parse_fname(name: str) -> Tuple[int, int, int]:
    """
    filename: line_label_T.pt  e.g., 163_1_3.pt
    returns: (line_no, sample_label, T_from_name)
    """
    m = FNAME_RE.match(name)
    if not m:
        raise ValueError(f"Bad filename format: {name}")
    return int(m.group("line")), int(m.group("label")), int(m.group("T"))


def list_pt_files(in_dir: str) -> List[Path]:
    p = Path(in_dir)
    files = [x for x in p.iterdir() if x.is_file() and x.suffix == ".pt"]
    # 只保留符合命名规范的
    ok = []
    for f in files:
        if FNAME_RE.match(f.name):
            ok.append(f)
    ok.sort(key=lambda x: parse_fname(x.name)[0])  # 按 line_no 排序
    return ok


def mean_aggregate_one(cett: torch.Tensor, token_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    cett: [T, D], token_labels: [T] (0/1)
    returns:
      x_answer: [D] mean over labels==1
      x_other : [D] mean over labels==0
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    if token_labels.ndim != 1 or token_labels.shape[0] != cett.shape[0]:
        raise ValueError(f"labels must be [T], got {tuple(token_labels.shape)} vs T={cett.shape[0]}")

    # 统一到 bool mask
    ans_mask = (token_labels.to(torch.int64) == 1)
    oth_mask = ~ans_mask

    if ans_mask.sum().item() == 0:
        raise ValueError("answer_mask is empty (no token labeled as answer).")
    if oth_mask.sum().item() == 0:
        raise ValueError("other_mask is empty (all tokens are answer).")

    x_ans = cett[ans_mask].mean(dim=0)
    x_oth = cett[oth_mask].mean(dim=0)
    return x_ans, x_oth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True, help="directory containing per-sample .pt files")
    ap.add_argument("--out_pt", type=str, required=True, help="output dataset .pt path")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"],
                    help="feature storage dtype")
    ap.add_argument("--use_memmap", action="store_true", default=True,
                    help="use numpy.memmap to avoid RAM blow-up (recommended)")
    ap.add_argument("--no_memmap", action="store_false", dest="use_memmap")

    ap.add_argument("--tmp_dir", type=str, default="./tmp_memmap",
                    help="where to place memmap temporary arrays")
    args = ap.parse_args()

    files = list_pt_files(args.in_dir)
    if len(files) == 0:
        raise RuntimeError(f"No .pt files found in {args.in_dir} with name format line_label_T.pt")

    # ---- 第一遍：探测 D、统计 N ----
    # 每个文件产生两条样本（answer + other）
    first = torch.load(str(files[0]), map_location="cpu")
    c0 = first["cett"]
    if isinstance(c0, np.ndarray):
        c0 = torch.from_numpy(c0)
    if c0.ndim != 2:
        raise RuntimeError(f"cett in {files[0].name} must be [T,D], got {tuple(c0.shape)}")
    D = int(c0.shape[1])

    N_files = len(files)
    N_rows = 2 * N_files  # answer+other

    feat_dtype = np.float16 if args.dtype == "fp16" else np.float32

    print(f"[Info] found {N_files} files -> {N_rows} rows; D={D}; dtype={args.dtype}; memmap={args.use_memmap}")

    # ---- 分配存储 ----
    out_pt_path = Path(args.out_pt)
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)

    if args.use_memmap:
        tmp_dir = Path(args.tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        X_path = tmp_dir / "X.memmap"
        y_path = tmp_dir / "y.memmap"
        kind_path = tmp_dir / "kind.memmap"
        line_path = tmp_dir / "line.memmap"

        X = np.memmap(str(X_path), mode="w+", dtype=feat_dtype, shape=(N_rows, D))
        y = np.memmap(str(y_path), mode="w+", dtype=np.int64, shape=(N_rows,))
        kind = np.memmap(str(kind_path), mode="w+", dtype=np.int64, shape=(N_rows,))  # 1=answer, 0=other
        line_no = np.memmap(str(line_path), mode="w+", dtype=np.int64, shape=(N_rows,))
    else:
        X = np.zeros((N_rows, D), dtype=feat_dtype)
        y = np.zeros((N_rows,), dtype=np.int64)
        kind = np.zeros((N_rows,), dtype=np.int64)
        line_no = np.zeros((N_rows,), dtype=np.int64)

    # ---- 第二遍：逐文件聚合填充 ----
    row = 0
    for f in files:
        ln, sample_label, T_name = parse_fname(f.name)
        obj = torch.load(str(f), map_location="cpu")

        cett = obj["cett"]
        labels = obj["labels"]

        if isinstance(cett, np.ndarray):
            cett = torch.from_numpy(cett)
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)

        # 基本校验（不做“保护”，但形状必须对）
        if cett.ndim != 2 or cett.shape[1] != D:
            raise RuntimeError(f"{f.name}: cett shape mismatch, got {tuple(cett.shape)}, expected [T,{D}]")
        if labels.ndim != 1 or labels.shape[0] != cett.shape[0]:
            raise RuntimeError(f"{f.name}: labels shape mismatch, got {tuple(labels.shape)} vs T={cett.shape[0]}")
        if int(cett.shape[0]) != T_name:
            # 不强制报错，只提示：你可能后面改过 tokenization 或保存逻辑
            print(f"[Warn] {f.name}: T in name={T_name}, but tensor T={int(cett.shape[0])}")

        x_ans, x_oth = mean_aggregate_one(cett, labels)

        # 转 numpy 写入（按设定 dtype）
        X[row, :] = x_ans.to(torch.float16 if feat_dtype == np.float16 else torch.float32).cpu().numpy()
        y[row] = int(sample_label)        # answer 的 y = 样本级 label
        kind[row] = 1
        line_no[row] = ln
        row += 1

        X[row, :] = x_oth.to(torch.float16 if feat_dtype == np.float16 else torch.float32).cpu().numpy()
        y[row] = 0                        # other 的 y 恒为 0（非对称标注）
        kind[row] = 0
        line_no[row] = ln
        row += 1

        if row % 200 == 0:
            print(f"[Progress] filled {row}/{N_rows} rows...")

    assert row == N_rows

    # ---- 保存为 .pt（训练直接 torch.load）----
    X_t = torch.from_numpy(np.array(X, copy=False))  # memmap -> tensor view
    y_t = torch.from_numpy(np.array(y, copy=False))
    kind_t = torch.from_numpy(np.array(kind, copy=False))
    line_t = torch.from_numpy(np.array(line_no, copy=False))

    torch.save(
        {
            "X": X_t,          # [2N, D]
            "y": y_t,          # [2N]
            "kind": kind_t,    # [2N] 1=answer,0=other
            "line_no": line_t, # [2N] 方便你回溯原 jsonl 行
        },
        str(out_pt_path),
    )

    print(f"[Done] saved dataset to {out_pt_path}")
    print(f"       X: {tuple(X_t.shape)} dtype={X_t.dtype}")
    print(f"       y: {tuple(y_t.shape)}  pos={int((y_t==1).sum())} neg={int((y_t==0).sum())}")


if __name__ == "__main__":
    main()