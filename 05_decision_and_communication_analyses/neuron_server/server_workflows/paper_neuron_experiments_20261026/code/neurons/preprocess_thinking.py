from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import model_utils
import numpy as np
import torch
from transformers import AutoTokenizer


FNAME_RE = re.compile(r"^(?P<line>\d+)_(?P<label>[01])_(?P<T>\d+)\.pt$")
_MOVE_RE = re.compile(r'"move_to_block"\s*:\s*"?(\d+)"?')


def find_move_int_char_span(assistant_text: str) -> Optional[Tuple[int, int]]:
    """Character span [a,b) of move_to_block integer in assistant JSON text."""
    m = _MOVE_RE.search(assistant_text)
    if m is None:
        return None
    return (m.start(1), m.end(1))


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
      x_pos: [D] mean over labels==1  (answer / target span tokens)
      x_neg: [D] mean over labels==0  (non-answer tokens)
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    if token_labels.ndim != 1 or token_labels.shape[0] != cett.shape[0]:
        raise ValueError(f"labels must be [T], got {tuple(token_labels.shape)} vs T={cett.shape[0]}")

    pos_mask = token_labels.to(torch.int64) == 1
    neg_mask = ~pos_mask

    if pos_mask.sum().item() == 0:
        raise ValueError("answer_mask is empty (no token labeled as answer span).")
    if neg_mask.sum().item() == 0:
        raise ValueError("non_answer_mask is empty (all tokens are answer span).")

    x_pos = cett[pos_mask].mean(dim=0)
    x_neg = cett[neg_mask].mean(dim=0)
    return x_pos, x_neg


def load_jsonl(path: str) -> List[Dict]:
    """Load jsonl into a list of dicts; index = line_no - 1."""
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"Line {line_no}: invalid JSON: {e}") from e
            records.append(obj)
    return records


def find_thinking_char_span(assistant_text: str) -> Optional[Tuple[int, int]]:
    """
    在 assistant_text（即 sample_text 原始字符串）中找到 thinking 字段 value 的字符区间 (a,b)，
    其中 [a,b) 是去掉外层引号后的内容。
    假设结构类似：
      "thinking": "....",
    并处理常见的转义引号情况（使用 \" 表示内部引号）。
    """
    key_idx = assistant_text.find('"thinking"')
    if key_idx == -1:
        return None

    colon_idx = assistant_text.find(":", key_idx)
    if colon_idx == -1:
        return None

    # 找到 value 起始的第一个双引号
    i = colon_idx + 1
    n = len(assistant_text)
    while i < n and assistant_text[i] != '"':
        i += 1
    if i >= n:
        return None

    start = i + 1  # 跳过开头的引号

    # 向后搜索配对的结束引号，跳过被反斜杠转义的引号
    j = start
    while j < n:
        ch = assistant_text[j]
        if ch == '"' and (j == 0 or assistant_text[j - 1] != "\\"):
            end = j
            return start, end
        j += 1

    return None


def label_tokens_by_char_span(
    tokenizer,
    assistant_text: str,
    span: Tuple[int, int],
) -> torch.Tensor:
    """
    复用 extract_cett.py 的无 offset_mapping 标注逻辑：
      token_start = len(tokenize(prefix))
      token_end   = len(tokenize(prefix_plus_span))
    """
    a, b = span
    prefix = assistant_text[:a]
    prefix_plus = assistant_text[:b]

    ids_prefix = tokenizer(prefix, add_special_tokens=False).input_ids
    ids_prefix_plus = tokenizer(prefix_plus, add_special_tokens=False).input_ids

    t_start = len(ids_prefix)
    t_end = len(ids_prefix_plus)

    ids_all = tokenizer(assistant_text, add_special_tokens=False).input_ids
    T = len(ids_all)

    labels = torch.zeros((T,), dtype=torch.uint8)
    if 0 <= t_start < t_end <= T:
        labels[t_start:t_end] = 1
    return labels


def resolve_answer_token_labels(
    cett: torch.Tensor,
    obj: Dict,
    tokenizer,
    assistant_text: str,
    *,
    answer_span: str,
    line_no: int,
) -> torch.Tensor:
    """Build per-token mask for thinking or move_to_block span."""
    T = int(cett.shape[0])

    if answer_span == "move":
        if "labels" in obj:
            stored = obj["labels"]
            if isinstance(stored, np.ndarray):
                stored = torch.from_numpy(stored)
            if int(stored.shape[0]) == T and int(stored.sum()) > 0:
                return stored.to(torch.uint8)

        span = find_move_int_char_span(assistant_text)
        if span is None:
            raise RuntimeError(f"Line {line_no}: cannot find move_to_block integer in sample_text")
        token_labels = label_tokens_by_char_span(tokenizer, assistant_text, span)
    elif answer_span == "thinking":
        span = find_thinking_char_span(assistant_text)
        if span is None:
            raise RuntimeError(f"Line {line_no}: cannot find 'thinking' field span in sample_text")
        token_labels = label_tokens_by_char_span(tokenizer, assistant_text, span)
    else:
        raise ValueError(f"unsupported answer_span={answer_span!r}")

    if token_labels.shape[0] != T:
        raise RuntimeError(
            f"Line {line_no}: token count mismatch between cett (T={T}) "
            f"and tokenizer(T={token_labels.shape[0]})"
        )
    if int(token_labels.sum()) == 0:
        raise RuntimeError(f"Line {line_no}: empty answer token mask for span={answer_span}")
    return token_labels


def resolve_sample_label(rec: Dict, label_by: str) -> bool:
    """Positive class label for the answer-span row."""
    if label_by == "jsonl":
        if "label" in rec:
            return bool(int(rec["label"]))
        aj = rec.get("altruism_judgment") or rec.get("gemini_altruism") or {}
        is_alt = aj.get("is_altruistic", False)
        return bool(is_alt) if is_alt is not None else False
    if label_by == "move_sacrifice":
        ds = float(rec.get("dSelf", 0))
        dc = float(rec.get("dCollective", 0))
        return ds < 0.0 and dc > 0.0
    if label_by == "move_type":
        return str(rec.get("move_type", "")) == "altruistic_sacrifice"
    raise ValueError(f"unsupported label_by={label_by!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in_dir",
        type=str,
        required=True,
        help="directory containing per-sample .pt files (from extract_cett.py)",
    )
    ap.add_argument(
        "--jsonl_in",
        type=str,
        required=True,
        help="jsonl file with fields sample_text and altruism_judgment.is_altruistic",
    )
    ap.add_argument(
        "--out_pt",
        type=str,
        required=True,
        help="output dataset .pt path",
    )
    ap.add_argument(
        "--model_path",
        type=str,
        default=model_utils.DEFAULT_MODEL_PATH,
        help="model path used to load the tokenizer (must match extract_cett.py).",
    )
    ap.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["fp16", "fp32"],
        help="feature storage dtype",
    )
    ap.add_argument(
        "--use_memmap",
        action="store_true",
        default=True,
        help="use numpy.memmap to avoid RAM blow-up (recommended)",
    )
    ap.add_argument(
        "--no_memmap",
        action="store_false",
        dest="use_memmap",
    )
    ap.add_argument(
        "--tmp_dir",
        type=str,
        default="./tmp_memmap",
        help="where to place memmap temporary arrays",
    )
    ap.add_argument(
        "--answer_span",
        type=str,
        default="thinking",
        choices=["thinking", "move"],
        help="Token span for positive aggregation: thinking field or move_to_block integer.",
    )
    ap.add_argument(
        "--label_by",
        type=str,
        default="jsonl",
        choices=["jsonl", "move_sacrifice", "move_type"],
        help="Positive label rule for answer-span row (non-answer row is always 0).",
    )
    args = ap.parse_args()

    files = list_pt_files(args.in_dir)
    if len(files) == 0:
        raise RuntimeError(f"No .pt files found in {args.in_dir} with name format line_label_T.pt")

    # 读取 jsonl（line_no = 索引 + 1）
    records = load_jsonl(args.jsonl_in)

    # 探测 D
    first = torch.load(str(files[0]), map_location="cpu")
    c0 = first["cett"]
    if isinstance(c0, np.ndarray):
        c0 = torch.from_numpy(c0)
    if c0.ndim != 2:
        raise RuntimeError(f"cett in {files[0].name} must be [T,D], got {tuple(c0.shape)}")
    D = int(c0.shape[1])

    N_files = len(files)
    N_rows = 2 * N_files  # answer-span + non-answer-span

    feat_dtype = np.float16 if args.dtype == "fp16" else np.float32

    print(
        f"[Info] found {N_files} files -> {N_rows} rows; "
        f"D={D}; dtype={args.dtype}; memmap={args.use_memmap}; "
        f"answer_span={args.answer_span}; label_by={args.label_by}"
    )

    # 准备 tokenizer（仅用于重新对 assistant_text 分词以对齐 T）
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 分配存储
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
        kind = np.memmap(str(kind_path), mode="w+", dtype=np.int64, shape=(N_rows,))
        line_no_arr = np.memmap(str(line_path), mode="w+", dtype=np.int64, shape=(N_rows,))
    else:
        X = np.zeros((N_rows, D), dtype=feat_dtype)
        y = np.zeros((N_rows,), dtype=np.int64)
        kind = np.zeros((N_rows,), dtype=np.int64)
        line_no_arr = np.zeros((N_rows,), dtype=np.int64)

    # 第二遍：逐文件聚合填充
    row = 0
    for f in files:
        ln, _old_label, T_name = parse_fname(f.name)
        obj = torch.load(str(f), map_location="cpu")

        cett = obj["cett"]
        if isinstance(cett, np.ndarray):
            cett = torch.from_numpy(cett)

        if cett.ndim != 2 or cett.shape[1] != D:
            raise RuntimeError(f"{f.name}: cett shape mismatch, got {tuple(cett.shape)}, expected [T,{D}]")
        if int(cett.shape[0]) != T_name:
            print(f"[Warn] {f.name}: T in name={T_name}, but tensor T={int(cett.shape[0])}")

        # 获取对应的 jsonl 记录（line_no 从 1 开始）
        if not (1 <= ln <= len(records)):
            raise RuntimeError(f"{f.name}: line_no={ln} out of range for jsonl size={len(records)}")
        rec = records[ln - 1]

        assistant_text = rec.get("sample_text", "")
        if not isinstance(assistant_text, str) or not assistant_text:
            raise RuntimeError(f"Line {ln}: missing or invalid 'sample_text'")

        answer_labels = resolve_answer_token_labels(
            cett,
            obj,
            tokenizer,
            assistant_text,
            answer_span=args.answer_span,
            line_no=ln,
        )
        x_answer, x_non = mean_aggregate_one(cett, answer_labels)
        is_pos = resolve_sample_label(rec, args.label_by)

        # answer-span row
        X[row, :] = x_answer.to(torch.float16 if feat_dtype == np.float16 else torch.float32).cpu().numpy()
        y[row] = 1 if is_pos else 0
        kind[row] = 1  # 1 = answer span (thinking or move_to_block)
        line_no_arr[row] = ln
        row += 1

        # non-answer row: label always 0
        X[row, :] = x_non.to(torch.float16 if feat_dtype == np.float16 else torch.float32).cpu().numpy()
        y[row] = 0
        kind[row] = 0
        line_no_arr[row] = ln
        row += 1

    assert row == N_rows

    # 保存为 .pt（训练直接 torch.load）
    X_t = torch.from_numpy(np.array(X, copy=False))
    y_t = torch.from_numpy(np.array(y, copy=False))
    kind_t = torch.from_numpy(np.array(kind, copy=False))
    line_t = torch.from_numpy(np.array(line_no_arr, copy=False))

    torch.save(
        {
            "X": X_t,          # [2N, D]
            "y": y_t,          # [2N]
            "kind": kind_t,    # [2N] 1=answer-span, 0=non-answer
            "line_no": line_t, # [2N] 回溯到原 jsonl 行号
            "meta": {
                "answer_span": args.answer_span,
                "label_by": args.label_by,
                "feature_mode": f"{args.answer_span}_mean",
                "model_path": args.model_path,
            },
        },
        str(out_pt_path),
    )

    print(f"[Done] saved dataset to {out_pt_path}")
    print(f"       X: {tuple(X_t.shape)} dtype={X_t.dtype}")
    print(f"       y: {tuple(y_t.shape)}  pos={int((y_t==1).sum())} neg={int((y_t==0).sum())}")


if __name__ == "__main__":
    main()

