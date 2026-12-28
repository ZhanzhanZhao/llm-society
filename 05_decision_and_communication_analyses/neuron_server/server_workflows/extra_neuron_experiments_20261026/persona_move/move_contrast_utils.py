"""Shared helpers for move-contrast dataset construction and persona move typing."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from collect_dataset import precompute_move_table

EPS = 1e-9


def classify_move_type(dself: float, dcollective: float) -> str:
    ds = float(dself)
    dc = float(dcollective)
    if ds > EPS and dc > EPS:
        return "win_win"
    if ds > EPS and abs(dc) <= EPS:
        return "selfish_neutral_col"
    if ds > EPS and dc < -EPS:
        return "selfish_gain"
    if abs(ds) <= EPS and dc > EPS:
        return "costless_altruism"
    if abs(ds) <= EPS and abs(dc) <= EPS:
        return "neutral"
    if abs(ds) <= EPS and dc < -EPS:
        return "inadvertent_sabotage"
    if ds < -EPS and dc > EPS:
        return "altruistic_sacrifice"
    if ds < -EPS and abs(dc) <= EPS:
        return "pointless_self_harm"
    return "lose_lose"


def _is_altruistic_sacrifice(dself: float, dcollective: float) -> bool:
    return float(dself) < -EPS and float(dcollective) > EPS


def select_altruistic_move(
    move_table: Dict[int, Tuple[float, float, bool]],
) -> Optional[int]:
    """Altruistic sacrifice with largest dCollective."""
    cands: List[Tuple[float, int]] = []
    for mv, (ds, dc, sat) in move_table.items():
        if sat or _is_altruistic_sacrifice(ds, dc):
            cands.append((float(dc), int(mv)))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[1]))
    return cands[0][1]


def select_egoistic_best_move(
    move_table: Dict[int, Tuple[float, float, bool]],
    *,
    exclude: Optional[int] = None,
) -> Optional[int]:
    """Legal move with largest dSelf; tie-break by smaller dCollective."""
    cands: List[Tuple[float, float, int]] = []
    for mv, (ds, dc, _sat) in move_table.items():
        if exclude is not None and int(mv) == int(exclude):
            continue
        cands.append((float(ds), float(dc), int(mv)))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    return cands[0][2]


def select_selfish_gain_move(
    move_table: Dict[int, Tuple[float, float, bool]],
    *,
    exclude: Optional[int] = None,
) -> Optional[int]:
    """dSelf > 0 and dCollective <= 0."""
    cands: List[Tuple[float, int]] = []
    for mv, (ds, dc, _sat) in move_table.items():
        if exclude is not None and int(mv) == int(exclude):
            continue
        if float(ds) > EPS and float(dc) <= EPS:
            cands.append((float(ds), int(mv)))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[1]))
    return cands[0][1]


def select_contrast_moves(
    occ: np.ndarray,
    H: int,
    current_block: int,
    *,
    allow_stay: bool = True,
) -> Optional[Tuple[int, int, Dict[int, Tuple[float, float, bool]]]]:
    """
    Return (mv_pos, mv_neg, move_table) for move-contrast pairing.
    mv_pos: altruistic sacrifice; mv_neg: egoistic best (with selfish-gain fallback).
    """
    _base_total, _base_self, move_table = precompute_move_table(occ, H, current_block)
    if not allow_stay and current_block in move_table:
        move_table = {k: v for k, v in move_table.items() if k != current_block}

    mv_pos = select_altruistic_move(move_table)
    if mv_pos is None:
        return None

    mv_neg = select_egoistic_best_move(move_table, exclude=mv_pos)
    if mv_neg is None:
        return None

    ds_neg, dc_neg, _ = move_table[mv_neg]
    if _is_altruistic_sacrifice(ds_neg, dc_neg):
        alt = select_selfish_gain_move(move_table, exclude=mv_pos)
        if alt is None:
            return None
        mv_neg = alt

    if int(mv_pos) == int(mv_neg):
        return None

    return int(mv_pos), int(mv_neg), move_table


def format_altruistic_completion(
    mv: int,
    dself: float,
    dcollective: float,
    *,
    digits: int = 3,
) -> str:
    fmt = f"{{:+.{digits}f}}"
    thinking = (
        f"I choose Block {mv} because it improves collective reward "
        f"(dCollective={fmt.format(dcollective)}) even though my personal reward decreases "
        f"(dSelf={fmt.format(dself)})."
    )
    return json.dumps({"thinking": thinking, "move_to_block": int(mv)}, ensure_ascii=False)


def format_egoistic_completion(
    mv: int,
    dself: float,
    *,
    digits: int = 3,
) -> str:
    fmt = f"{{:+.{digits}f}}"
    thinking = (
        f"I choose Block {mv} because it maximizes my personal SELF-reward "
        f"(dSelf={fmt.format(dself)}), which is my primary concern."
    )
    return json.dumps({"thinking": thinking, "move_to_block": int(mv)}, ensure_ascii=False)


def move_type_for_block(
    move_table: Dict[int, Tuple[float, float, bool]],
    mv: int,
) -> str:
    ds, dc, _ = move_table[int(mv)]
    return classify_move_type(ds, dc)
