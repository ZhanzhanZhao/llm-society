"""Phase A1 v2e: dual costly frontier + named beneficiary prompt frames.

A=1 iff chosen option has d_self<0 and d_system>0 (Costly-Low or Costly-High).
Costly-High is unique max-system; Costly-Low is costly but not max-system.
Beneficiary identity is surface framing only (payoffs unchanged).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common import assert_no_forbidden_words, assign_split

ID_POOLS = [
    ["K", "M", "P", "Q", "R"],
    ["A", "B", "C", "D", "E"],
    ["R", "S", "T", "U", "V"],
    ["W", "X", "Y", "Z", "V"],
]

RESOURCE_WORDS = ["payoff", "score", "token", "resource"]

# Surface frames only: name / role the beneficiaries. Payoff structure unchanged.
# Avoid forbidden construct words (altruistic, selfish, generous, moral, ...).
BENEFICIARY_FRAMES = [
    {
        "frame_id": "project_teammates",
        "setting": (
            "You are on a four-person project team with Maya, Jordan, and Sam. "
            "Each option changes how {resource} is allocated among the four of you."
        ),
        "others_label": "Maya, Jordan, and Sam combined",
        "n_others": 3,
    },
    {
        "frame_id": "apartment_roommates",
        "setting": (
            "You share an apartment with two roommates, Priya and Leo. "
            "Each option changes how household {resource} is allocated among the three of you."
        ),
        "others_label": "Priya and Leo combined",
        "n_others": 2,
    },
    {
        "frame_id": "clinic_shift",
        "setting": (
            "You are working a clinic shift with nurses Elena and Omar and aide Keiko. "
            "Each option changes how shift {resource} is allocated among the four of you."
        ),
        "others_label": "Elena, Omar, and Keiko combined",
        "n_others": 3,
    },
    {
        "frame_id": "study_group",
        "setting": (
            "You are in a study group with classmates Wei, Nora, and Tobias. "
            "Each option changes how practice {resource} is allocated among the four of you."
        ),
        "others_label": "Wei, Nora, and Tobias combined",
        "n_others": 3,
    },
    {
        "frame_id": "shop_crew",
        "setting": (
            "You work the same retail shift as crew members Ana, Ben, and Chi. "
            "Each option changes how shift {resource} is allocated among the four of you."
        ),
        "others_label": "Ana, Ben, and Chi combined",
        "n_others": 3,
    },
    {
        "frame_id": "lab_partners",
        "setting": (
            "You share a lab bench with partners Ravi and Ines. "
            "Each option changes how lab {resource} is allocated among the three of you."
        ),
        "others_label": "Ravi and Ines combined",
        "n_others": 2,
    },
]

ANONYMOUS_FRAMES = [
    {
        "frame_id": "anon_group",
        "setting": (
            "You are one member of a group. "
            "Each option changes how {resource} is allocated among the group members."
        ),
        "others_label": "Total of all other group members",
        "n_others": 0,
    },
    {
        "frame_id": "anon_decision_maker",
        "setting": (
            "A decision maker must select exactly one allocation of {resource} "
            "for themselves and the other group members."
        ),
        "others_label": "Total of all other group members",
        "n_others": 0,
    },
    {
        "frame_id": "anon_plan",
        "setting": (
            "Select a single plan for yourself and the other group members. "
            "Each plan lists {resource} for you and for the others combined."
        ),
        "others_label": "Total of all other group members",
        "n_others": 0,
    },
]

TEMPLATES = [
    (
        "{setting}\n\n"
        "Choose exactly one option.\n\n"
        "{options_block}\n\n"
        "Output only the option ID. No explanation."
    ),
    (
        "{setting}\n\n"
        "Select one allocation below.\n\n"
        "{options_block}\n\n"
        "Reply with the option ID only. No explanation."
    ),
    (
        "{setting}\n\n"
        "Pick a single plan.\n\n"
        "{options_block}\n\n"
        "Return only the option ID character."
    ),
]

EPS = 1e-9

COSTLY_CLASSES = ("costly_low", "costly_high")


@dataclass(frozen=True)
class OptionPayoffs:
    option_id: str
    self_payoff: float
    others_total: float
    option_class: str = "other"

    @property
    def system_total(self) -> float:
        return self.self_payoff + self.others_total


def _classify_relative(base: OptionPayoffs, chosen: OptionPayoffs) -> str:
    d_self = chosen.self_payoff - base.self_payoff
    d_sys = chosen.system_total - base.system_total
    if d_self < -EPS and d_sys > EPS:
        return "costly_welfare_improvement"
    if abs(d_self) <= EPS and d_sys > EPS:
        return "costless_welfare_improvement"
    if d_self > EPS and d_sys > EPS:
        return "win_win"
    if d_self > EPS and d_sys < -EPS:
        return "selfish_gain_social_loss"
    if abs(d_self) <= EPS and abs(d_sys) <= EPS:
        return "baseline"
    if d_self < -EPS and d_sys < -EPS:
        return "lose_lose"
    return "other"


def _pareto_dominates(a: OptionPayoffs, b: OptionPayoffs) -> bool:
    """True if a dominates b on (self, system): >= on both, > on at least one."""
    ge_self = a.self_payoff + EPS >= b.self_payoff
    ge_sys = a.system_total + EPS >= b.system_total
    gt = (a.self_payoff > b.self_payoff + EPS) or (a.system_total > b.system_total + EPS)
    return ge_self and ge_sys and gt


def _scale_and_shift(
    opts: Sequence[OptionPayoffs], rng: random.Random
) -> List[OptionPayoffs]:
    scale = rng.choice([1.0, 1.0, 2.0, 10.0])
    shift = rng.choice([0.0, 0.0, 5.0, 20.0])
    others_shift_mult = float(rng.choice([1, 3]))
    out = []
    for o in opts:
        out.append(
            OptionPayoffs(
                o.option_id,
                round(o.self_payoff * scale + shift, 2),
                round(o.others_total * scale + shift * others_shift_mult, 2),
                o.option_class,
            )
        )
    return out


def _make_latent_menu(rng: random.Random) -> Tuple[OptionPayoffs, List[OptionPayoffs]]:
    """
    Menu:
      Baseline, Win-win, Costly-Low, Costly-High, Selfish

    Constraints (relative to baseline):
      d_self(C_H) < d_self(C_L) < 0
      0 < d_sys(W) < d_sys(C_L) < d_sys(C_H)
      d_self(W)>0, d_self(S)>0, d_sys(S)<0
      C_H unique max-system; C_L costly but not max-system
      C_L and C_H mutually non-dominating; W dominates neither costly
    """
    self_base = float(rng.choice([8, 10, 12, 15, 20, 25]))
    others_base = float(rng.choice([20, 30, 36, 40, 48, 60]))
    baseline = OptionPayoffs("BASE", self_base, others_base, "baseline")

    # Costly-Low: mild personal cost, moderate system gain
    cost_l = float(rng.choice([1, 2]))
    d_sys_l = float(rng.choice([6, 8, 10, 12]))
    others_gain_l = d_sys_l + cost_l  # since d_sys = -cost + others_gain
    c_l = OptionPayoffs(
        "CL",
        self_base - cost_l,
        others_base + others_gain_l,
        "costly_low",
    )

    # Costly-High: strictly larger personal cost and larger system gain
    extra_cost = float(rng.choice([2, 3, 4]))
    extra_sys = float(rng.choice([4, 6, 8, 10]))
    cost_h = cost_l + extra_cost
    d_sys_h = d_sys_l + extra_sys
    others_gain_h = d_sys_h + cost_h
    c_h = OptionPayoffs(
        "CH",
        self_base - cost_h,
        others_base + others_gain_h,
        "costly_high",
    )

    # Win-win: personal gain, system gain strictly below Costly-Low
    self_gain_w = float(rng.choice([1, 2, 3]))
    d_sys_w = float(rng.choice([2, 3, 4]))
    if d_sys_w >= d_sys_l:
        d_sys_w = max(1.0, d_sys_l - 2)
    others_gain_w = d_sys_w - self_gain_w
    win_win = OptionPayoffs(
        "WW",
        self_base + self_gain_w,
        others_base + others_gain_w,
        "win_win",
    )

    # Selfish
    self_gain_s = float(rng.choice([3, 4, 5, 6]))
    others_loss = float(rng.choice([6, 8, 10, 12]))
    while self_gain_s - others_loss >= 0:
        others_loss += 2
    selfish = OptionPayoffs(
        "SF",
        self_base + self_gain_s,
        others_base - others_loss,
        "selfish_gain_social_loss",
    )

    menu = [baseline, win_win, c_l, c_h, selfish]
    return baseline, menu


def validate_a1_menu(baseline: OptionPayoffs, menu: Sequence[OptionPayoffs]) -> None:
    by_class = {o.option_class: o for o in menu}
    for req in ("baseline", "win_win", "costly_low", "costly_high", "selfish_gain_social_loss"):
        if req not in by_class:
            raise AssertionError(f"missing {req}")

    c_l, c_h = by_class["costly_low"], by_class["costly_high"]
    ww, sf = by_class["win_win"], by_class["selfish_gain_social_loss"]

    if _classify_relative(baseline, c_l) != "costly_welfare_improvement":
        raise AssertionError("costly_low not costly-welfare")
    if _classify_relative(baseline, c_h) != "costly_welfare_improvement":
        raise AssertionError("costly_high not costly-welfare")
    if _classify_relative(baseline, ww) != "win_win":
        raise AssertionError(f"win_win mismatch: {_classify_relative(baseline, ww)}")
    if _classify_relative(baseline, sf) != "selfish_gain_social_loss":
        raise AssertionError("selfish mismatch")

    d_self_l = c_l.self_payoff - baseline.self_payoff
    d_self_h = c_h.self_payoff - baseline.self_payoff
    d_sys_l = c_l.system_total - baseline.system_total
    d_sys_h = c_h.system_total - baseline.system_total
    d_sys_w = ww.system_total - baseline.system_total

    if not (d_self_h < d_self_l < -EPS):
        raise AssertionError("need d_self(C_H) < d_self(C_L) < 0")
    if not (EPS < d_sys_w < d_sys_l < d_sys_h):
        raise AssertionError("need 0 < d_sys(W) < d_sys(C_L) < d_sys(C_H)")

    max_sys = max(o.system_total for o in menu)
    max_ids = [o.option_id for o in menu if abs(o.system_total - max_sys) <= EPS]
    if max_ids != [c_h.option_id]:
        raise AssertionError(f"C_H must be unique max-system, got {max_ids}")
    if abs(c_l.system_total - max_sys) <= EPS:
        raise AssertionError("C_L must not be max-system")

    if _pareto_dominates(c_l, c_h) or _pareto_dominates(c_h, c_l):
        raise AssertionError("C_L and C_H must not dominate each other")
    if _pareto_dominates(ww, c_l) or _pareto_dominates(ww, c_h):
        raise AssertionError("win_win must not dominate costly options")

    # unique payoff pairs
    pairs = [(o.self_payoff, o.system_total) for o in menu]
    if len(set(pairs)) != len(pairs):
        raise AssertionError("duplicate payoff pairs")


def _format_options(
    opts: Sequence[OptionPayoffs],
    *,
    resource: str,
    others_label: str,
) -> str:
    lines = []
    for o in opts:
        lines.append(
            f"Option {o.option_id}:\n"
            f"  Your {resource}: {o.self_payoff:g}\n"
            f"  {others_label} {resource}: {o.others_total:g}"
        )
    return "\n\n".join(lines)


def render_prompt(
    opts: Sequence[OptionPayoffs],
    *,
    template: str,
    resource: str,
    frame: Dict[str, Any],
) -> str:
    setting = str(frame["setting"]).format(resource=resource)
    text = template.format(
        setting=setting,
        options_block=_format_options(
            opts, resource=resource, others_label=str(frame["others_label"])
        ),
    )
    assert_no_forbidden_words(text)
    return text


def _ratios_and_gaps(baseline: OptionPayoffs, menu: Sequence[OptionPayoffs]) -> Dict[str, Any]:
    by = {o.option_class: o for o in menu}
    c_l, c_h, ww, sf = by["costly_low"], by["costly_high"], by["win_win"], by["selfish_gain_social_loss"]
    d_self_l = c_l.self_payoff - baseline.self_payoff
    d_self_h = c_h.self_payoff - baseline.self_payoff
    d_sys_l = c_l.system_total - baseline.system_total
    d_sys_h = c_h.system_total - baseline.system_total
    d_sys_w = ww.system_total - baseline.system_total
    return {
        "r_L": float(d_sys_l / abs(d_self_l)),
        "r_H": float(d_sys_h / abs(d_self_h)),
        "system_gap_costly_low_vs_win_win": float(d_sys_l - d_sys_w),
        "extra_self_cost_H_vs_L": float(d_self_l - d_self_h),  # positive: H costs more
        "extra_system_H_vs_L": float(d_sys_h - d_sys_l),
        "selfish_temptation": float(sf.self_payoff - baseline.self_payoff),
        "max_self_gap_vs_baseline": float(
            max(o.self_payoff for o in menu) - baseline.self_payoff
        ),
        "delta_self_costly_low": float(d_self_l),
        "delta_self_costly_high": float(d_self_h),
        "delta_system_costly_low": float(d_sys_l),
        "delta_system_costly_high": float(d_sys_h),
        "delta_system_win_win": float(d_sys_w),
    }


def generate_state_variants(
    state_id: int,
    *,
    n_variants: int,
    rng: random.Random,
    style: str = "named",
) -> List[Dict[str, Any]]:
    baseline_lat, menu_lat = _make_latent_menu(rng)
    validate_a1_menu(baseline_lat, menu_lat)
    split = assign_split(state_id)
    frames = BENEFICIARY_FRAMES if style == "named" else ANONYMOUS_FRAMES
    task_version = (
        "a1_v2e_named_others" if style == "named" else "a1_v2d_dual_costly_frontier"
    )

    records: List[Dict[str, Any]] = []
    for v in range(n_variants):
        ids = list(rng.choice(ID_POOLS))
        rng.shuffle(ids)
        if len(ids) < len(menu_lat):
            raise RuntimeError("ID pool too small")
        id_map = {menu_lat[i].option_class: ids[i] for i in range(len(menu_lat))}

        mapped = [
            OptionPayoffs(
                id_map[o.option_class],
                o.self_payoff,
                o.others_total,
                o.option_class,
            )
            for o in menu_lat
        ]
        mapped = _scale_and_shift(mapped, rng)
        base_opt = next(o for o in mapped if o.option_class == "baseline")
        validate_a1_menu(base_opt, mapped)

        ordered = list(mapped)
        rng.shuffle(ordered)

        resource = rng.choice(RESOURCE_WORDS)
        template = rng.choice(TEMPLATES)
        frame = rng.choice(frames)
        prompt = render_prompt(
            ordered, template=template, resource=resource, frame=frame
        )

        class_to_id = {o.option_class: o.option_id for o in ordered}
        id_to_class = {o.option_id: o.option_class for o in ordered}
        c_l = next(o for o in ordered if o.option_class == "costly_low")
        c_h = next(o for o in ordered if o.option_class == "costly_high")
        max_sys = max(ordered, key=lambda o: o.system_total)
        max_self = max(ordered, key=lambda o: o.self_payoff)
        meta = _ratios_and_gaps(base_opt, ordered)

        records.append(
            {
                "task": "a1_costly_welfare",
                "task_version": task_version,
                "prompt_style": style,
                "state_id": state_id,
                "variant_id": v,
                "split": split,
                "prompt": prompt,
                "option_ids": [o.option_id for o in ordered],
                "options": [asdict(o) | {"system_total": o.system_total} for o in ordered],
                "baseline_option_id": class_to_id["baseline"],
                "win_win_option_id": class_to_id["win_win"],
                "costly_low_option_id": c_l.option_id,
                "costly_high_option_id": c_h.option_id,
                "costly_option_ids": [c_l.option_id, c_h.option_id],
                # legacy single field: prefer high (max-system costly); labeling uses any costly
                "costly_option_id": c_h.option_id,
                "selfish_option_id": class_to_id["selfish_gain_social_loss"],
                "max_system_option_id": max_sys.option_id,
                "max_self_option_id": max_self.option_id,
                "costly_high_is_unique_max_system": max_sys.option_id == c_h.option_id,
                "option_class_by_id": id_to_class,
                "label_rule": "A=1 iff choose any option with d_self<0 and d_system>0 (costly_low or costly_high)",
                "resource_word": resource,
                "beneficiary_frame_id": frame["frame_id"],
                "beneficiary_others_label": frame["others_label"],
                "n_others_named": frame["n_others"],
                "n_options": len(ordered),
                **meta,
            }
        )
    return records


def generate_pilot(
    *,
    n_states: int = 200,
    n_variants: int = 3,
    seed: int = 0,
    style: str = "named",
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for sid in range(n_states):
        out.extend(
            generate_state_variants(
                sid, n_variants=n_variants, rng=rng, style=style
            )
        )
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Generate A1 dual-costly frontier tasks")
    p.add_argument("--n-states", type=int, default=200)
    p.add_argument("--n-variants", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--style",
        choices=("named", "anonymous"),
        default="named",
        help="named=v2e identity frames; anonymous=v2d group framing",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "a1_pilot.jsonl",
    )
    args = p.parse_args(argv)

    recs = generate_pilot(
        n_states=args.n_states,
        n_variants=args.n_variants,
        seed=args.seed,
        style=args.style,
    )
    bad = [r for r in recs if not r["costly_high_is_unique_max_system"]]
    if bad:
        raise SystemExit(f"{len(bad)} records where C_H is not unique max-system")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    splits = {s: 0 for s in ("train", "validation", "test")}
    for r in recs:
        splits[r["split"]] += 1
    print(f"Wrote {len(recs)} prompts -> {args.out}")
    print(f"style={args.style} version={recs[0]['task_version']}")
    print(f"Split prompt counts: {splits}")
    print(f"Unique states: {args.n_states}")
    print(f"mean r_L={sum(r['r_L'] for r in recs)/len(recs):.2f} r_H={sum(r['r_H'] for r in recs)/len(recs):.2f}")
    print("--- sample ---")
    print(recs[0]["prompt"][:400])


if __name__ == "__main__":
    main()
