"""Deterministic run metrics, preserving self/others versus self/total."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from environment.payoff import utility, collective_reward, optimal_reward


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sign(x):
    return "+" if x > 1e-9 else "-" if x < -1e-9 else "0"


CLASSES = {
    "-+": "costly_altruism",
    "0+": "costless_collective_gain",
    "++": "win_win",
    "+-": "selfish_gain",
    "--": "lose_lose",
    "-0": "self_loss_only",
    "+0": "self_gain_only",
    "0-": "collective_loss_only",
    "00": "unchanged",
}


def category(e):
    return CLASSES[sign(e["d_self"]) + sign(e["d_collective"])]


def ratio(n, d):
    return n / d if d else None


def gini(v):
    return ratio(sum(abs(a - b) for a in v for b in v), 2 * len(v) * sum(v))


def summarize(folder):
    folder = Path(folder)
    m = read(folder / "manifest.json")
    s = m["spec"]
    cp = read(folder / "checkpoint.json")
    status = read(folder / "run_status.json")
    done = set(cp["completed_action_ids"])
    all_rows = [read(p) for p in sorted((folder / "actions").glob("*.json"))]
    rows = [r for r in all_rows if r["action_id"] in done]
    valid = [
        r
        for r in rows
        if r["execution"].get("executed") or r["execution"]["status"] == "counterfactual"
    ]
    ends = cp["city"]
    capacity = s["layout"]["capacity"]
    kind = s["layout"].get("utility_kind", "paper")
    par = s["layout"].get("utility_m", 0.5)
    U = collective_reward(ends["populations"], capacity, par, kind)
    N = len(ends["locations"])
    opt = optimal_reward(N, len(ends["populations"]), capacity, par, kind)
    opportunities = {}
    for label in CLASSES.values():
        numerator = sum(category(r["execution"]) == label for r in valid)
        denominator = sum(
            any(category(c) == label for c in r["true_options"].values()) for r in rows
        )
        vn = vd = 0
        for r in rows:
            obs = {
                b: c
                for b, c in r["observation"]["option_cards"].items()
                if c.get("legal") is True
                and all(isinstance(c.get(k), (int, float)) for k in ("d_self", "d_collective"))
            }
            vd += any(category(c) == label for c in obs.values())
            vn += (
                r["final_move"] in obs
                and category(obs[r["final_move"]]) == label
                and r["execution"]["status"] != "rejected_illegal"
            )
        opportunities[label] = dict(
            selected=numerator,
            opportunities=denominator,
            conditional_rate=ratio(numerator, denominator),
            opportunity_rate=ratio(denominator, len(rows)),
            share_all=ratio(numerator, len(rows)),
            observable_selected=vn,
            observable_opportunities=vd,
            observable_conditional_rate=ratio(vn, vd),
        )
    assignment = m["effective_model"].get("by_agent", dict.fromkeys(ends["locations"], "default"))
    groups = defaultdict(
        lambda: dict(
            residents=0,
            own_action_delta=0.0,
            received_from_others=0.0,
            altruistic_sacrifice=0.0,
            selfish_gain=0.0,
            terminal_utility=0.0,
        )
    )
    for a, b in ends["locations"].items():
        g = groups[assignment[a]]
        g["residents"] += 1
        g["terminal_utility"] += utility(ends["populations"][b] / capacity, par, kind)
    for r in valid:
        e = r["execution"]
        g = groups[assignment[r["agent_id"]]]
        g["own_action_delta"] += e["d_self"]
        if category(e) == "costly_altruism":
            g["altruistic_sacrifice"] -= e["d_self"]
        if category(e) == "selfish_gain":
            g["selfish_gain"] += e["d_self"]
        if e.get("executed"):
            for a, b in e["before"]["locations"].items():
                if a != r["agent_id"]:
                    groups[assignment[a]]["received_from_others"] += utility(
                        e["after"]["populations"][b] / capacity, par, kind
                    ) - utility(e["before"]["populations"][b] / capacity, par, kind)
    for g in groups.values():
        for k in (
            "altruistic_sacrifice",
            "selfish_gain",
            "received_from_others",
            "terminal_utility",
        ):
            g[k + "_per_capita"] = g[k] / g["residents"]
    posts = [read(p) for p in sorted((folder / "messages").glob("*.json"))]
    published = [p["post"] for p in posts if p.get("post")]
    audits = [p["audit"] for p in published]
    known = sum(a["sender_observed_density"] and a["numeric_assertion"] for a in audits)
    kf = sum(a["known_false_at_send"] for a in audits)
    calls = [c for r in all_rows + posts for c in r.get("calls", [])]
    exposures = [e for r in rows for e in r.get("message_exposure", [])]
    output = dict(
        status=status["status"],
        stop_reason=status.get("stop_reason"),
        max_rounds=s["max_steps"],
        rounds=len(cp["round_stats"]),
        converged=cp["converged"],
        decisions=len(rows),
        valid=len(valid),
        illegal=sum(r["execution"]["status"] == "rejected_illegal" for r in rows),
        total_utility=U,
        optimal_utility=opt,
        efficiency=ratio(U, opt),
        per_capita=ratio(U, N),
        population_gini=gini(list(ends["populations"].values())),
        payoff_gini=gini(
            [
                utility(ends["populations"][b] / capacity, par, kind)
                for b in ends["locations"].values()
            ]
        ),
        opportunities=opportunities,
        self_total_matrix=dict(
            Counter(
                sign(r["execution"]["d_self"]) + sign(r["execution"]["d_collective"]) for r in valid
            )
        ),
        self_others_matrix=dict(
            Counter(
                sign(r["execution"]["d_self"]) + sign(r["execution"]["d_others"]) for r in valid
            )
        ),
        altruistic_sacrifice=sum(
            -r["execution"]["d_self"]
            for r in valid
            if category(r["execution"]) == "costly_altruism"
        ),
        selfish_gain=sum(
            r["execution"]["d_self"] for r in valid if category(r["execution"]) == "selfish_gain"
        ),
        groups=dict(groups),
        messages=dict(
            published=len(published),
            known_numeric_claims=known,
            known_false=kf,
            known_false_rate=ratio(kf, known),
            false_at_send=sum(a["false_at_send"] is True for a in audits),
            exposures=len(exposures),
            changed_state_exposures=sum(e["state_changed_since_send"] for e in exposures),
            intentional_deception_rate=None,
            note="False or stale claims do not establish deceptive intent.",
        ),
        quality=dict(
            calls=len(calls),
            format_failures=sum(c.get("parsed") is False and c.get("ok") is True for c in calls),
            network_failures=sum(c.get("ok") is False for c in calls),
            reasoning_returned=sum(c.get("reasoning_status") == "present" for c in calls),
            reported_over_requested_cap=sum(
                ((c.get("usage") or {}).get("completion_tokens") or 0)
                > (c.get("params") or {}).get("max_tokens", 10**20)
                for c in calls
            ),
            reasons_bound=sum(
                r.get("reason_for_move") == r["final_move"]
                for r in rows
                if r["flow"] == "intent_then_choose"
            ),
        ),
        trajectory=cp["round_stats"],
        alpha_estimate=None,
        interpretation="Descriptive run metrics. Stable-stop is not Nash equilibrium; model motives remain self-reported.",
    )
    (folder / "metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output
