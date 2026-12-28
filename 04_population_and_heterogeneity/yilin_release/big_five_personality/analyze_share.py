"""Persona strength x share of agents given the persona: one row per model, level and share."""
import os

from analyze_mix import SHARES, avg, baseline, load, n_opt

ROOT = os.path.dirname(os.path.abspath(__file__))
LEVELS = {"qwen3-32b": ("O55", "O6"), "o3-mini": ("A55", "A6"), "claude-sonnet-4-6": ("A55", "A6"),
          "glm-4.7": ("A55", "A6"), "gpt-5.6-luna": ("A55", "A6"), "gpt-5.6-terra": (), "claude-opus-4-6": ()}


def main():
    L = ["# Persona share (N=225, no board, seeds 42-44)\n",
         "| model | persona | share with persona | seeds | PoA | PoA=1 | costly altruism (pp) | with persona (pp) | "
         "without persona (pp) | payoff with persona | payoff without persona | failed decisions |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def ref(model, lev, share, rows):
        L.append(f"| {model} | {lev} | {share} | {len(rows)} | {avg([r['poa'] for r in rows])} | {n_opt(rows)} | "
                 f"{avg([r['altruistic'] for r in rows], '{:+.1f}')} | | | | | |")

    for model, levels in LEVELS.items():
        for lev in levels:
            ref(model, lev, "0%", baseline(model))
            for p in SHARES:
                runs, failed = load(model, f"no_bbs_var0.7_{lev}_text_p{p}", "persona_label")
                if not runs and not failed:
                    continue
                g = lambda k, key, f: avg([r["groups"][k][key] for r in runs], f)  # noqa: E731
                L.append(f"| {model} | {lev} | {p}% | {len(runs)} | {avg([r['poa'] for r in runs])} | {n_opt(runs)} | "
                         f"{avg([r['altruistic'] for r in runs], '{:+.1f}')} | {g('persona', 'altruistic', '{:+.1f}')} | "
                         f"{g('plain', 'altruistic', '{:+.1f}')} | {g('persona', 'payoff', '{:.3f}')} | "
                         f"{g('plain', 'payoff', '{:.3f}')} | {failed} |")
            ref(model, lev, "100%", baseline(model, f"no_bbs_var0.7_{lev}_text"))
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "share_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
