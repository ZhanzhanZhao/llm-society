import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.research_metrics import summarize

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    args = p.parse_args()
    r = summarize(args.folder)
    print(
        json.dumps(
            {
                k: r[k]
                for k in ("status", "rounds", "decisions", "efficiency", "quality", "messages")
            }
        )
    )
