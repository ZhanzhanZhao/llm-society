"""One entry point for homogeneous and fixed-mixture research experiments."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.compose import load_experiment
from experiments.runner import run_experiment
from llm.factory import build_model
from llm.routing import ModelRouter

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/baseline.yaml")
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    spec = load_experiment(args.config)
    if spec["prompt_version"] != "v6":
        raise ValueError("The current research entry point requires v6 and its ten-round limit.")
    if args.resume:
        saved = json.loads((Path(args.output) / "manifest.json").read_text(encoding="utf-8"))
        if spec != saved["spec"]:
            raise ValueError("Resume requires the identical expanded configuration")
    model = ModelRouter(spec) if "models" in spec else build_model(spec)
    print(json.dumps(run_experiment(spec, args.output, model, resume=args.resume)))
