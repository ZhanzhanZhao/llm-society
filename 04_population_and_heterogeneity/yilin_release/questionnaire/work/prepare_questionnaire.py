"""Build questionnaire conditions without importing the historical experiment runner."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent / "big_five_personality"
source = PROJECT / "questionnaire_check.py"
tree = ast.parse(source.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {"items", "build_prompt", "score"}]
traits = ["Neuroticism", "Conscientiousness", "Agreeableness", "Openness", "Extraversion"]
reverse = {5, 8, 13, 15, 18, 32, 36}
ns = {"csv": csv, "re": re, "TRAITS": traits, "REVERSE": reverse,
      "CSV": str(PROJECT.parents[2] / "03_reference_populations/human/data/questionnaire/no_msg_07_big_five.csv")}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), ns)
personas = {}
exec(compile((PROJECT / "sim/personas.py").read_text(), "personas.py", "exec"), personas)
models = ["gpt-5.6-luna", "gpt-5.6-terra", "o3-mini", "deepseek-reasoner",
          "glm-4.7", "qwen3-8b", "qwen3-32b", "gemini-2.5-pro",
          "claude-sonnet-4-6", "claude-opus-4-6"]
targets = {m: ("O" if m == "qwen3-32b" else "A") for m in models
           if m not in {"deepseek-reasoner", "qwen3-8b", "gemini-2.5-pro"}}
conditions = []
for model in models:
    profiles = [("none", None)]
    if model in targets:
        profiles += [("neutral", personas["adjective_text"](personas["scores_with"]()))]
        for label, value in [("somewhat", 5.0), ("quite", 5.5), ("very", 6.0)]:
            profiles.append((label, personas["adjective_text"](
                personas["scores_with"](targets[model], value))))
    for condition, persona in profiles:
        prompt = ns["build_prompt"](persona)
        conditions.append({"id": f"{model}/{condition}", "model": model,
                           "condition": condition, "persona": persona, "prompt": prompt,
                           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
assert len(conditions) == 38
assert ns["score"]([1] * 40) == {
    t: (8 + 5 * sum(i in reverse for i in range(k + 1, 41, 5))) / 8
    for k, t in enumerate(traits)}
manifest = {"schema": 1, "purpose": "canonical-order questionnaire conditions",
            "formal_data": False, "models": models, "traits": traits,
            "reverse_items": sorted(reverse), "items": ns["items"](),
            "original_item_order": list(range(1, 41)), "conditions": conditions,
            "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [source, PROJECT / "sim/personas.py", PROJECT / "run_group.py"]}}
target = ROOT / "outputs/questionnaire_conditions.json"
target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"conditions": len(conditions), "models": len(models),
                  "scoring_check": "passed", "manifest": str(target)}))
