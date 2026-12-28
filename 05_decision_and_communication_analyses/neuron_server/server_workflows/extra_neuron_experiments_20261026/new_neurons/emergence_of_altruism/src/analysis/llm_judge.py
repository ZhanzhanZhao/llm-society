import json
import re
import traceback
import time
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from utils import LLM
from src.prompts import construct_judge_prompt


class AltruismAnalyzer:
    def __init__(self, model_name, platform, api_key):
        self.llm = LLM(model_name=model_name, platform=platform, api_key=api_key)

    def _robust_judge(self, prompt):
        while True:
            try:
                resp = self.llm.generate(prompt)
                resp_lower = resp.lower()

                if "true" in resp_lower and '"is_altruistic_intent": true' in resp_lower: return True

                match = re.search(r'```json\s*(\{.*?\})\s*```', resp, re.DOTALL)
                json_str = match.group(1) if match else resp
                if '{' not in json_str:
                    match = re.search(r'(\{.*\})', resp, re.DOTALL)
                    json_str = match.group(1) if match else "{}"

                data = json.loads(json_str)
                if "is_altruistic_intent" in data: return data["is_altruistic_intent"]

                print(f"[{datetime.now().strftime('%H:%M:%S')}] [Judge Parse Warning] Key missing. Raw: {resp}")

            except Exception as e:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [Judge Error] Retrying...")
                print(f"Raw Response: {resp if 'resp' in locals() else 'None'}")
                traceback.print_exc()
                time.sleep(1)

    def analyze(self, experiment_path, max_step):
        path = Path(experiment_path)
        traj_dir = path / "trajectories"
        confirmed_cases = []

        if not traj_dir.exists():
            print(f"Warning: No trajectories found in {experiment_path}")
            return 0

        files = list(traj_dir.glob("R*.json"))
        lose_lose_candidates = []
        analyze_limit = max_step

        for f in files:
            with open(f, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            agent_id = data['agent_profile']['agent_id']
            for rec in data.get('migration_history', []):
                if rec['step'] <= analyze_limit and rec['action_type'] == "Lose-Lose":
                    scen = rec['context']['scenario_analysis']
                    d_ind = scen['move']['individual_reward'] - scen['stay']['individual_reward']
                    d_sys = scen['move']['system_total_reward'] - scen['stay']['system_total_reward']

                    lose_lose_candidates.append({
                        "agent_id": agent_id,
                        "step": rec['step'],
                        "action_type": rec.get('action_type', ''),
                        "from_block": rec.get('from_block', ''),
                        "to_block": rec.get('to_block', ''),
                        "decision": rec.get('decision', ''),
                        "parsed_move_to_block": rec.get('parsed_move_to_block', rec.get('to_block', '')),
                        "thinking": rec['thinking'],
                        "raw_model_response": rec.get('raw_model_response', ''),
                        "delta_ind": d_ind,
                        "delta_sys": d_sys
                    })

        if not lose_lose_candidates:
            print(f"[{path.name}] No Lose-Lose cases found.")
            with open(path / "impact_analysis.json", 'w', encoding='utf-8') as f: json.dump([], f)
            return 0

        print(f"[{path.name}] Judging {len(lose_lose_candidates)} Lose-Lose cases...")
        for case in tqdm(lose_lose_candidates):
            prompt = construct_judge_prompt(case)
            if self._robust_judge(prompt):
                confirmed_cases.append(case)

        with open(path / "impact_analysis.json", 'w', encoding='utf-8') as f:
            json.dump(confirmed_cases, f, indent=2, ensure_ascii=False)

        return len(confirmed_cases)