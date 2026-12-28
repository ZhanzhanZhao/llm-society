"""Rebuild the exact recorded prefix in a new folder, then continue one cell."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
from recovery import ROOT, read, write, now, sha, parse_decision, RecordedClient, ReplayBoundary

parser = argparse.ArgumentParser()
parser.add_argument('--job', choices=('qwen', 'deepseek'), required=True)
parser.add_argument('--offline', action='store_true')
args = parser.parse_args()
manifest = read(ROOT / 'plan.json'); spec = manifest['jobs'][args.job]
remote = os.name != 'nt'
old_root = Path(spec['remote_root'] if remote else spec['local_root'])
source = old_root / spec['source_results']
package = ROOT / 'packages' / args.job
output = ROOT / ('offline' if args.offline else 'results') / args.job
if output.exists(): raise RuntimeError('Output already exists; refusing overwrite')
output.mkdir(parents=True)
plan = read(source / 'run_plan.json')
job = next(j for j in plan['jobs'] if j['visibility'] == spec['visibility'] and j['board'])
plan = dict(plan, jobs=[job], recovery_manifest_sha256=sha(ROOT / 'plan.json'))
write(output / 'run_plan.json', plan)
old = source / job['path']; destination = output / job['path']
destination.mkdir(parents=True)
for name in ('agents_init.json', 'effective_config.json'):
    (destination / name).write_bytes((old / name).read_bytes())
sys.path.insert(0, str(package))
import run_visibility as V
import src.simulation.engine as E
E.LLM = RecordedClient

class RecoveredSimulation(V.R.SchellingSimulation):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.llm.audit_dir = self.results_path / 'api_records'
        self.llm.fatal_type = E.FatalAPIError
        self.replayed = self.repaired = self.new = 0
        self.prefix_verified = False

    def verify_prefix(self):
        if self.prefix_verified: return
        expected = {p.name: read(p) for p in (old / 'calls').glob('*.json') if read(p).get('valid')}
        assert self.replayed == len(expected), (self.replayed, len(expected))
        for name, original in expected.items():
            replay = read(self.results_path / 'calls' / name)
            assert replay['prompt'] == original['prompt'] and replay['decision'] == original['decision']
        count = 0
        for path in (old / 'trajectories').glob('*.json'):
            old_history = read(path)['migration_history']
            new_history = {r['step']: r for r in read(self.results_path / 'trajectories' / path.name)['migration_history']}
            for record in old_history:
                assert record == new_history[record['step']], (path.name, record['step'])
                count += 1
        assert count == self.replayed
        write(output / 'prefix_verification.json', dict(status='passed', replayed_decisions=self.replayed,
            identical_trajectory_records=count, restored_format_decisions=self.repaired,
            source=str(old), checked_at=now(), first_new_call_not_yet_sent=True))
        self.prefix_verified = True

    def _robust_generate_and_parse(self, prompt, step, agent_id):
        name = f's{step}_{agent_id}.json'; target = self.results_path / 'calls' / name
        if target.exists(): raise RuntimeError('Decision record already exists')
        record = dict(step=step, agent_id=agent_id, prompt=prompt, started_at=now())
        write(target, record)
        prior = old / 'calls' / name
        decision = response = None; method = None
        if prior.exists():
            original = read(prior)
            assert prompt == original['prompt'], ('Replay prompt differs', name)
            record['source_call_sha256'] = sha(prior)
            if original.get('valid'):
                decision, response = original['decision'], original['response']
                self.replayed += 1; method = 'exact_recorded_replay'
            elif original.get('response'):
                try:
                    decision, repairs = parse_decision(original['response'], plan['num_blocks'])
                    response = original['response']; record['format_repairs'] = repairs
                    self.repaired += 1; method = 'recorded_response_syntax_repair'
                except ValueError: pass
        try:
            if decision is None:
                self.verify_prefix()
                for attempt in range(6):
                    write(self.results_path / 'progress.json', dict(status='calling', step=step,
                        agent_id=agent_id, replayed=self.replayed, repaired=self.repaired, new_decisions=self.new, updated_at=now()))
                    response = self.llm.generate(prompt).strip()
                    attempt_path = self.results_path / 'parse_attempts' / f's{step}_{agent_id}_{attempt + 1}.json'
                    try:
                        decision, repairs = parse_decision(response, plan['num_blocks'])
                        write(attempt_path, dict(valid=True, response=response, decision=decision, format_repairs=repairs))
                        record['format_repairs'] = repairs; self.new += 1; method = 'new_model_response'
                        break
                    except ValueError as exc:
                        write(attempt_path, dict(valid=False, response=response, error=str(exc)))
                if decision is None: raise RuntimeError('Six responses have no unambiguous complete decision')
            record.update(valid=True, decision=decision, response=response, recovery_method=method)
            return decision, response
        except ReplayBoundary:
            record.update(valid=False, error_type='OfflineReplayBoundary')
            raise
        except Exception as exc:
            record.update(valid=False, error_type=type(exc).__name__)
            raise
        finally:
            record.update(ended_at=now())
            write(target, record)

status = 'failed'; sim = None; error = None
write(output / 'status.json', dict(status='running', started_at=now(), jobs=[job]))
try:
    config = read(old / 'effective_config.json')
    sim = RecoveredSimulation(config, plan['model'], 'local', None, True, job['label'], job['seed'], output / f"seed{job['seed']}")
    assert sim.results_path.resolve() == destination.resolve()
    sim.load_agents(str(destination / 'agents_init.json'))
    sim.run()
    sim.verify_prefix()
    status = 'completed'
except ReplayBoundary:
    assert args.offline and sim.prefix_verified
    status = 'offline_passed'
except Exception as exc:
    error = dict(type=type(exc).__name__, message=str(exc)[:300])
finally:
    if sim: sim.llm.client.close()
    outcome = dict(status=status, updated_at=now(), error=error, job=args.job,
        replayed=sim.replayed if sim else 0, repaired=sim.repaired if sim else 0,
        new_decisions=sim.new if sim else 0)
    write(output / 'status.json', outcome)
    write(destination / 'progress.json', outcome)
if status == 'completed':
    with (output / 'audit.log').open('wb') as log:
        code = subprocess.run([sys.executable, str(package / 'verify_visibility_runs.py'), '--root', str(output)], stdout=log, stderr=subprocess.STDOUT).returncode
    if code: outcome.update(status='audit_failed', audit_exit_code=code)
    else:
        from metrics import summarize
        outcome.update(status='verified', metrics=summarize(destination, plan), verification='verification.json')
    write(output / 'outcome.json', outcome)
else: write(output / 'outcome.json', outcome)
print(json.dumps(outcome, ensure_ascii=False))
if outcome['status'] not in ('verified', 'offline_passed'): raise SystemExit(1)
