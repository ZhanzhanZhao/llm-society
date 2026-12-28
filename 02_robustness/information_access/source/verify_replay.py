"""Recompute saved decisions without model calls. Run from any working directory."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-9

def utility(n):
    return 2 * n / 50 if n <= 25 else 1.5 - n / 50

def welfare(pops):
    return sum(n * utility(n) for n in pops)

def category(ds, dw):
    if abs(ds) <= EPS or abs(dw) <= EPS:
        return None
    return ('altruistic' if ds < 0 else 'win_win') if dw > 0 else ('egoistic' if ds > 0 else 'lose_lose')

def replay(z):
    read = lambda name: json.loads(z.read(name))
    agents = read('agents_init.json')
    # The mandatory-report archive assigns R0... by input order when IDs are omitted.
    positions = {a.get('agent_id', f'R{i}'): int(a['residence']) for i, a in enumerate(agents)}
    pops = [sum(p == i for p in positions.values()) for i in range(9)]
    assert len(positions) == 225 and sum(pops) == 225
    state = read('simulation_state.json')
    assert state['n_failed_decisions'] == 0
    steps = read('step_log.json')
    moves = help_count = ego_count = decisions = 0
    totals = {k: [0, 0., 0] for k in ('altruistic', 'win_win', 'egoistic', 'lose_lose')}
    round_moves = []
    for step in steps:
        seen = set()
        start_moves = moves
        for action in step['actions']:
            person = action['resident_id']
            assert person in positions and person not in seen
            seen.add(person)
            origin = int(action['from'].split()[0])
            dest = int(action['move'].split()[0])
            assert origin == positions[person] and 0 <= dest < 9
            assert all(abs(d * 50 - n) < EPS for d, n in zip(action['density_before'], pops))
            before_w = welfare(pops)
            before_u = utility(pops[origin])
            options = {}
            for candidate in range(9):
                if candidate == origin or pops[candidate] >= 50:
                    continue
                after = pops.copy(); after[origin] -= 1; after[candidate] += 1
                c = category(utility(after[candidate]) - before_u, welfare(after) - before_w)
                if c: options[candidate] = c
            if dest == origin or dest in options:
                for c, acc in totals.items():
                    count = sum(x == c for x in options.values())
                    if count:
                        acc[0] += options.get(dest) == c
                        acc[1] += count / (len(options) + 1)
                        acc[2] += 1
            if dest != origin:
                assert pops[dest] < 50
                pops[origin] -= 1; pops[dest] += 1; positions[person] = dest
                ds = utility(pops[dest]) - before_u
                dw = welfare(pops) - before_w
                moves += 1
                help_count += dw > EPS and ds <= EPS
                ego_count += ds > EPS and dw < -EPS
            assert all(abs(d * 50 - n) < EPS for d, n in zip(action['density_after'], pops))
            decisions += 1
        assert len(seen) == 225
        round_moves.append(moves - start_moves)
    assert len(steps) == state['last_completed_step'] + 1
    return dict(eta=welfare(pops) / 225, moves=moves, decisions=decisions, rounds=len(steps),
                helping_percent=100 * help_count / moves if moves else None,
                selfish_percent=100 * ego_count / moves if moves else None,
                round_moves=round_moves, final_population=pops,
                ec={k: dict(selected=a, uniform_baseline_sum=b, opportunities=n,
                            excess_pp=100 * (a - b) / n if n else None) for k, (a, b, n) in totals.items()})

def check(actual, expected, key):
    if actual is None or expected is None:
        assert actual is expected, (key, actual, expected)
    else:
        assert math.isclose(actual, expected, abs_tol=1e-7), (key, actual, expected)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '06_checks/replay_verification.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / '02_data/experiment_manifest.json').read_text(encoding='utf-8'))
    replayed, unavailable = [], []
    for row in manifest['runs']:
        archive = ROOT / row['replay_archive']
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == row['replay_archive_sha256']
        if row['raw_status'] != 'complete_local_replay':
            unavailable.append(dict(run_id=row['run_id'], reason=row['raw_status']))
            continue
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            m = replay(z)
        for key in ('eta', 'moves', 'decisions', 'rounds', 'helping_percent', 'selfish_percent'):
            if key in row['metrics']: check(m[key], row['metrics'][key], key)
        for cat, target in row['metrics'].get('ec', {}).items():
            for key in ('selected', 'opportunities', 'uniform_baseline_sum', 'excess_pp'):
                check(m['ec'][cat][key], target[key], cat + '/' + key)
        replayed.append(dict(run_id=row['run_id'], decisions=m['decisions'], eta=m['eta'],
                             raw_stopping_criterion_met=all(n <= 22 for n in m['round_moves'][-3:]),
                             matched_published_metrics=True))
    result = dict(status='passed_with_documented_raw_gaps' if unavailable else 'passed',
                  societies_in_manifest=len(manifest['runs']), societies_replayed=len(replayed),
                  decisions_replayed=sum(r['decisions'] for r in replayed),
                  raw_gaps=unavailable, replayed=replayed, new_model_calls=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'societies_in_manifest', 'societies_replayed', 'decisions_replayed', 'raw_gaps', 'new_model_calls')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
