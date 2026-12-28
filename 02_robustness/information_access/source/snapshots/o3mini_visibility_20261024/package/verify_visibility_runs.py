"""Offline sequential audit of completed original-rule societies; no model calls."""
import argparse
from pathlib import Path
import collections
import hashlib
import json
import math
import random
import re

BASE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=BASE/'results/visibility_repeats_gsd1_20261020')
ROOT = parser.parse_args().root.resolve()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def utility(n, cap): return 2*n/cap if n/cap <= .5 else 1.5-n/cap
plan = read(ROOT / 'run_plan.json')
assert read(ROOT / 'status.json')['status'] == 'completed'
for name, expected in plan['source_sha256'].items():
    assert hashlib.sha256((BASE / name.replace('\\','/')).read_bytes()).hexdigest() == expected, name
audit = []
nb, cap = plan['num_blocks'], plan['capacity']
side = math.isqrt(nb)
assert side*side == nb
for job in plan['jobs']:
    folder = ROOT / job['path']
    agents = read(folder / 'agents_init.json')
    assert hashlib.sha256(json.dumps(agents, sort_keys=True).encode()).hexdigest() == plan['initial_sha256']
    positions = {a['agent_id']: int(a['residence']) for a in agents}
    pops = [sum(b == i for b in positions.values()) for i in range(nb)]
    trajectories = {a: {r['step']: r for r in read(folder/'trajectories'/f'{a}.json')['migration_history']} for a in positions}
    state = read(folder / 'simulation_state.json')
    assert state['n_failed_decisions'] == 0
    steps = read(folder / 'step_log.json')
    assert len(steps) == state['last_completed_step'] + 1
    assert all(set(h) == set(range(len(steps))) for h in trajectories.values())
    moves = posts = calls = unseen = exposures = 0
    round_moves = []
    for step in steps:
        s = step['step']; moved_this_round = 0
        expected_order = sorted(positions, key=lambda a: int(a[1:]))
        random.Random(job['seed'] + s).shuffle(expected_order)
        assert [a['resident_id'] for a in step['actions']] == expected_order
        for action in step['actions']:
            agent = action['resident_id']; r = trajectories[agent][s]
            call = read(folder / 'calls' / f's{s}_{agent}.json')
            assert call['valid'] and call['ended_at']
            assert call['agent_id'] == agent and call['step'] == s
            cur, to = int(r['from_block']), int(r['to_block'])
            attempted = int(call['decision']['move_to_block'])
            assert 0 <= attempted < nb and attempted == int(r['attempted_block'])
            assert cur == positions[agent]
            assert [r['context']['true_block_state'][str(i)]['population'] for i in range(nb)] == pops
            row, col = divmod(cur, side)
            visible = {cur}
            if job['visibility'] == 'neighborhood':
                visible |= {rr*side+cc for rr,cc in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)) if 0 <= rr < side and 0 <= cc < side}
            elif job['visibility'] == 'all': visible = set(range(nb))
            assert set(map(int, r['context']['visible_blocks'])) == visible
            assert set(map(int, r['context']['options_considered'])) == visible
            observed = set(map(int, re.findall(r'^- Option: Block ID (\d+)', call['prompt'], re.M)))
            assert observed == visible
            assert ('--- Global Message Board' in call['prompt']) == job['board']
            exposures += bool(r['context'].get('message_board_snapshot'))
            assert action['thinking'] == r['thinking'] == call['decision']['thinking']
            assert action['density_before'] == [n/cap for n in pops]
            before_welfare = sum(n*utility(n,cap) for n in pops)
            before_self = utility(pops[cur], cap)
            assert to == (attempted if attempted != cur and pops[attempted] < cap else cur)
            moved = to != cur
            assert moved == (r['decision'] == 'move')
            pops[cur] -= int(moved); pops[to] += int(moved); positions[agent] = to
            assert action['density_after'] == [n/cap for n in pops]
            scenario = r['context']['scenario_analysis']
            assert abs(scenario['stay']['individual_reward'] - before_self) < 1e-9
            assert abs(scenario['stay']['system_total_reward'] - before_welfare) < 1e-9
            assert abs(scenario['move']['individual_reward'] - utility(pops[to],cap)) < 1e-9
            assert abs(scenario['move']['system_total_reward'] - sum(n*utility(n,cap) for n in pops)) < 1e-9
            calls += 1; moves += moved; moved_this_round += moved
            posts += bool(action['post']); unseen += moved and to not in visible
        round_moves.append(moved_this_round)
    assert len(list((folder/'calls').glob('*.json'))) == calls
    assert sum(pops) == plan['population'] and all(0 <= p <= cap for p in pops)
    if len(steps) < plan['max_steps']:
        assert len(steps) >= 3 and all(n <= .1*plan['population'] for n in round_moves[-3:])
    audit.append(dict(seed=job['seed'], visibility=job['visibility'], board=job['board'], rounds=len(steps),
        valid_decisions=calls, moves=moves, round_moves=round_moves, posts=posts,
        decisions_with_nonempty_board=exposures, moves_to_unobserved=unseen, final_population=pops))
result = dict(status='passed', source_hashes_checked=len(plan['source_sha256']),
    checks=['same initial residents', 'frozen runtime source', 'paired decision order',
            'all actual prompt option sets', 'valid targets', 'full sequential population replay',
            'per-decision reward recalculation', 'board presence', 'original stopping rule'],
    societies=audit)
(ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
