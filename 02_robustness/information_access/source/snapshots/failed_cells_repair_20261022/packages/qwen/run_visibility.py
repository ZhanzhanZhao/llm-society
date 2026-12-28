"""Original optional POST/LIKE experiment with direct observation limits only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import yaml
import run_group as R

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / 'results' / 'minimal_visibility_20261019'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


class RecordedSimulation(R.SchellingSimulation):
    """Record the actual prompt and response without changing the original choice rules."""
    def _robust_generate_and_parse(self, prompt, step, agent_id):
        target = self.results_path / 'calls' / f's{step}_{agent_id}.json'
        if target.exists():
            raise RuntimeError('Refusing to overwrite an existing decision call')
        call = dict(step=step, agent_id=agent_id, prompt=prompt, started_at=now())
        write(target, call)
        write(self.results_path / 'progress.json', dict(status='calling', step=step, agent_id=agent_id, updated_at=now()))
        started = time.monotonic()
        try:
            decision, response = super()._robust_generate_and_parse(prompt, step, agent_id)
            call.update(decision=decision, response=response, valid=decision is not None)
            return decision, response
        except Exception as exc:
            call.update(valid=False, error_type=type(exc).__name__)
            raise
        finally:
            call.update(ended_at=now(), elapsed_seconds=time.monotonic()-started)
            write(target, call)


def prepare(args):
    if args.smoke:
        agents = [{'agent_id': f'R{i}', 'residence': str(b)} for i, b in enumerate((0, 0, 1, 2))]
        blocks, capacity = 4, 2
    else:
        agents = R.build_agents('none', 'A', 'text', args.seeds[0])
        blocks, capacity = 9, 50
    agent_hash = hashlib.sha256(json.dumps(agents, sort_keys=True).encode()).hexdigest()
    source_paths = [ROOT/'run_visibility.py', ROOT/'sim/config.yaml', Path(R.INIT), *sorted((ROOT/'sim').rglob('*.py'))]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    jobs = []
    for seed in args.seeds:
        for visibility in args.visibilities:
            for board in (False, True):
                label = 'var0.7_none' if not args.smoke else 'smoke_B4H2'
                folder = ('with_bbs_' if board else 'no_bbs_') + label
                if visibility != 'all':
                    folder += '_vis' + visibility
                path = args.output / f'seed{seed}' / args.model / folder
                jobs.append(dict(seed=seed, visibility=visibility, board=board, label=label,
                    path=str(path.relative_to(args.output))))
    plan = dict(protocol='original_optional_board_visibility_v1', model=args.model,
        api_model=os.environ.get('QWEN_MODEL', 'Qwen3-8B'), population=len(agents), num_blocks=blocks,
        capacity=capacity, initial_density=len(agents)/(blocks*capacity), initial_sha256=agent_hash,
        max_steps=args.max_steps, stop_condition=args.stop_condition, gsd_level=1,
        visibilities=args.visibilities, seeds=args.seeds, jobs=jobs, source_sha256=sources,
        board_rule='Original optional [POST]/[LIKE_POST N], sequential public board, best-liked half retained after each round.',
        information_rule='Direct population and hypothetical rewards for current visible blocks only; local movement news; private location history; global posts remain visible.',
        neighborhood='Current block and orthogonal neighbors, no wrap-around.',
        movement='Any block remains a destination; full-block attempts leave the resident at origin.',
        scope='One paired seed by default; exploratory comparison, not a replicated causal mechanism claim.')
    if len({j['path'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate experiment conditions')
    plan_path = args.output / 'run_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing output has a different plan; choose a new output directory')
    else:
        write(plan_path, plan)
    for job in jobs:
        folder = args.output / job['path']
        init = folder / 'agents_init.json'
        if init.exists() and json.loads(init.read_text(encoding='utf-8')) != agents:
            raise ValueError('Existing initial residents differ')
        if not init.exists():
            write(init, agents)
    return plan


def run_one(args, plan, job, slot):
    path = args.output / job['path']
    if (path / 'simulation_state.json').exists():
        state = json.loads((path / 'simulation_state.json').read_text(encoding='utf-8'))
        return dict(job, status='completed' if not state['n_failed_decisions'] else 'completed_with_failures', skipped=True)
    if (path / 'calls').exists() or (path / 'trajectories').exists():
        raise RuntimeError('Partial run retained; refusing an automatic restart: '+job['path'])
    config = yaml.safe_load((ROOT/'sim/config.yaml').read_text(encoding='utf-8'))
    config['simulation'].update(experiment_mode='original', gsd_level=1, visibility=job['visibility'],
        random_seed=job['seed'], max_steps=args.max_steps, stop_condition=args.stop_condition)
    config['schelling_model'].update(num_blocks=plan['num_blocks'], block_capacity=plan['capacity'])
    write(path/'effective_config.json', config)
    write(path/'progress.json', dict(status='starting', updated_at=now()))
    sim = None
    try:
        sim = RecordedSimulation(config, args.model, R.PLATFORM, None, job['board'], job['label'],
            job['seed'], args.output/f"seed{job['seed']}", visual_slot_index=slot)
        if sim.results_path.resolve() != path.resolve():
            raise ValueError('Unexpected result directory')
        sim.load_agents(str(path/'agents_init.json'))
        sim.run()
        failures = getattr(sim, 'n_failed_decisions', 0)
        result = dict(job, status='completed_with_failures' if failures else 'completed',
            failed_decisions=failures, calls=sim.llm.n_calls, ended_at=now())
        write(path/'progress.json', result)
        return result
    except Exception as exc:
        message = str(exc)
        key = os.environ.get('QWEN_API_KEY')
        if key:
            message = message.replace(key, '[REDACTED]')
        result = dict(job, status='failed', error_type=type(exc).__name__, error=message[:1000], ended_at=now())
        write(path/'progress.json', result)
        return result
    finally:
        if sim is not None:
            sim.llm.client.close()
            for handler in list(sim.logger.handlers):
                handler.close()
                sim.logger.removeHandler(handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--model', default='qwen3-8b')
    parser.add_argument('--visibilities', nargs='+', choices=('all', 'neighborhood', 'own'), default=['neighborhood','own'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--max-steps', type=int, default=12)
    parser.add_argument('--stop-condition', choices=('convergence','fixed_steps'), default='convergence')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='Use a four-resident 2x2 city for a technical check.')
    parser.add_argument('--dry', action='store_true', help='Write the paired run plan without calling the model.')
    args = parser.parse_args()
    if args.max_steps < 1 or args.workers < 1:
        parser.error('max-steps and workers must be positive')
    args.output = args.output.resolve()
    plan = prepare(args)
    if args.dry:
        print(json.dumps(dict(status='prepared', societies=len(plan['jobs']), population=plan['population'], output=str(args.output))))
        return
    write(args.output/'status.json', dict(status='running', started_at=now(), planned_societies=len(plan['jobs']), results=[]))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one,args,plan,j,i%args.workers):j for i,j in enumerate(plan['jobs'])}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = dict(futures[future], status='failed', error_type=type(exc).__name__)
            results.append(result)
            write(args.output/'status.json', dict(status='running', updated_at=now(), planned_societies=len(plan['jobs']), results=results))
            print(json.dumps(result), flush=True)
    status = 'completed' if all(r['status']=='completed' for r in results) else 'completed_with_failures'
    write(args.output/'status.json', dict(status=status, updated_at=now(), planned_societies=len(plan['jobs']), results=results))
    if status != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
