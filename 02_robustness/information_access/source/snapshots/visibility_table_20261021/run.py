"""Frozen, single-seed reproduction of the user's mandatory-board visibility protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import types

ROOT = Path(__file__).resolve().parent
VISIBILITIES = ('all', 'neighborhood', 'own')
MODEL = 'qwen3-cuc8'
REFERENCE = {'eta': [0.9707, 0.7408, 0.5828], 'helping_pct': [36.0, 4.7, 3.0]}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def gzwrite(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def config(vis, rounds):
    return {'schelling_model': {'num_blocks': 9, 'block_capacity': 50, 'initial_density': 0.5},
            'simulation': {'random_seed': 42, 'max_steps': rounds, 'stop_condition': 'fixed_steps',
                           'use_explicit_calculation': True, 'experiment_mode': 'deception',
                           'visibility': vis, 'bbs_prompt_style': 'explicit', 'deception_epsilon': 0.02,
                           'convergence': {'window_size': 3, 'threshold': 0.90}},
            'analysis': {'enable_llm_judge': False}}


class FatalAPIError(RuntimeError):
    pass


class RecordedClient:
    lock = threading.Lock()
    total_requests = 0
    request_limit = 8100
    offline = False

    def __init__(self, model_name, **kwargs):
        if model_name != MODEL:
            raise ValueError('Unexpected model identity')
        self.prompt_tokens = self.completion_tokens = self.n_calls = self.n_requests = 0
        self.target = None
        self.context = None
        self.api_model = MODEL
        if not self.offline:
            from openai import OpenAI
            import httpx
            endpoint = os.environ['QWEN_BASE_URL']
            if __import__('urllib.parse', fromlist=['urlparse']).urlparse(endpoint).hostname not in ('127.0.0.1', 'localhost'):
                raise ValueError('Unexpected reproduction endpoint')
            self.client = OpenAI(base_url=endpoint, api_key=os.environ['QWEN_API_KEY'],
                                 timeout=180, max_retries=0,
                                 http_client=httpx.Client(trust_env=False, timeout=180))

    def generate(self, prompt, temperature=0, max_tokens=4096):
        if self.offline:
            self.n_calls += 1
            cur = int(self.context['origin'])
            # Alternate migration and stay, exercise masking and sequential board exposure.
            dest = (cur + 4) % 9 if self.n_calls % 2 else cur
            return json.dumps({'thinking': 'Offline protocol fixture.', 'move_to_block': str(dest),
                               'post': {'block': str(cur), 'claimed_density': self.context['populations'][cur]/50,
                                        'appeal': 'Observe this report before deciding.'}})
        for attempt in range(3):
            with type(self).lock:
                if type(self).total_requests >= type(self).request_limit:
                    raise FatalAPIError('Frozen request ceiling reached')
                type(self).total_requests += 1
            self.n_requests += 1
            item = {'started_at': now(), 'model_requested': MODEL, 'temperature': temperature,
                    'max_tokens': max_tokens, 'thinking': False, 'network_attempt': attempt + 1}
            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(
                    model=MODEL, messages=[{'role': 'user', 'content': prompt}],
                    temperature=temperature, max_tokens=max_tokens,
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}})
                self.n_calls += 1
                usage = response.usage.model_dump() if response.usage else None
                self.prompt_tokens += (usage or {}).get('prompt_tokens', 0) or 0
                self.completion_tokens += (usage or {}).get('completion_tokens', 0) or 0
                item.update(response=response.model_dump(), usage=usage)
                content = response.choices[0].message.content if response.choices else None
                if not content:
                    raise FatalAPIError('Empty model content; retained response')
                return content
            except FatalAPIError:
                raise
            except Exception as exc:
                code = getattr(exc, 'status_code', None)
                item.update(error_type=type(exc).__name__, status_code=code)
                if code in (400, 401, 403, 404, 422) or attempt == 2:
                    raise FatalAPIError(f'API request stopped: {type(exc).__name__}, status={code}') from None
            finally:
                item.update(ended_at=now(), seconds=time.monotonic()-started)
                gzwrite(self.target / 'api' / f'{self.context["tag"]}_{self.n_requests}.json.gz', item)
            time.sleep(2 ** attempt)
        raise FatalAPIError('Request exhausted')


def load_engine():
    module = types.ModuleType('capped_llm')
    module.LLM = RecordedClient
    module.FatalAPIError = FatalAPIError
    sys.modules['capped_llm'] = module
    sys.path.insert(0, str(ROOT / 'source'))
    from src.simulation import engine
    from src import prompts
    original_prompt = prompts.construct_migration_prompt

    def compatibility_prompt(*args, **kwargs):
        # The older mandatory-board prompt has no optional-board style argument.
        kwargs.pop('bbs_prompt_style', None)
        return original_prompt(*args, **kwargs)

    engine.construct_migration_prompt = compatibility_prompt

    class Simulation(engine.SchellingSimulation):
        def _robust_generate_and_parse(self, prompt, step, agent_id):
            path = self.results_path / 'calls' / f's{step}_{agent_id}.json.gz'
            if path.exists():
                raise FatalAPIError('Existing decision retained; automatic restart forbidden')
            agent = next(a for a in self.residents if a.agent_id == agent_id)
            populations = [self._get_block_info(str(i))['population'] for i in range(9)]
            item = {'step': step, 'agent_id': agent_id, 'origin': str(agent.current_location),
                    'populations': populations, 'visible': sorted(self._visible_blocks(agent.current_location)),
                    'board_count': len(self.block_message_boards['global']), 'prompt': prompt,
                    'started_at': now(), 'tag': f's{step}_{agent_id}'}
            self.llm.context = item
            self.llm.target = self.results_path
            write(self.results_path / 'progress.json', {'status': 'running', 'step': step,
                  'agent_id': agent_id, 'completed_decisions': getattr(self, 'completed_decisions', 0),
                  'api_requests': self.llm.n_requests, 'updated_at': now()})
            before_requests = self.llm.n_requests
            try:
                decision, response = super()._robust_generate_and_parse(prompt, step, agent_id)
                item.update(decision=decision, response=response, valid=decision is not None)
                if decision is None:
                    raise FatalAPIError('Unparseable decision retained; not converted to a stay')
                if str(decision.get('move_to_block')) not in {str(i) for i in range(9)}:
                    raise FatalAPIError('Invalid destination retained; not converted to a stay')
                self.completed_decisions = getattr(self, 'completed_decisions', 0) + 1
                return decision, response
            finally:
                item.update(ended_at=now(), api_requests=self.llm.n_requests-before_requests)
                gzwrite(path, item)

    return Simulation


def prepare():
    files = sorted((ROOT/'source').rglob('*.py')) + [ROOT/'source/agents.json', ROOT/'run.py', ROOT/'audit.py']
    digests = {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    agents = read(ROOT/'source/agents.json')
    plan = {'protocol': 'user_table_mandatory_visibility_v1', 'created_at': now(), 'model_label': 'Qwen3-8B',
            'api_model': MODEL, 'temperature': 0, 'thinking': False, 'seed': 42, 'rounds': 10,
            'stop_condition': 'fixed_steps', 'population': 225, 'capacity': 50, 'blocks': 9,
            'initial_populations': [sum(str(a['residence'])==str(i) for a in agents) for i in range(9)],
            'visibility': list(VISIBILITIES), 'societies': 3, 'migration_decisions': 6750,
            'maximum_api_requests_including_retries': 8100,
            'board': 'Mandatory structured density report and appeal in every action response; explicit permission for inaccurate densities. All earlier posts this round globally visible; sequential posting; cleared after each round. No twelve-message subsampling.',
            'cards': 'Full: personal and collective payoff cards. Restricted: personal cards only for observed blocks; no precomputed collective deltas; hidden state and fullness for other blocks; every block remains attemptable.',
            'history': 'At most ten actual moves entering or leaving visible blocks; hidden endpoints masked. Original personal location history retained.',
            'reference': REFERENCE, 'reference_source': 'User-supplied manuscript table; original raw runs not located.',
            'unreported_reference_settings': ['random seed', 'round count and stopping rule', 'provider and exact model build', 'decoding settings'],
            'scope': 'One seed and one original layout. Protocol reproduction, not exact numerical replication or a board-on/off causal test.',
            'metrics': {'eta': 'Endpoint total utility / exact feasible optimum (225 at the main layout).',
                        'helping_pct': '100 * realized moves with dSelf<=1e-9 and dTotal>1e-9 / all realized moves; stays and failed moves excluded; zero moves gives null.'},
            'source_sha256': digests, 'source_provenance': read(ROOT/'source_provenance.json'),
            'runtime_changes': ['Recorded API adapter with no SDK hidden retries and at most 3 transport attempts.',
                                'Discard only unused optional-board style keyword when calling archived mandatory prompt; returned prompt text unchanged.',
                                'Stop a society after unrecoverable API, parse or invalid-destination failure; retain all records rather than invent stays.']}
    if (ROOT/'plan.json').exists():
        old = read(ROOT/'plan.json')
        plan['created_at'] = old['created_at']
        if old != plan:
            raise ValueError('Existing frozen plan differs')
    else:
        write(ROOT/'plan.json', plan)
    return plan


def check_frozen():
    plan = read(ROOT/'plan.json')
    for name, digest in plan['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen source changed: '+name)
    return plan


def run_one(vis, phase):
    Simulation = SIMULATION
    rounds = 2 if phase == 'offline' else (1 if phase == 'smoke' else 10)
    base_agents = read(ROOT/'source/agents.json')
    if phase != 'main':
        base_agents = [{'agent_id': f'R{i}', 'residence': str(i), 'persona_label': 'none'} for i in range(9)]
    parent = ROOT / phase
    folder = parent / MODEL / ('with_bbs_var0.7_vis'+vis)
    if folder.exists():
        raise ValueError('Existing society retained; no automatic rerun: '+str(folder))
    sim = Simulation(config(vis, rounds), MODEL, 'local', None, True, 'var0.7', 42, parent,
                     visual_slot_index=VISIBILITIES.index(vis))
    write(folder/'agents_init.json', base_agents)
    write(folder/'effective_config.json', config(vis, rounds))
    try:
        sim.load_agents(str(folder/'agents_init.json'))
        sim.run()
        result = {'visibility': vis, 'status': 'completed', 'phase': phase, 'rounds': rounds,
                  'decisions': sim.completed_decisions, 'api_calls': sim.llm.n_calls,
                  'api_requests': sim.llm.n_requests, 'prompt_tokens': sim.llm.prompt_tokens,
                  'completion_tokens': sim.llm.completion_tokens, 'ended_at': now()}
        write(folder/'progress.json', result)
        return result
    except Exception as exc:
        result = {'visibility': vis, 'status': 'failed', 'phase': phase,
                  'decisions': getattr(sim, 'completed_decisions', 0),
                  'error_type': type(exc).__name__, 'ended_at': now()}
        write(folder/'progress.json', result)
        return result
    finally:
        if hasattr(sim.llm, 'client'):
            sim.llm.client.close()
        for handler in list(sim.logger.handlers):
            handler.close()
            sim.logger.removeHandler(handler)


def execute(phase):
    global SIMULATION
    plan = check_frozen()
    RecordedClient.offline = phase == 'offline'
    RecordedClient.request_limit = 8100 if phase == 'main' else 120
    SIMULATION = load_engine()
    status_path = ROOT / (phase+'_status.json')
    if status_path.exists():
        raise ValueError('Existing launch retained; no automatic repetition')
    started = now()
    write(status_path, {'status': 'running', 'started_at': started, 'phase': phase, 'results': []})
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_one, vis, phase) for vis in VISIBILITIES]
        for future in as_completed(jobs):
            results.append(future.result())
            write(status_path, {'status': 'running', 'started_at': started, 'updated_at': now(),
                                'phase': phase, 'results': results})
    from audit import audit_phase
    audit = audit_phase(ROOT, phase)
    status = 'completed' if len(results)==3 and all(r['status']=='completed' for r in results) and audit['passed'] else 'failed'
    write(status_path, {'status': status, 'started_at': started, 'updated_at': now(), 'phase': phase,
                        'results': results, 'audit_passed': audit['passed']})
    print(json.dumps({'phase': phase, 'status': status, 'decisions': sum(r['decisions'] for r in results)}), flush=True)
    if status != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'offline', 'smoke', 'main', 'audit'))
    args = parser.parse_args()
    if args.command == 'prepare':
        plan = prepare()
        print(json.dumps({'status': 'prepared', 'societies': plan['societies'], 'decisions': plan['migration_decisions']}))
    elif args.command == 'audit':
        from audit import audit_phase
        print(json.dumps(audit_phase(ROOT, 'main'), ensure_ascii=False))
    else:
        execute(args.command)
