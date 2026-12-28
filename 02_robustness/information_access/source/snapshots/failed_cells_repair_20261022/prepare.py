from pathlib import Path
import json
import shutil
from recovery import ROOT, read, write, sha, parse_decision, now

EXPERIMENTS = ROOT.parent
specs = {
    'qwen': dict(local_root=str(EXPERIMENTS / 'prompt_robustness_20261021'),
        remote_root='/data/models/nhb-prompt-robustness-20261021', source_results='results/reordered',
        source_package='packages/reordered', visibility='neighborhood', variant='reordered', model='Qwen3-8B'),
    'deepseek': dict(local_root=str(EXPERIMENTS / 'deepseek_visibility_20261021_r2'),
        remote_root='/data/models/nhb-deepseek-visibility-20261021-r2', source_results='results',
        source_package='package', visibility='own', variant='original', model='DeepSeek-Reasoner'),
}
for name, spec in specs.items():
    original = Path(spec['local_root'])
    target = ROOT / 'packages' / name
    if not target.exists(): shutil.copytree(original / spec['source_package'], target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    plan = read(original / spec['source_results'] / 'run_plan.json')
    for relative, digest in plan['source_sha256'].items(): assert sha(target / relative.replace('\\', '/')) == digest
    selected = next(j for j in plan['jobs'] if j['visibility'] == spec['visibility'] and j['board'])
    calls = original / spec['source_results'] / selected['path'] / 'calls'
    spec['source_call_sha256'] = {p.name: sha(p) for p in sorted(calls.glob('*.json'))}
    spec['valid_prefix_decisions'] = sum(read(p).get('valid', False) for p in calls.glob('*.json'))
    spec['source_plan_sha256'] = sha(original / spec['source_results'] / 'run_plan.json')
for filename, source in [('metrics.py', EXPERIMENTS / 'deepseek_visibility_20261021_r2/metrics.py'),
                         ('gateway_support.py', EXPERIMENTS / 'prompt_robustness_20261021/gateway_support.py')]:
    target = ROOT / filename
    if not target.exists(): shutil.copy2(source, target)
write(ROOT / 'plan.json', dict(created_at=now(), user_authorization='Repair format/API failures and complete the two missing cells.',
    jobs=specs, recovery='Replay every prior valid prompt and decision exactly into new output, verify trajectory prefix, then continue.',
    format_policy='Recover only complete unambiguous fields; move verbatim dangling POST/LIKE strings into thinking; remove trailing commas. Never infer a destination or missing rationale.',
    original_files='Preserved without modification', seed=42, max_rounds=12, max_concurrent_societies=2,
    transport_attempts=12, retry_wait_seconds=[15,30,60,120,240,300,300,300,300,300,300], parser_attempts=6,
    unchanged=['prompts','model parameters','environment','initial residents','decision order','stopping rule','metrics']))
checked = 0
for name, spec in specs.items():
    source = Path(spec['local_root']) / spec['source_results']
    for path in source.rglob('calls/*.json'):
        call = read(path)
        if call.get('valid'):
            try: parsed, repairs = parse_decision(call['response'])
            except ValueError as exc: raise AssertionError((str(path), call['decision'], call['response'])) from exc
            assert parsed == call['decision'] and not repairs, path
            checked += 1
qwen = specs['qwen']; root = Path(qwen['local_root']) / qwen['source_results']
failed = read(root / 'seed42/qwen3-8b/with_bbs_var0.7_none_visneighborhood/calls/s8_R112.json')
parsed, repairs = parse_decision(failed['response'])
assert parsed['move_to_block'] == '7' and '[POST] Balancing density' in parsed['thinking']
assert repairs == ['dangling_board_command_to_thinking']
assert parse_decision('{"thinking":"stay", "move_to_block":"2",}')[0]['move_to_block'] == '2'
rejected = [
    '{"thinking":"stay", "move_to_block":"2", "move_to_block":"7"}',
    '{"thinking":"stay", "move_to_block":"2", "unrecognized text"}',
    '{"thinking":"stay"}',
    '{"thinking":"stay", "move_to_block":"9"}',
    '{"thinking":"stay", "move_to_block":true}',
    '{"thinking":"first", "move_to_block":"2"} {"thinking":"second", "move_to_block":"3"}',
]
for text in rejected:
    try: parse_decision(text)
    except ValueError: pass
    else: raise AssertionError('Ambiguous response accepted')
write(ROOT / 'parser_verification.json', dict(status='passed', checked_at=now(),
    archived_valid_responses_unchanged=checked, failed_response_restored=True, recovered_target=parsed['move_to_block'],
    recovered_message_verbatim=True, rejected_invalid_cases=len(rejected)))
print(json.dumps(dict(status='passed', unchanged_valid_responses=checked,
    replay_counts={name: spec['valid_prefix_decisions'] for name, spec in specs.items()})))
