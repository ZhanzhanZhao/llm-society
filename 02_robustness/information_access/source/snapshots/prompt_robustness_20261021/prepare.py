"""Freeze two prompt-only variants and reuse six completed baseline societies."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]
BASELINE = PACKAGE / 'results/visibility_repeats_gsd1_20261020'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    old_plan = json.loads((BASELINE / 'run_plan.json').read_text())
    for name, value in old_plan['source_sha256'].items():
        assert digest(PACKAGE / name) == value, name
    baseline_rows = [r for r in json.loads((BASELINE / 'analysis.json').read_text(encoding='utf-8'))['rows'] if r['seed'] == 42]
    assert len(baseline_rows) == 6 and all(r['status'] == 'completed' and not r['failed_decisions'] for r in baseline_rows)
    from report import summarize
    for row in baseline_rows:
        if not (BASELINE / row['path'] / 'simulation_state.json').exists():
            continue  # The server holds the complete original trajectories; verify before launch there.
        recalculated = summarize(BASELINE / row['path'], old_plan)
        assert abs(recalculated['eta'] - row['poa']) < 1e-9
        for k in row['ec']:
            a, b = row['ec'][k]['excess_pp'], recalculated['ec'][k]['excess_pp']
            assert a is None and b is None or a is not None and b is not None and abs(a-b) < 1e-7
        row.update({k:recalculated[k] for k in ('helping_percent','selfish_percent','helping_moves','selfish_moves')})
    source = (PACKAGE / 'sim/src/prompts.py').read_text(encoding='utf-8')
    a = source.index('    elif gsd_level == 1:')
    b = source.index('    else:\n        intro = (', a)
    original_block = source[a:b]
    replacements = [
        ('There are other residents also deciding where to migrate, and they have similar preferences.',
         'Other residents with preferences similar to yours are also choosing where to live.'),
        ('Think about what other residents might decide and consider this when making your decision.',
         'When choosing your destination, take into account the choices other residents may make.'),
        ('A short sentence explaining your reasoning, considering both your personal reward ',
         'Briefly explain your choice with reference to both your personal reward '),
    ]
    block = original_block
    for old, new in replacements:
        assert block.count(old) == 1
        block = block.replace(old, new)
    paraphrase = source[:a] + block + source[b:]
    template_start = source.index('    prompt = f"""{intro}{visibility_text}')
    template_end = source.index('    return prompt', template_start)
    template = source[template_start:template_end]
    reordered_template = template.replace('{utility_function_desc}\n{collective_reward_desc}',
        '{collective_reward_desc}\n{utility_function_desc}\n{decision_rules}\n{bbs_rule}')
    reordered_template = reordered_template.replace('{options_text}\n{decision_rules}\n{bbs_rule}', '{options_text}')
    assert reordered_template != template
    reordered = source[:template_start] + reordered_template + source[template_end:]
    sources = {'paraphrase': paraphrase, 'reordered': reordered}
    manifest = dict(protocol='optional_board_visibility_prompt_robustness_v1', model='Qwen3-8B', api_model='qwen3-cuc8',
        seed=42, population=225, num_blocks=9, capacity=50, max_steps=12, stop_condition='convergence',
        convergence='At least 90% stay for three consecutive rounds', temperature=0, thinking_enabled=False,
        gsd_level=1, visibilities=['all','neighborhood','own'], board=[False,True],
        baseline_source=str(BASELINE), reused_societies=6, new_societies=12, max_concurrent_societies=4,
        variants={
            'paraphrase': {'changes': replacements, 'description':'Equivalent wording of GSD 1 social context, decision rule, and explanation instruction; examples unchanged.'},
            'reordered': {'description':'Collective reward description precedes personal reward description; decision and board rules precede history. All text and data retained.'}},
        primary_metrics=['eta','R','costly-helping EC','win-win EC','egoistic-gain EC','lose-lose EC','helping share','selfish share'],
        comparison='Paired board-on minus board-off within visibility and prompt; full-to-restricted changes within prompt and board condition.',
        interpretation='Report whether each contrast retains or changes direction. Single-seed prompt sensitivity; no replicated uncertainty estimate.',
        failure_policy='Retain and exclude invalid trajectories; no automatic simulation restart.', source_sha256={})
    for name, content in sources.items():
        target = ROOT / 'packages' / name
        for rel in ('run_visibility.py','run_group.py','verify_visibility_runs.py'):
            p = target / rel
            p.parent.mkdir(parents=True,exist_ok=True)
            data = (PACKAGE/rel).read_bytes()
            if p.exists(): assert p.read_bytes() == data
            else: p.write_bytes(data)
        files = [PACKAGE/'sim/config.yaml', PACKAGE/'sim/agent_initialization/citizens_var0.7.json', *sorted((PACKAGE/'sim').rglob('*.py'))]
        for p in files:
            rel = p.relative_to(PACKAGE)
            data = content.encode('utf-8') if rel.as_posix() == 'sim/src/prompts.py' else p.read_bytes()
            out = target / rel
            out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists(): assert out.read_bytes() == data, out
            else: out.write_bytes(data)
        manifest['source_sha256'][name] = {str(p.relative_to(target)).replace('\\','/'):digest(p) for p in sorted(target.rglob('*')) if p.is_file() and p.suffix != '.pyc'}
        # Show exact source differences for review without exposing any credentials.
        import difflib
        (ROOT / (name+'.diff')).write_text(''.join(difflib.unified_diff(source.splitlines(True),content.splitlines(True),fromfile='original/sim/src/prompts.py',tofile=name+'/sim/src/prompts.py')),encoding='utf-8')
    (ROOT/'baseline_rows.json').write_text(json.dumps(baseline_rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'plan.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(PACKAGE.parents[0]/'tmp/server_visibility_repeats_20261020.py',ROOT/'gateway_support.py')
    with zipfile.ZipFile(ROOT/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.rglob('*'):
            rel = p.relative_to(ROOT)
            if p.is_file() and p.suffix in ('.py','.yaml','.json','.diff') and '__pycache__' not in p.parts and rel.parts[0] not in ('results','offline','smoke'):
                z.write(p,p.relative_to(ROOT))
    print(json.dumps(dict(prepared=True,new_societies=12,reused_societies=6,source_sha256=digest(ROOT/'source.zip'))))

if __name__ == '__main__': main()
