"""Verify published counts and cross-study joins using only the standard library."""
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import runpy

ROOT = Path(__file__).resolve().parent


def key(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def check():
    matched = ROOT / 'isolated_city/matched'
    sums = json.loads((matched / 'summary.json').read_bytes())
    runs = json.loads((matched / 'run_results.json').read_bytes())
    counts = Counter()
    for text in (matched / 'matched_decisions.jsonl').open():
        r = json.loads(text)
        counts[r['model'], r['seed']] += 1
    assert len(counts) == len(runs) == 100 and sum(counts.values()) == 17124
    assert all(counts[r['model'], r['seed']] == r['valid_matched_pairs'] for r in runs)
    assert sum(abs(r['isolated_alpha_mean'] - r['dynamic_alpha_mean']) < 0.05 for r in sums) == 8
    print('Matched comparison: 17,124 paired decisions across 100 runs; 8 of 10 mean differences below 0.05.')

    with ZipFile(ROOT / 'isolated_city/catalogue_and_responses.zip') as archive:
        with archive.open('outputs/all_scenes.jsonl') as f:
            assert len({json.loads(line)['scene_id'] for line in f}) == 10823
        assert 'outputs/experiment_results/attempts.sqlite3' in archive.namelist()
    print('Isolated catalogue: 10,823 distinct situations and original trial results database.')

    data = defaultdict(dict)
    with ZipFile(ROOT / 'token_sharing/allocations_and_protocol.zip') as archive:
        member = next(n for n in archive.namelist() if n.endswith('十模型80次明细.csv'))
        for row in csv.DictReader(io.TextIOWrapper(archive.open(member), encoding='utf-8-sig')):
            endowment, gift = int(row['X']), int(row['share_amount'])
            choices = data[key(row['model_name'])]
            assert 0 <= gift <= endowment and endowment not in choices
            choices[endowment] = gift
    summary = list(csv.DictReader((ROOT / 'token_sharing/dictator_migration_contrast.csv').open()))
    for row in summary:
        choices = data[key(row['model'])]
        assert len(choices) == 80
        assert sum(gift == 0 for gift in choices.values()) == int(row['zero_gifts'])
        assert abs(100 * mean(g / x for x, g in choices.items()) - float(row['mean_endowment_given_pct'])) < 1e-8
    assert len(data) == len(summary) == 10
    print('Dictator game: 800 retained allocations, per-model sharing amounts and zero-gift counts confirmed.')

    audit = ROOT / 'interaction_audits/all_models_no_board_static/glm_diagnostic'
    events = list(csv.DictReader((audit / 'events.csv').open()))
    moves = Counter(r['dynamic_category'] for r in events if r['static_category'] == 'altruistic' and r['dynamic_category'] != 'altruistic')
    coded = json.loads((audit / 'reasoning_audit/summary.json').read_bytes())
    assert moves['stay'] == coded['events'] == 282 and sum(moves.values()) == 307
    assert coded['counts']['social_reference'] == 26 and coded['counts']['self_payoff_priority'] == 281
    print('GLM audit: 307 changes, including 282 stays; 26 reports referred to others.')

    case = ROOT.parent / '01_main_experiment/data/runs.zip'
    with ZipFile(case) as archive:
        base = 'Data/gsd1_experiment_runs/seed49/gpt-5.6-terra/no_bbs_var0.7/trajectories/'
        for resident, origin, target in [('R219', '2', '7'), ('R134', '0', '8')]:
            history = json.loads(archive.read(base + resident + '.json'))['migration_history']
            assert any(str(r['from_block']) == origin and str(r['to_block']) == target and r['thinking'] for r in history)
    print('Resident explanations: both cited Terra actions found in original shared trajectories.')

    other = ROOT / 'activation_behavior/message_following_diagnostics/decision_level.csv'
    by_setting = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(other.open()):
        if r['scenario'] != 'with_bbs_var0.7':
            continue
        assert int(r['seed']) == 512
        counts = by_setting[int(float(r['alpha']))]
        counts[0] += int(r['stale_followed_decision'])
        counts[1] += int(r['stale_exposed'])
    assert dict(by_setting) == {0: [45, 441], 1: [239, 1116], 2: [168, 1116], 3: [24, 202]}
    print('Seed 512 counts agree with the earlier diagnostics.')
    table = ROOT / 'activation_behavior/table_s14_three_seeds'
    with TemporaryDirectory() as tmp:
        runpy.run_path(str(table / 'reproduce.py'))['main'](Path(tmp))
        for name in ['first_posts', 'decisions', 'table_s14', 'first_round', 'means']:
            filename = name + '.csv'
            assert (Path(tmp) / filename).read_bytes() == (table / filename).read_bytes(), filename
    print('Table S14 and the first-round comparison match the original intervention histories.')
    for record in runpy.run_path(str(ROOT / 'downstream_branches/recompute.py'))['calculate']():
        print('Downstream branches:', *record)


if __name__ == '__main__':
    check()
