"""Validate recovery and behavioral measures from the archived individual trajectories."""
import argparse
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from conditional_probability import compute_run
from welfare_recovery import recovery


ARCHIVE = Path(__file__).resolve().parents[2]
MAIN = ARCHIVE / '01_main_experiment'
ROBUST = ARCHIVE / '02_robustness'
COHORTS = {
    'main': (MAIN / 'data', MAIN / 'results/excess_choice_results.json'),
    'gsd0': (ROBUST / 'strategic_guidance/gsd0', 'excess_choice_results.json'),
    'gsd2': (ROBUST / 'strategic_guidance/gsd2', 'excess_choice_results.json'),
    'initial': (ROBUST / 'initial_placement', 'run_estimates.json'),
}


def check(value, expected):
    if expected is None or value is None:
        assert value is expected, (value, expected)
    else:
        assert math.isclose(value, expected, abs_tol=1e-8), (value, expected)


def verify(root, source, fit):
    initial = 'all_decisions' in source
    record = compute_run(root, source.get('model_key', source['model']), source.get('seed'),
                         source.get('condition', source.get('board')), root / source['source'],
                         model_label=source['model'])
    assert record['source_sha256'] == source['source_sha256']
    assert record['decisions'] == source['all_decisions' if initial else 'decisions']
    assert record['behavioral_decisions'] == source['eligible_decisions' if initial else 'behavioral_decisions']
    macro = record['macro']
    assert macro['populations'] == (source['endpoint_counts'] if initial else source['macro']['populations'])
    check(recovery(macro['poa']), source['recovery'] if initial else source['macro']['welfare_recovery'])
    for cat in ('altruistic', 'win_win', 'egoistic', 'lose_lose'):
        calc = record['categories'][cat]
        for key in ('opportunities', 'selected'):
            assert calc[key] == (source[key][cat] if initial else source['categories'][cat][key])
        bias = None if not calc['opportunities'] else calc['conditional_rate'] - calc['uniform_baseline_mean']
        if initial:
            check(None if bias is None else bias * 100, source['bias'][cat])
        else:
            check(bias, source['categories'][cat]['excess_rate'])
    if fit:
        from gsd0_multiseed_tables import fit_alpha
        fitted = fit_alpha(record, root, {}, {})['fit']
        expected = source['alpha'] if initial else source['alpha_fit']['alpha']
        if expected is None:
            assert fitted['alpha'] is None
        else:
            assert math.isclose(fitted['alpha'], expected, abs_tol=1e-4), (fitted['alpha'], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', choices=COHORTS)
    parser.add_argument('--index', type=int, default=0, help='Zero-based run index in the saved results.')
    parser.add_argument('--all', action='store_true', help='Replay every archived run in this cohort.')
    parser.add_argument('--fit', action='store_true', help='Also re-estimate the first-round model with NumPy/SciPy.')
    args = parser.parse_args()
    folder, results = COHORTS[args.cohort]
    data = json.loads((folder / results).read_bytes())
    rows = data if isinstance(data, list) else data['runs']
    chosen = rows if args.all else [rows[args.index]]
    with ZipFile(folder / 'runs.zip') as archive:
        files = defaultdict(list)
        for name in archive.namelist():
            run = name.split('/trajectories/')[0] if '/trajectories/' in name else name.rsplit('/', 1)[0]
            if '/trajectories/' in name or name.endswith('/simulation_state.json'):
                files[run].append(name)
        for row in chosen:
            with tempfile.TemporaryDirectory() as work:
                archive.extractall(work, files[row['source']])
                verify(Path(work), row, args.fit)
    print(f"Verified {len(chosen)} {args.cohort} runs, {sum(r.get('decisions', r.get('all_decisions')) for r in chosen)} decisions.")


if __name__ == '__main__':
    main()
