"""Calculate the common-model averages in the December strategic-guidance table."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FILES = [HERE / 'gsd0/excess_choice_results.json',
         HERE.parents[1] / '01_main_experiment/results/excess_choice_results.json',
         HERE / 'gsd2/excess_choice_results.json']


def main():
    records = [json.loads(path.read_bytes())['runs'] for path in FILES]
    models = [{row['model_key'] for row in rows} for rows in records]
    out = csv.writer(sys.stdout)
    out.writerow(['common_models', 'GSD', 'board', 'R', 'alpha', 'sacrifice_bias_pp'])
    for levels in [(0, 1), (0, 1, 2)]:
        common = set.intersection(*(models[level] for level in levels))
        for level in levels:
            for condition in ['Absent', 'Present']:
                summaries = []
                for model in sorted(common):
                    rows = [r for r in records[level] if r['condition'] == condition and r['model_key'] == model]
                    fits = [r['alpha_fit']['alpha'] for r in rows if r['alpha_fit']['alpha'] is not None]
                    biases = [100 * r['categories']['altruistic']['excess_rate'] for r in rows
                              if r['categories']['altruistic']['excess_rate'] is not None]
                    summaries.append((mean(r['macro']['welfare_recovery'] for r in rows),
                                      mean(fits) if fits else None, mean(biases) if biases else None))
                out.writerow([len(common), level, condition,
                              *(mean(v for v in values if v is not None) for values in zip(*summaries))])


if __name__ == '__main__':
    main()
