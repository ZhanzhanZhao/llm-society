"""Reproduce Table S8 from the run-level results at each guidance level.

Average runs within each model, then weight models equally. For each row,
group models by the sign of their unrounded mean altruistic-sacrifice bias.
The gap is mean recovery in the positive group minus that in the negative group.
"""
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
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['common_models', 'GSD', 'board', 'R', 'alpha', 'sacrifice_bias_pp',
                  'positive_bias_models', 'negative_bias_models', 'R_positive_bias',
                  'R_negative_bias', 'R_gap'])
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
                positive = [r for r, _, bias in summaries if bias is not None and bias > 0]
                negative = [r for r, _, bias in summaries if bias is not None and bias < 0]
                if not positive or not negative or len(positive) + len(negative) != len(common):
                    raise ValueError(f'Expected two groups covering all models at GSD {level}, board {condition}')
                r_pos, r_neg = mean(positive), mean(negative)
                out.writerow([len(common), level, condition,
                              *(mean(v for v in values if v is not None) for values in zip(*summaries)),
                              len(positive), len(negative), r_pos, r_neg, r_pos - r_neg])


if __name__ == '__main__':
    main()
