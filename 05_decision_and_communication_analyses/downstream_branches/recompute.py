"""Reproduce the selected-sacrifice table from observed and regenerated five-decision branches."""
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def utility(n):
    density = n / 50
    return 2 * density if density <= 0.5 else 1.5 - density


def move_values(event):
    populations = [event['context']['options_considered'][str(i)]['population'] for i in range(9)]
    origin, target = int(event['from_block']), int(event['to_block'])
    own_before = utility(populations[origin])
    total_before = sum(n * utility(n) for n in populations)
    populations[origin] -= 1
    populations[target] += 1
    return (utility(populations[target]) - own_before, total_before,
            sum(n * utility(n) for n in populations))


def calculate():
    results = {'Qwen3-8B': [], 'GLM-4.7': []}
    with ZipFile(ROOT / 'focal_events.zip') as inputs, ZipFile(ROOT / 'glm_observed_windows.zip') as glm:
        for path in inputs.namelist():
            if '利他-焦点/' not in path or not path.endswith('/decisions.jsonl'):
                continue
            focus = path.split('/')[-2]
            stay = [json.loads(line) for line in inputs.read(path).splitlines()]
            assert len(stay) == 5
            if 'qwen3-8b/' in path:
                model = 'Qwen3-8B'
                event_path = '微观行为/运行/qwen3-8b/Qwen3-8B_全部利他焦点/historical_events/' + focus + '.json'
                event = json.loads(inputs.read(event_path))
                personal, initial, observed = event['du'], event['U0'], event['original_U']
                actors = event['followup_actor_ids']
            else:
                model = 'GLM-4.7'
                window = json.loads(glm.read(focus + '.json'))['observed']
                personal, initial, _ = move_values(window[0]['record'])
                observed = [move_values(r['record'])[2] for r in window]
                actors = [r['resident'] for r in window[1:]]
            assert list(actors) == [r['actor_id'] for r in stay]
            assert abs(initial - stay[0]['U_before']) < 1e-7
            gain = observed[0] - initial
            if personal < -1e-9 and gain > 1e-9:
                final_difference = observed[-1] - stay[-1]['U_after']
                results[model].append((gain, final_difference - gain, final_difference))
    expected = {'Qwen3-8B': (257, 1.083580, 0.165292, 1.248872),
                'GLM-4.7': (82, 1.000976, -1.200488, -0.199512)}
    for model, cases in results.items():
        summary = (len(cases), *(round(mean(column), 6) for column in zip(*cases)))
        if summary != expected[model]:
            raise ValueError(f'Branch results disagree for {model}: {summary}')
        yield (model, *summary)


if __name__ == '__main__':
    print('model,strict_sacrifices,initial_gain,additional_change_by_five,total_difference_at_five')
    for row in calculate():
        print(*row, sep=',')
