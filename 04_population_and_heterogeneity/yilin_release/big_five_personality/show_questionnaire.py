import json
import sys

T = ['Neuroticism', 'Conscientiousness', 'Agreeableness', 'Openness', 'Extraversion']
for m in ['qwen3-8b', 'qwen3-32b']:
    print('==', m, '(N C A O E)')
    for line in open(f'results/questionnaire_{m}.jsonl', encoding='utf-8'):
        r = json.loads(line)
        s = r['scores']
        print(f"  {r['cond']:18s}", ' '.join(f'{s[t]:.1f}' for t in T) if s else 'PARSE FAIL')
        if not s and '--raw' in sys.argv:
            print('     RAW:', repr(r.get('raw'))[:400])
