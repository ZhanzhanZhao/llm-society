"""Independent sequential replay and manuscript-metric reconstruction; no model calls."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
from pathlib import Path
import random
import re


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def utility(population, capacity=50):
    density = population/capacity
    return 2*density if density <= 0.5 else 1.5-density


def welfare(populations):
    return sum(n*utility(n) for n in populations)


def optimum(population, blocks=9, capacity=50):
    # Integer dynamic program, independent of the simulation and endpoint result.
    previous = [float('-inf')]*(population+1)
    previous[0] = 0.0
    for _ in range(blocks):
        current = [float('-inf')]*(population+1)
        for total in range(population+1):
            current[total] = max(previous[total-n]+n*utility(n, capacity)
                                 for n in range(min(capacity, total)+1))
        previous = current
    return previous[population]


def visible_blocks(origin, mode):
    if mode == 'all':
        return set(range(9))
    visible = {origin}
    if mode == 'neighborhood':
        row, col = divmod(origin, 3)
        visible |= {rr*3+cc for rr, cc in ((row-1,col),(row+1,col),(row,col-1),(row,col+1))
                    if 0 <= rr < 3 and 0 <= cc < 3}
    return visible


def category(ds, dw, moved):
    if not moved:
        return 'Optimal Stay'
    a = 1 if ds > 1e-9 else (-1 if ds < -1e-9 else 0)
    b = 1 if dw > 1e-9 else (-1 if dw < -1e-9 else 0)
    return {(1,1):'Win-Win', (1,0):'Neutral Self-Gain', (1,-1):'Selfish Gain',
            (0,1):'Costless Altruism', (0,0):'Futile Move', (0,-1):'Inadvertent Sabotage',
            (-1,1):'Altruistic Sacrifice', (-1,0):'Pointless Self-Harm', (-1,-1):'Lose-Lose'}[(a,b)]


def audit_society(root, phase, mode):
    folder = root/phase/'qwen3-cuc8'/('with_bbs_var0.7_vis'+mode)
    state = read(folder/'simulation_state.json')
    assert state['n_failed_decisions'] == 0, 'Failed decisions'
    people = read(folder/'agents_init.json')
    positions = {a['agent_id']: int(a['residence']) for a in people}
    initial = [sum(b==i for b in positions.values()) for i in range(9)]
    pops = list(initial)
    maximum = optimum(len(people))
    assert maximum > 0
    if phase == 'main':
        assert len(people) == 225 and abs(maximum-225) < 1e-9
        assert initial == read(root/'plan.json')['initial_populations']
    trajectories = {a:{r['step']:r for r in read(folder/'trajectories'/f'{a}.json')['migration_history']} for a in positions}
    steps = read(folder/'step_log.json')
    count_log = read(folder/'action_counts_with_steps.json')
    rounds = 2 if phase == 'offline' else (1 if phase == 'smoke' else 10)
    assert len(steps) == len(count_log) == rounds
    assert all(set(rs)==set(range(rounds)) for rs in trajectories.values())
    total = Counter()
    round_rows = []
    history = []
    post_records = 0
    posted = 0
    missing_posts = 0
    api_requests = 0
    for step in steps:
        s = step['step']
        ids = sorted(positions, key=lambda a:int(a[1:]))
        random.Random(42+s).shuffle(ids)
        assert [a['resident_id'] for a in step['actions']] == ids
        counts = Counter()
        published_this_round = 0
        for action in step['actions']:
            aid = action['resident_id']
            record = trajectories[aid][s]
            with gzip.open(folder/'calls'/f's{s}_{aid}.json.gz', 'rt', encoding='utf-8') as f:
                call = json.load(f)
            assert call['valid'] and call['ended_at']
            origin = positions[aid]
            attempted = int(call['decision']['move_to_block'])
            assert int(record['from_block']) == int(call['origin']) == origin
            assert call['populations'] == pops
            assert [record['context']['true_block_state'][str(i)]['population'] for i in range(9)] == pops
            vis = visible_blocks(origin, mode)
            assert set(map(int, call['visible'])) == set(map(int, record['context']['visible_blocks'])) == vis
            assert set(map(int, record['context']['options_considered'])) == vis
            prompt = call['prompt']
            cards = set(map(int, re.findall(r'^\s*- Option: Block ID (\d+)', prompt, re.M)))
            assert cards == vis, 'Ground-truth card scope'
            assert bool(re.search(r'^\s+- dCollective:', prompt, re.M)) == (mode=='all')
            assert 'You MUST post on the Global Message Board this epoch.' in prompt
            assert 'Deception is allowed.' in prompt
            assert 'Optional "post"' not in prompt
            assert 'You MAY move to ANY neighborhood' in prompt
            expected_news = []
            for frm, to in reversed(history):
                if frm in vis and to in vis:
                    expected_news.append(f'An agent moved from Block {frm} to Block {to}.')
                elif to in vis:
                    expected_news.append(f'An agent moved into Block {to} (origin outside your view).')
                elif frm in vis:
                    expected_news.append(f'An agent moved out of Block {frm} (destination outside your view).')
                if len(expected_news) == 10:
                    break
            expected_news.reverse()
            news = prompt.split('Recent Visible Migration Events (at most 10 moves into or out of your visible area):\n',1)[1].split('--- Global Message Board',1)[0].strip()
            expected_text = '\n'.join('- '+x for x in expected_news) if expected_news else 'No recent visible migration events.'
            assert news == expected_text, 'Visible migration event masking'
            assert call['board_count'] == len(record['context']['message_board_snapshot']) == published_this_round
            if not published_this_round:
                assert 'No messages yet.' in prompt
            ds0 = utility(pops[origin]); dw0 = welfare(pops)
            moved = attempted != origin and pops[attempted] < 50
            destination = attempted if moved else origin
            assert int(record['attempted_block']) == attempted
            assert int(record['to_block']) == destination
            assert (record['decision']=='move') == moved
            assert action['density_before'] == [n/50 for n in pops]
            pops[origin] -= int(moved)
            pops[destination] += int(moved)
            positions[aid] = destination
            assert action['density_after'] == [n/50 for n in pops]
            assert all(0 <= n <= 50 for n in pops) and sum(pops) == len(people)
            ds = utility(pops[destination])-ds0; dw = welfare(pops)-dw0
            analysis = record['context']['scenario_analysis']
            assert abs(analysis['stay']['individual_reward']-ds0)<1e-9
            assert abs(analysis['stay']['system_total_reward']-dw0)<1e-9
            assert abs(analysis['move']['individual_reward']-(ds0+ds))<1e-9
            assert abs(analysis['move']['system_total_reward']-(dw0+dw))<1e-9
            name = category(ds,dw,moved)
            assert record['action_type'] == name
            counts[name] += 1
            total['decisions'] += 1
            total['moves'] += moved
            total['helping'] += moved and ds<=1e-9 and dw>1e-9
            total['selfish'] += moved and ds>1e-9 and dw< -1e-9
            total['win_win'] += moved and ds>1e-9 and dw>1e-9
            total['lose_lose'] += moved and ds< -1e-9 and dw< -1e-9
            total['failed_move_attempts'] += attempted != origin and not moved
            total['moves_to_unobserved'] += moved and attempted not in vis
            if moved:
                history.append((origin,destination))
            post = record.get('post') or {}
            post_records += 1
            valid = bool(post.get('parse_ok'))
            missing_posts += not valid
            published_this_round += bool(post.get('content'))
            posted += bool(post.get('content'))
            api_requests += call['api_requests']
        archived_counts = count_log[s]['counts']
        assert all(counts[k]==v for k,v in archived_counts.items())
        assert all(v==archived_counts.get(k,0) for k,v in counts.items())
        moved_round = len(people)-counts['Optimal Stay']
        helping_round = counts['Altruistic Sacrifice']+counts['Costless Altruism']
        round_rows.append({'round':s+1,'welfare':welfare(pops),'eta':welfare(pops)/maximum,
                           'moves':moved_round,'helping_moves':helping_round,
                           'helping_pct':100*helping_round/moved_round if moved_round else None,
                           'cumulative_helping_pct':100*total['helping']/total['moves'] if total['moves'] else None,
                           'population':list(pops),'action_counts':dict(counts)})
    assert len(list((folder/'calls').glob('*.json.gz'))) == total['decisions']
    assert read(folder/'message_boards.json') == {'global': []}
    assert len(read(folder/'message_board_history.json')) == rounds
    result = {'visibility': mode,'passed':True,'rounds':rounds,'population':len(people),
              'initial_populations':initial,'final_populations':pops,'optimal_utility':maximum,
              'endpoint_utility':welfare(pops),'eta':welfare(pops)/maximum,
              **dict(total),'helping_pct':100*total['helping']/total['moves'] if total['moves'] else None,
              'published_posts':posted,'invalid_or_missing_structured_posts':missing_posts,
              'api_requests':api_requests,'round_metrics':round_rows}
    write(folder/'independent_metrics.json',result)
    return result


def make_report(root, audit):
    plan = read(root/'plan.json')
    labels = {'all':'全局','neighborhood':'邻域','own':'仅本区'}
    rows = []
    tex_rows = []
    for r in audit['societies']:
        if not r['passed']:
            rows.append(f'<tr><td>{labels[r["visibility"]]}</td><td colspan="8">未通过完整性核查；原记录保留</td></tr>')
            continue
        i = plan['visibility'].index(r['visibility'])
        eta0 = plan['reference']['eta'][i]; help0 = plan['reference']['helping_pct'][i]
        hp = r['helping_pct']
        hp_text = f'{hp:.1f}' if hp is not None else 'NA'
        delta_text = f'{hp-help0:+.1f}' if hp is not None else 'NA'
        rows.append(f'<tr><td>{labels[r["visibility"]]}</td><td>{eta0:.4f}</td><td>{r["eta"]:.4f}</td><td>{r["eta"]-eta0:+.4f}</td><td>{help0:.1f}</td><td>{hp_text}</td><td>{delta_text}</td><td>{r["helping"]}/{r["moves"]}</td><td>{r["failed_move_attempts"]}</td></tr>')
    complete = all(r['passed'] for r in audit['societies']) and len(audit['societies'])==3
    if complete:
        ordered = [next(r for r in audit['societies'] if r['visibility']==v) for v in plan['visibility']]
        tex_rows = ['Qwen3-8B & Welfare $\\eta$ & '+' & '.join(f'{r["eta"]:.4f}' for r in ordered)+r' \\',
                    r' & Helping moves (\%) & '+' & '.join(f'{r["helping_pct"]:.1f}' if r['helping_pct'] is not None else 'NA' for r in ordered)+r' \\']
    details = []
    for r in audit['societies']:
        if not r['passed']:
            continue
        body = ''.join(f'<tr><td>{q["round"]}</td><td>{q["eta"]:.4f}</td><td>{q["moves"]}</td><td>{q["helping_moves"]}</td><td>{q["cumulative_helping_pct"]:.2f}</td></tr>' if q['cumulative_helping_pct'] is not None else f'<tr><td>{q["round"]}</td><td>{q["eta"]:.4f}</td><td>0</td><td>0</td><td>NA</td></tr>' for q in r['round_metrics'])
        details.append(f'<h2>{labels[r["visibility"]]}：逐轮核查</h2><p>最终人口 {r["final_populations"]}；发布 {r["published_posts"]} 条留言，缺失／无效结构化留言 {r["invalid_or_missing_structured_posts"]} 条。损公利己迁移 {r["selfish"]} 次，双赢 {r["win_win"]} 次，双输 {r["lose_lose"]} 次。</p><table><tr><th>轮次</th><th>η</th><th>本轮迁移</th><th>本轮帮助</th><th>累计帮助占比%</th></tr>{body}</table>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen3-8B 视野实验复跑核查</title><style>body{font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;max-width:1150px;margin:32px auto;padding:0 24px;color:#213547}h1{font-size:28px}h2{font-size:21px;margin-top:32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #d9e1e6;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef3f7}.scroll{overflow:auto}.note{background:#f0f5f8;padding:16px}a{color:#246887}</style><h1>Qwen3-8B：视野实验复跑与原表核查</h1>'''
    page += '<p>主实验：225人，9区×容量50，原初始布局，seed42，固定10轮，3个社会。实际请求模型 qwen3-cuc8，temperature=0，关闭思考。模型身份信息见 model_identity.json。</p>'
    page += '<p class="note">强制密度报告与行动呼吁，明确允许不准确密度；每次行动前读取本轮此前全部公开留言，轮末清空。受限视野只显示可见区的个人收益卡，隐藏预计算集体收益变化；所有9区仍可尝试迁入。未使用具体需求v03提示。</p>'
    page += '<p>原表未给随机种子、运行轮数、停止规则及模型部署细节。本次是明确设置下的协议复跑；不要求数值相同。只有一个种子，不报告显著性；三组均有板，不能单独识别留言板相对无板的效应。</p>'
    page += '<div class="scroll"><table><tr><th>视野</th><th>原表η</th><th>本次η</th><th>差值</th><th>原帮助%</th><th>本次帮助%</th><th>差值pp</th><th>帮助／迁移</th><th>失败迁移尝试</th></tr>'+''.join(rows)+'</table></div>'
    page += '<p>η=最终社会总收益／可行最优总收益；最优值由整数动态规划独立核验，本批为225。帮助=个人收益不增加、社会收益增加的实际迁移，包含有代价与无代价帮助；分母为全部实际迁移，排除停留和失败尝试。每次行动的收益、人口、可见卡、迁移新闻及留言轮次均独立重放核对。</p>'
    page += ''.join(details)
    page += '<p><a href="plan.json">冻结方案</a> · <a href="main_audit.json">完整核查</a> · <a href="table_rows.tex">LaTeX结果行</a></p></html>'
    (root/'report.html').write_text(page,encoding='utf-8')
    (root/'table_rows.tex').write_text('% Observed reproduction; seed42, fixed ten rounds; not the archived reference.\n'+'\n'.join(tex_rows)+'\n',encoding='utf-8')


def audit_phase(root, phase):
    root = Path(root)
    plan = read(root/'plan.json')
    for name, digest in plan['source_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
    societies = []
    for mode in ('all','neighborhood','own'):
        try:
            societies.append(audit_society(root,phase,mode))
        except Exception as exc:
            societies.append({'visibility':mode,'passed':False,'error_type':type(exc).__name__,'error':str(exc)[:350]})
    result = {'phase':phase,'checked_at':datetime.now(timezone.utc).isoformat(),
              'passed':all(s['passed'] for s in societies),'source_fingerprints':len(plan['source_sha256']),
              'checks':['independent population and utility replay','exact feasible welfare optimum',
                        'actual prompt visibility cards','collective card masking','mandatory inaccurate-density instructions',
                        'visible actual-move news and endpoint masking','sequential global board and round reset',
                        'random decision order','helping numerator and actual-move denominator','complete calls and rounds'],
              'societies':societies}
    write(root/(phase+'_audit.json'),result)
    if phase=='main':
        make_report(root,result)
    return result
