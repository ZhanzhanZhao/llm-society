"""Offline live report for the fixed-protocol repetition; never calls a model."""
import argparse
from datetime import datetime,timezone,timedelta
from html import escape
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,stdev

from analyze_visibility import analyze,CATS,CN,table

ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'results/visibility_repeats_gsd1_20261020'
METRICS=('r','alpha',*CATS)


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,value):
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(p)
def stats(values):
    values=[v for v in values if v is not None and math.isfinite(v)]
    return dict(n=len(values),mean=mean(values) if values else None,sd=stdev(values) if len(values)>1 else None,
        positive=sum(v>1e-9 for v in values),negative=sum(v< -1e-9 for v in values),zero=sum(abs(v)<=1e-9 for v in values))
def value(row,key):return row[key] if key in ('r','alpha') else row['ec'][key]['excess_pp']

def alpha_problem(row):
    """Display diagnostic only: never alter the original fit or its raw values."""
    fit=row.get('alpha_fit') or {};a=row.get('alpha');b=fit.get('beta')
    if row.get('all_first_round_stay'):return '首轮全部停留，无法可靠解释α'
    if a is not None and b is not None and abs(a)>=1e4 and b<=1e-4:
        return '数值边界：α极端、β接近0'
    if a is None:return '未估计α'
    return ''


def summarize(rows,seeds):
    eligible=[r for r in rows if r['status']=='completed' and r['seed'] in seeds]
    groups=[];pairs=[]
    for vis in ('all','neighborhood','own'):
        for board in (False,True):
            runs=[r for r in eligible if r['visibility']==vis and r['board']==board]
            groups.append(dict(visibility=vis,board=board,n=len(runs),
                alpha_degenerate=sum(bool(alpha_problem(r)) for r in runs),
                metrics={k:stats([value(r,k) for r in runs]) for k in METRICS}))
        paired=[]
        for seed in seeds:
            found={r['board']:r for r in eligible if r['visibility']==vis and r['seed']==seed}
            if len(found)!=2:continue
            off,on=found[False],found[True]
            delta={k:value(on,k)-value(off,k) if value(on,k) is not None and value(off,k) is not None else None for k in METRICS}
            paired.append(dict(seed=seed,delta=delta,alpha_degenerate=bool(alpha_problem(off) or alpha_problem(on))))
        pairs.append(dict(visibility=vis,n=len(paired),pairs=paired,
            alpha_degenerate=sum(p['alpha_degenerate'] for p in paired),
            metrics={k:stats([p['delta'][k] for p in paired]) for k in METRICS}))
    return dict(seeds=seeds,groups=groups,paired=pairs)


def report(root):
    plan=read(root/'run_plan.json');manifest=read(root/'repeat_manifest.json')
    cache_path=root/'analysis_cache.json';cache=read(cache_path) if cache_path.exists() else {}
    origin={r['path'] for r in manifest['reused']};rows=[]
    analyzer_hash=hashlib.sha256((ROOT/'analyze_visibility.py').read_bytes()).hexdigest()
    for job in plan['jobs']:
        path=root/job['path'];state_path=path/'simulation_state.json';row=dict(job,reused=job['path'] in origin)
        if state_path.exists():
            state_bytes=state_path.read_bytes();state=json.loads(state_bytes)
            stamp=hashlib.sha256(state_bytes+analyzer_hash.encode()).hexdigest()
            cached=cache.get(job['path'])
            if cached and cached['stamp']==stamp:result=cached['analysis']
            else:
                result=analyze(path,plan);cache[job['path']]=dict(stamp=stamp,analysis=result)
            row.update(result);row['status']='completed' if not row['failed_decisions'] else 'completed_with_failures'
            row['started_decisions']=row['decisions']
        else:
            progress=path/'progress.json';p=read(progress) if progress.exists() else {}
            row.update(status='failed' if p.get('status')=='failed' else 'running' if p else 'pending',
                started_decisions=len(list((path/'calls').glob('*.json'))),progress=p)
        rows.append(row)
    save(cache_path,cache)
    full=summarize(rows,plan['seeds']);fresh=summarize(rows,manifest['fresh_order_seeds'])
    completed=sum(r['status']=='completed' for r in rows);failed=sum(r['status'] in ('failed','completed_with_failures') for r in rows)
    root_state=read(root/'status.json') if (root/'status.json').exists() else {'status':'prepared'}
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),status=root_state['status'],planned=30,
        completed=completed,failed=failed,new_completed=sum(r['status']=='completed' and not r['reused'] for r in rows),
        reused=4,rows=rows,all_seeds=full,fresh_order_seeds=fresh,
        source_analyzer_sha256=analyzer_hash,scope=manifest['scope'],
        metric_note='Original R, free alpha without stay intercept, and original strict-menu EC. Raw degenerate alpha retained in data, not interpreted.')
    save(root/'analysis.json',result)
    def number(v,k='r'):
        if v is None:return '—'
        if abs(v)>1e4:return f'{v:.3g}'
        return f'{v:.4f}' if k in ('r','alpha') else f'{v:.2f}'
    def cell(s,k,degenerate=False):
        if k=='alpha' and degenerate:return f'暂不解释（{degenerate}/{s["n"]}含异常）'
        if not s['n']:return '—'
        return number(s['mean'],k)+((' ± '+number(s['sd'],k)) if s['sd'] is not None else '（n=1）')
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GSD 1 原版规则：五个行动顺序种子重复</title><style>body{font:16px system-ui,"Microsoft YaHei",sans-serif;line-height:1.8;max-width:1250px;margin:30px auto;padding:0 22px;color:#203040}h1{font-size:27px}h2{font-size:21px}.note{padding:14px 18px;background:#edf5f3;border-left:4px solid #26816b}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dce4e8}th{background:#eef2f5}th:first-child,td:first-child{text-align:left}small{color:#567}a{color:#176a98}details{margin:20px 0}</style></head><body><h1>GSD 1 原版规则：五个行动顺序种子重复</h1>'''
    html+=f'<p class="note"><strong>完成 {completed}/30 个社会，其中新增完成 {result["new_completed"]}/26；复用此前4个完整结果。</strong>失败或含失败决策：{failed}。更新时间：{escape(now)}。</p>'
    html+='<p>Qwen3-8B（qwen3-cuc8），GSD 1，温度0；同一初始225人、9区、每区容量50，平均密度0.5。种子42–46只改变居民行动顺序，<strong>不是5个初始布局</strong>。三档可见度 × 有板／无板 × 5个种子，共30个社会。</p>'
    html+='<p>保持原自愿POST／LIKE、顺序迁移、全城留言、跨轮保留高赞一半规则。最多12轮，连续3轮至少90%居民未迁移则停止。本轮没有改提示或调整留言政策。</p>'
    if root_state['status'] in ('completed','completed_with_failures'):
        html+='<p><strong>本批运行已结束。</strong>汇总只纳入完整且无失败的社会；含失败决策的社会保留在明细，不完整配对不补零。</p>'
    elif completed<30:
        html+='<p><strong>运行尚未全部完成。</strong>以下只汇总已完整且无失败的社会；不完整配对不补零，阶段均值不作为最终结论。</p>'
    html+='<h2>1．各条件的原六项指标</h2><p>单元格为社会均值 ± 样本标准差；R、α无量纲，EC为百分点。每个社会只计一次，不把居民或轮次当作重复。</p>'
    html+=table(['条件','完成/计划','R','α','牺牲EC','双赢EC','利己EC','双输EC'],[
        [CN[g['visibility']]+' · '+('有板' if g['board'] else '无板'),f"{g['n']}/5",*[cell(g['metrics'][k],k,g['alpha_degenerate']) for k in METRICS]] for g in full['groups']])
    html+='<p><strong>“α拟合异常”只描述估计器，不表示留言板失效、无人留言或整个社会结果无效。</strong>上表括号给出异常社会数；只要存在异常，该条件α均值暂不解释，R和EC仍照常保留。α仅拟合首轮行为；首轮全停留，或α极端而β接近0时，不能据此推断利己程度。</p>'
    html+='<details><summary>α与留言行为分别发生了什么</summary>'+table(
        ['种子','可见度','留言板','α诊断','首轮迁移','总留言','展示非空板的决策数'],
        [[r['seed'],CN[r['visibility']],'有' if r['board'] else '无',alpha_problem(r) or '未触发上述异常标记',
          r['by_round'][0]['moves'],r['posts'],r['decisions_with_nonempty_board']]
         for r in rows if r['status'] in ('completed','completed_with_failures')])+'</details>'
    html+='<p><small>数值边界标记为报告诊断规则：|α|≥10,000且β≤0.0001，不是显著性检验。原估计值、估计器、仿真和其他指标均未更改。局部信息下，真实收益拟合还会混入未知去处与停留倾向，不能直接当作心理偏好。</small></p>'
    html+='<h2>2．同一种子内：有板 − 无板</h2><p>先在相同种子内作差，再平均这些差值；牺牲EC增加、利己EC降低才分别符合相应行为假设。</p>'
    html+=table(['可见度','完整配对','ΔR','Δα','Δ牺牲EC','Δ双赢EC','Δ利己EC','Δ双输EC'],[
        [CN[g['visibility']],f"{g['n']}/5",*[cell(g['metrics'][k],k,g['alpha_degenerate']) for k in METRICS]] for g in full['paired']])
    html+='<h2>3．新种子43–46：方向是否重复</h2><p>单列未用于上次四组结果的新行动顺序，避免把seed42再次当作新的验证。这里只检验同一布局下的顺序敏感性。</p>'
    html+=table(['可见度','新完整配对','R提高/降低/不变','牺牲EC提高/降低/不变','利己EC降低/提高/不变'],[
        [CN[g['visibility']],f"{g['n']}/4",*[f"{g['metrics'][k][a]}/{g['metrics'][k][b]}/{g['metrics'][k]['zero']}" for k,a,b in (('r','positive','negative'),('altruistic','positive','negative'),('egoistic','negative','positive'))]] for g in fresh['paired']])
    html+='<p>这些次数显示方向是否反复出现；5个种子不足以证明对其他布局或其他模型都成立。新旧结果、负向结果与失败状态均保留。</p>'
    html+='<details open><summary>各社会进度与行为次数</summary>'
    html+=table(['种子','可见度','留言板','来源','状态','轮数','已开始决策','迁移','留言'],[
        [r['seed'],CN[r['visibility']],'有' if r['board'] else '无','复用' if r['reused'] else '新增',r['status'],r.get('rounds','—'),r['started_decisions'],r.get('moves','—'),r.get('posts','—')] for r in rows])+'</details>'
    html+='<details><summary>每个社会的原六项指标</summary>'+table(['种子','可见度','留言板','R','α','牺牲EC','双赢EC','利己EC','双输EC'],[
        [r['seed'],CN[r['visibility']],'有' if r['board'] else '无',*[number(value(r,k),k)+(' †' if k=='alpha' and alpha_problem(r) else '') for k in METRICS]] for r in rows if r['status'] in ('completed','completed_with_failures')])+'</details>'
    html+='<p>† α诊断异常，原值仅供追溯，不用于偏好比较。</p><p><a href="analysis.json">全部分析数据</a> · <a href="repeat_manifest.json">重复与复用说明</a> · <a href="run_plan.json">冻结设置与源码指纹</a>'
    if (root/'verification.json').exists():html+=' · <a href="verification.json">完整轨迹核查</a>'
    html+='</p></body></html>'
    path=root/'report.html';temp=path.with_suffix('.html.tmp');temp.write_text(html,encoding='utf-8');temp.replace(path)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);args=p.parse_args()
    r=report(args.root);print(json.dumps({k:r[k] for k in ('status','completed','new_completed','failed')}))
