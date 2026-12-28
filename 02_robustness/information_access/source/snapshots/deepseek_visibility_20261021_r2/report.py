"""Publish only endpoints whose trajectories passed the independent replay."""
from pathlib import Path
from datetime import datetime,timezone
from html import escape
import json
from metrics import summarize

ROOT=Path(__file__).resolve().parent
VIS=('all','neighborhood','own')
LABELS={'all':'全局','neighborhood':'邻域','own':'本区'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def fmt(x,d=3):return '—' if x is None else f'{x:.{d}f}'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def main():
    rows=[]
    for r in read(ROOT/'baseline_rows.json'):
        rows.append(dict(model='Qwen3-8B',visibility=r['visibility'],board=r['board'],status='verified',
            seed=42,rounds=r['rounds'],decisions=r['decisions'],moves=r['moves'],eta=r['poa'],R=r['r'],
            helping_percent=r['helping_percent'],selfish_percent=r['selfish_percent'],ec=r['ec'],source='reused'))
    out=ROOT/'results';plan=read(out/'run_plan.json') if (out/'run_plan.json').exists() else None
    jobs=plan['jobs'] if plan else [dict(visibility=v,board=b) for v in VIS for b in (False,True)]
    for i,job in enumerate(jobs):
        r=dict(model='DeepSeek-Reasoner',visibility=job['visibility'],board=job['board'],seed=42,status='queued',source='new')
        if plan:
            folder=out/job['path'];audit=ROOT/'audits/results'/str(i)/'result.json'
            if audit.exists() and read(audit)['status']=='passed':
                r.update(summarize(folder,plan));r['status']='verified';r['audit']='audits/results/'+str(i)+'/verification.json'
                s=read(folder/'simulation_state.json');r['usage']={k:s.get(k,0) for k in ('prompt_tokens','completion_tokens')}
            elif (folder/'progress.json').exists():
                progress=read(folder/'progress.json');r['status']=progress['status'];r['step']=progress.get('step')
                r['started_decisions']=sum(1 for _ in (folder/'calls').glob('*.json'))
                if r['status']=='completed':r['status']='awaiting_audit'
        rows.append(r)
    pairs=[]
    for model in ('Qwen3-8B','DeepSeek-Reasoner'):
        for v in VIS:
            found={r['board']:r for r in rows if r['model']==model and r['visibility']==v and r['status']=='verified'}
            if len(found)!=2:continue
            off,on=found[False],found[True]
            delta={k:on[k]-off[k] if on.get(k) is not None and off.get(k) is not None else None for k in ('eta','R','helping_percent','selfish_percent')}
            delta.update({k:on['ec'][k]['excess_pp']-off['ec'][k]['excess_pp'] if on['ec'][k]['excess_pp'] is not None and off['ec'][k]['excess_pp'] is not None else None for k in ('altruistic','egoistic')})
            pairs.append(dict(model=model,visibility=v,delta=delta))
    state=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {'status':'prepared','phase':'preflight'}
    completed=sum(r['model']=='DeepSeek-Reasoner' and r['status']=='verified' for r in rows)
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),status=state,rows=rows,pairs=pairs,
        verified_deepseek=completed,planned_deepseek=6,seed=42,
        metric_note='Helping share: delta welfare > 0 and delta personal <= 0, divided by realized moves. Selfish share: delta welfare < 0 and delta personal > 0. EC uses strict nonzero move menu, feasible destinations and stay; opportunities, not moves, are its denominator. Zero moves gives undefined shares.',
        scope='Original optional board; one paired seed; native inference settings differ by model. Mandatory-report S8 is a separate protocol.')
    write(ROOT/'analysis.json',result)
    statuses={'verified':'已核查','queued':'待开始','calling':'决策中','starting':'启动中','failed':'已停止，保留记录','awaiting_audit':'等待核查'}
    phase={'preflight':'连接检查','budget_probe':'推理输出上限验证','smoke':'小规模检查','results':'正式实验'}.get(state.get('phase'),state.get('phase','准备中'))
    body='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepSeek 补充实验与论文图表</title><style>
    :root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f5f6f3;color:#20362e;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1230px;margin:auto;padding:44px 26px}header{border-bottom:1px solid #cdd8d2;padding-bottom:28px}.eyebrow{font-size:12px;letter-spacing:.16em;color:#547b68}h1{font-size:clamp(27px,4vw,42px);line-height:1.25;margin:14px 0}h2{font-size:23px;margin:0 0 14px}p{margin:10px 0}.muted{color:#64766e}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin:25px 0}.card,section{background:white;border:1px solid #dbe2dc;border-radius:15px;padding:23px}.big{font-size:30px;font-weight:650;line-height:1.3}section{margin:20px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:11px 10px;border-bottom:1px solid #e4e9e5;text-align:right;white-space:nowrap}th{background:#edf3ef}th:first-child,td:first-child{text-align:left}a{color:#166c58}img{width:100%;height:auto}.tag{background:#e7f1eb;padding:5px 11px;border-radius:20px;display:inline-block;font-size:13px}.note{border-left:3px solid #a2bba8;padding-left:15px}.links{display:flex;gap:15px;flex-wrap:wrap}code{font-size:13px}footer{font-size:13px;color:#64766e}@media(max-width:650px){main{padding:25px 13px}.cards{grid-template-columns:1fr}.card{padding:15px}.big{font-size:24px}section{padding:17px}}
    </style></head><body><main><header><div class="eyebrow">CHICHEN · MODEL EXTENSION · 21 OCT 2026</div><h1>视野 × 留言板<br>DeepSeek 补充实验与论文图表</h1><p>与 Qwen 使用相同的任务提示词、初始城市和停止规则，检验结论能否跨模型保持。</p>'''
    body+=f'<span class="tag">{escape(phase)} · {escape(state["status"])}</span><p class="muted">数据更新时间（UTC）：{result["updated_at"][:19].replace("T"," ")}</p></header>'
    body+=f'<div class="cards"><div class="card"><div class="muted">DeepSeek 正式结果已核查</div><div class="big">{completed} / 6 组</div></div><div class="card"><div class="muted">Qwen 同协议对照</div><div class="big">6 组已核查</div></div><div class="card"><div class="muted">本轮新增范围</div><div class="big">1 个模型 · 1 个种子</div></div></div>'
    body+='<section><h2>新增图：同协议、跨模型对照</h2><p>三列分别展示福利恢复 R、牺牲型帮助 EC、利己获益 EC。蓝色为无留言板，橙色为有留言板；横轴为全局、邻域、本区。</p><img src="comparison.png" alt="Qwen 与 DeepSeek 在三档视野和有无留言板条件下的福利及行为对照图"><p class="muted">点只来自完成并通过轨迹回放核查的结果；等待中的 DeepSeek 条件保留空位。每格一个种子，图中不绘制误差条。帮助 EC 与下表帮助比例是不同指标。</p><div class="links"><a href="comparison.svg">矢量图 SVG</a><a href="comparison.png">图片 PNG</a><a href="analysis.json">图表数据</a></div></section>'
    body+='<section><h2>配套表：全部条件与指标</h2>'+table(['模型','视野','留言板','状态','轮数','实际移动','η','R','帮助%','利己%','帮助EC','利己EC'],[[r['model'],LABELS[r['visibility']],'有' if r['board'] else '无',statuses.get(r['status'],r['status'])+((' · 第'+str(r['step']+1)+'轮 / '+str(r.get('started_decisions',0))+'次') if r.get('step') is not None else ''),r.get('rounds','—'),r.get('moves','—'),*[fmt(r.get(k)) for k in ('eta','R','helping_percent','selfish_percent')],*[fmt(r.get('ec',{}).get(k,{}).get('excess_pp'),2) for k in ('altruistic','egoistic')]] for r in rows])
    body+='<p class="muted">η = 最终福利 / 最优福利；R 为按基准重标度的恢复率。帮助比例 = 提高福利且不提高个人收益的实际移动占比；利己比例 = 提高个人收益且损害福利的实际移动占比。没有实际移动时，占比记为“—”。EC 是扣除可选动作结构后的超额选择率，单位为百分点。</p></section>'
    body+='<section><h2>留言板效应：有板 − 无板</h2>'+table(['模型','视野','ΔR','Δ帮助比例（百分点）','Δ利己比例（百分点）','Δ帮助EC','Δ利己EC'],[[p['model'],LABELS[p['visibility']],*[fmt(p['delta'][k]) for k in ('R','helping_percent','selfish_percent','altruistic','egoistic')]] for p in pairs])+'<p class="muted">各指标分别比较方向。ΔR、Δ帮助EC 为正表示相应指标提高；Δ利己EC 为正表示更多利己获益选择。数值如实保留，六组完整前不概括 DeepSeek 的总体方向。</p></section>'
    body+='<section><h2>本轮设置与论文放置</h2><p>推理输出上限统一为 32,768 token。初次 8,192-token 试跑出现截断，已保留并排除；修正版先复核三条曾截断的实际提示词，再通过六组小规模检查后启动正式实验。<a href="../deepseek_visibility_20261021/report.html">查看初次试跑记录</a>。</p><p>225 名居民，9 个区，每区容量 50；seed 42；三档直接视野 × 有无自愿留言板；最多 12 轮，连续三轮至少 90% 居民留在原地时停止。</p><p>建议把这张对照图放在视野与留言板的消融分析旁，完整数值表放补充材料。原 S8 是强制密度报告协议，继续单独报告；本轮直接补“有无留言板”的跨模型证据。两种提示词改写仍由已有的 Qwen 鲁棒性批次检验。</p><p class="note">DeepSeek 使用用户指定接口的 <code>deepseek-reasoner</code>，保留原生推理；Qwen 对照为关闭推理、temperature=0。提示词、环境和指标一致，模型各自的推理设置明确记录。<a href="#">DeepSeek 官方推理模式说明</a>。</p><div class="links"><a href="plan.json">完整实验设置</a><a href="qwen_baseline_verification.json">Qwen 对照核查</a><a href="status.json">运行状态</a></div></section>'
    if state.get('error'):body+='<section><h2>需要检查的运行问题</h2><p>'+escape(str(state['error']))+'</p></section>'
    if completed==6:
        body+='<section><h2>论文插入文件</h2><p><a href="manuscript_table.tex">完整结果表 LaTeX</a> · <a href="manuscript_figure.tex">图与图注 LaTeX</a></p></section>'
        tex=['% Generated only from six verified DeepSeek endpoints and six verified Qwen endpoints.','\\begin{table}[htbp]','\\centering','\\caption{Visibility and optional-board ablation with a paired seed (42). Each condition uses 225 residents and identical task rules. Helping and selfish shares use realized moves; dashes denote no moves. Native inference settings differ by model.}','\\label{tab:visibility_deepseek_replication}','\\begin{tabular}{lllrrrrr}','\\toprule','Model & Visibility & Board & $\\eta$ & $R$ & Moves & Helping (\\%) & Selfish (\\%) \\\\','\\midrule']
        names={'all':'Full','neighborhood':'Neighborhood','own':'Own block'}
        for r in rows:tex.append(' & '.join([r['model'],names[r['visibility']],'On' if r['board'] else 'Off',fmt(r['eta'],4),fmt(r['R'],4),str(r['moves']),fmt(r['helping_percent'],2).replace('—','--'),fmt(r['selfish_percent'],2).replace('—','--')])+' \\\\')
        tex+=['\\bottomrule','\\end{tabular}','\\end{table}']
        (ROOT/'manuscript_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
        (ROOT/'manuscript_figure.tex').write_text('\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{comparison.png}\n\\caption{Visibility and optional-board ablation in Qwen3-8B and DeepSeek-Reasoner. Each point is one completed and independently verified society with seed 42. Welfare recovery and opportunity-adjusted costly-helping and egoistic-gain excess choice (EC, percentage points) are shown under three levels of direct observation. Task rules and initialization are shared; native inference settings differ by model.}\n\\label{fig:visibility_deepseek_replication}\n\\end{figure}\n',encoding='utf-8')
    body+='<footer>先完成六组并核查，再将新增结果整合进论文。API 密钥不写入本页、图表或实验压缩包。</footer></main></body></html>'
    (ROOT/'report.html').write_text(body,encoding='utf-8')
    print(json.dumps(dict(verified_deepseek=completed,phase=state.get('phase'),status=state['status'])))
if __name__=='__main__':main()
