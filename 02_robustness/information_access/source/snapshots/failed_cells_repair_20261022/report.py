"""Publish recovery status and insert a current repair notice in the existing reports."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from html import escape
import json
import os
import re
import sys
from recovery import ROOT,read,write,now

PROJECT=ROOT.parents[2]
OUT=PROJECT/'output/experiment_update_20261022'
names={'qwen':'Qwen · 调整顺序 × 邻域 × 有板','deepseek':'DeepSeek · 本区 × 有板'}
rows=[];verified=[];progresses={}
for name,label in names.items():
    folder=ROOT/'results'/name
    job=read(ROOT/'plan.json')['jobs'][name]
    progress_paths=list(folder.glob('seed42/*/*/progress.json'))
    progress=read(progress_paths[0]) if progress_paths else {}
    outcome=read(folder/'outcome.json') if (folder/'outcome.json').exists() else {}
    local=read(folder/'local_verification.json') if (folder/'local_verification.json').exists() else {}
    if local.get('status')=='passed':
        status='补跑完成并核查';verified.append(name);m=local['metrics']
        detail=f"{m['rounds']} 轮 · {m['decisions']:,} 次决策 · η = {m['eta']:.4f}"
    elif outcome.get('status')=='verified':status='已完成，正在下载核查';detail='待本地独立复核'
    elif outcome.get('status') in ('failed','audit_failed'):status='补跑中止';detail=outcome.get('error',{}).get('type','核查失败') if outcome.get('error') else '核查失败'
    else:
        status='断点补跑中'
        detail=f"第 {progress.get('step',0)+1} 轮 · 新增 {progress.get('new_decisions',0)} 次决策" if 'step' in progress else '正在恢复原状态'
    progresses[name]=dict(status=status,detail=detail,outcome=outcome,local_verification=local)
    rows.append([label,status,detail])
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%m月%d日 %H:%M')
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两组缺失实验补跑</title><style>body{font:15px/1.8 system-ui,"Microsoft YaHei",sans-serif;color:#18372d;max-width:1050px;margin:30px auto;padding:0 20px}h1{font-size:27px}h2{font-size:20px}table{width:100%;border-collapse:collapse}th,td{padding:12px;text-align:left;border-bottom:1px solid #dfe6df}a{color:#17674d}.note{background:#eef5ef;padding:15px;border-radius:8px}.scroll{overflow-x:auto}.small{font-size:13px;color:#64766c}</style>'
page+=f'<a href="../../../output/experiment_update_20261022/index.html">← 完整实验结果</a><h1>两组缺失实验补跑</h1><p class="small">{stamp} · 香港时间 · 自动同步，刷新可查看最新进度</p><p class="note">已核查完成 {19+len(verified)} / 21 组正式条件。此前 19 组结果保留，只续跑两组缺失条件。</p><div class="scroll"><table><tr><th>条件</th><th>状态</th><th>当前情况</th></tr>'
for row in rows:page+='<tr>'+''.join('<td>'+escape(value)+'</td>' for value in row)+'</tr>'
page+='</table></div><h2>修复了什么</h2><p><strong>格式错误：</strong>原回复明确选择 7 号区，但把 [POST] 留言写在字段外。修复器将完整留言原样放回 thinking，保留原选择、推理文字和原始回复。无法明确解析的回复会保留并重试。</p><p><strong>API 故障：</strong>对 503、限流、超时等暂时故障采用最多 12 次逐级等待重试；同一个决策成功后才继续推进城市状态。</p><h2>恢复前已核查</h2><p>12,571 条已有有效回复的解析结果保持一致；Qwen 的 1,849 次、DeepSeek 的 1,047 次有效决策逐条重放，提示词与人口、收益、留言板等完整轨迹和原记录一致。Qwen 额外恢复 1 条格式错误回复。原任务提示词、模型参数、初始城市与停止规则保持一致。</p>'
if verified:
    page+='<h2>已补齐的终点结果</h2><table><tr><th>条件</th><th>福利 η</th><th>帮助 %</th><th>利己 %</th><th>迁移数</th></tr>'
    for name in verified:
        m=progresses[name]['local_verification']['metrics']
        vals=[names[name],f"{m['eta']:.4f}",('—' if m['helping_percent'] is None else f"{m['helping_percent']:.2f}"),('—' if m['selfish_percent'] is None else f"{m['selfish_percent']:.2f}"),str(m['moves'])]
        page+='<tr>'+''.join('<td>'+escape(v)+'</td>' for v in vals)+'</tr>'
    page+='</table>'
page+='<p class="small"><a href="parser_verification.json">解析回归核查</a> · <a href="plan.json">恢复方案与原始记录哈希</a> · <a href="sync_status.json">同步状态</a></p></html>'
(ROOT/'report.html').write_text(page,encoding='utf-8')
write(ROOT/'delivery_status.json',dict(updated_at=now(),verified_repairs=verified,formal_verified=19+len(verified),jobs=progresses))
for target in [OUT/'index.html',PROJECT/'output/manuscript_revision_20261021/changes.html',PROJECT/'output/experiment_cleanup_20261021/index.html']:
    if not target.exists():continue
    content=target.read_text(encoding='utf-8')
    content=re.sub(r'<!-- REPAIR_STATUS_START -->.*?<!-- REPAIR_STATUS_END -->','',content,flags=re.S)
    link=os.path.relpath(ROOT/'report.html',target.parent).replace('\\','/')
    summary='；'.join(names[name]+'：'+progresses[name]['status'] for name in names)
    banner=f'<!-- REPAIR_STATUS_START --><div style="margin:14px 0;padding:14px 18px;border:1px solid #bfd8c6;border-radius:8px;background:#eef5ef;color:#18372d;font:14px/1.8 system-ui,Microsoft YaHei"><strong>{stamp} 补跑更新：</strong>{escape(summary)}。<br>目前 {19+len(verified)}/21 组已核查；下方原批次失败记录保留。<a href="{escape(link)}">查看补跑进度与已补齐结果</a></div><!-- REPAIR_STATUS_END -->'
    if re.search(r'<main\b[^>]*>',content):content=re.sub(r'(<main\b[^>]*>)',lambda m:m.group(1)+banner,content,count=1)
    else:content=re.sub(r'(</h1>)',lambda m:m.group(1)+banner,content,count=1)
    target.write_text(content,encoding='utf-8')
print(json.dumps(dict(verified_repairs=verified,report=str(ROOT/'report.html'))))
