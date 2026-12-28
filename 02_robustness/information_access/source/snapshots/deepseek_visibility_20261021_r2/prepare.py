"""Freeze unchanged simulation rules; change only the external model adapter."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    old=json.loads((PACKAGE/'results/visibility_repeats_gsd1_20261020/run_plan.json').read_text())
    for name,value in old['source_sha256'].items():assert digest(PACKAGE/name)==value,name
    target=ROOT/'package'
    files=[PACKAGE/x for x in ('run_visibility.py','run_group.py','verify_visibility_runs.py','sim/config.yaml','sim/agent_initialization/citizens_var0.7.json')]
    files+=sorted((PACKAGE/'sim').rglob('*.py'))
    for f in files:
        out=target/f.relative_to(PACKAGE);out.parent.mkdir(parents=True,exist_ok=True)
        data=(ROOT/'deepseek_client.py').read_bytes() if out.name=='capped_llm.py' else f.read_bytes()
        if out.exists():assert out.read_bytes()==data,out
        else:out.write_bytes(data)
    baseline=PACKAGE/'experiments/prompt_robustness_20261021'
    for name in ('baseline_rows.json',):shutil.copy2(baseline/name,ROOT/name)
    audit=json.loads((baseline/'baseline_audit/verification.json').read_text())
    assert audit['status']=='passed' and len(audit['societies'])==6
    (ROOT/'qwen_baseline_verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    # Reuse the already checked metric implementation, without its Qwen-specific UI.
    source=(baseline/'report.py').read_text(encoding='utf-8')
    (ROOT/'metrics.py').write_text(source[:source.index('\ndef table(')],encoding='utf-8')
    manifest=dict(protocol='original_optional_board_visibility_v1',model='DeepSeek-Reasoner',
        api_model='deepseek-reasoner',base_url=__import__("os").environ.get("LLM_BASE_URL", ""),seed=42,
        population=225,num_blocks=9,capacity=50,gsd_level=1,max_steps=12,stop_condition='convergence',
        convergence='At least 90% stay for three consecutive rounds',new_societies=6,reused_qwen_societies=6,
        visibilities=['all','neighborhood','own'],board=[False,True],workers=6,
        inference=dict(mode='native reasoning via provider deepseek-reasoner alias',max_tokens=32768,
            temperature='omitted',qwen_thinking_flag='not sent',response_format='prompt JSON, no API constraint',
            requested_model='deepseek-reasoner',returned_model='recorded per response; alias is not a frozen weight identity'),
        qwen_inference=dict(api_model='qwen3-cuc8',temperature=0,max_tokens=4096,thinking=False),
        changed_from_qwen=['model and native inference settings','bounded API transport and response metadata logging'],
        unchanged=['task prompts','utility functions','visibility','optional board','initial residents','seeded order','stopping rule','metrics'],
        technical_smoke=dict(population=4,num_blocks=4,capacity=2,rounds=1,societies=6),
        failure_policy='Halt invalid society; retain its data; no automatic restart. Main batch only after all smoke checks pass.',
        bounds=dict(max_main_decisions=16200,max_requests_per_phase=20000,transport_attempts=3,parser_attempts=6),
        metrics=['eta','R','helping share','selfish share','costly-helping EC','egoistic-gain EC'],
        figure='Same-protocol Qwen and DeepSeek panels, board-on/off across visibility; verified endpoints only.',
        scope='One paired seed, original prompts. Prompt paraphrases remain the separate Qwen batch.',
        source_sha256={str(f.relative_to(target)).replace('\\','/'):digest(f) for f in sorted(target.rglob('*')) if f.is_file() and f.suffix!='.pyc'})
    (ROOT/'plan.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(prepared=True,new_societies=6,unchanged_engine=digest(target/'sim/src/simulation/engine.py')==digest(PACKAGE/'sim/src/simulation/engine.py'),unchanged_prompt=digest(target/'sim/src/prompts.py')==digest(PACKAGE/'sim/src/prompts.py'))))
if __name__=='__main__':main()
