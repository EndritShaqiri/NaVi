"""Bounded SCC DPO stages and an outcome-blind, audited five-arm comparison."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from navisec.choice_panel import write_json
from navisec.choice_panel_data import read_cti, defensive_candidate
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.grpo_confirmation import FOUNDATION, read_arm, score as score_final
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex
from navisec.train_grpo import SFT_SHA
from navisec.train_sft import BASE_MODEL, BASE_REVISION
from navisec.v3_baseline import (MMLU_REPO, MMLU_REVISION, checked, literal_key,
    exposed_ids, select_mmlu, paired, generation_counts)
from navisec.v3_experiment import baseline_inputs, read_scores, launch
from navisec.v4_data import BASELINE, V3, OLD_FINAL, known_evaluations, load, rank
from navisec.v4_train import verify_files

BASELINE_SHA = '0a88022bb3a53a1f66352662c9e83ca9d62ec26db0f70e3a6e25933399ed6538'
FOUNDATION_REV = '9e6bb1f70b402e55bbf68cfd7abf88458daf09b3'
COUNTS = {'defensive_cti_mcq':200, 'mmlu_confirmation':1140, 'seceval_single':200,
          'legacy_defensive_cti_mcq':100, 'legacy_tiny_mmlu':100}
RECIPES = {'low':('dpo',5e-7), 'high':('dpo',2e-6), 'control':('sft',1e-5)}


def gate(reference, candidate):
    a, b = reference['tasks'], candidate['tasks']
    cyber, general = 'defensive_cti_mcq', 'mmlu_development'
    if any(x[cyber]['n'] != 200 or x[general]['n'] != 570 for x in (a,b)):
        raise ValueError('Selection requires complete development panels')
    c = b[cyber]['correct']-a[cyber]['correct']
    g = b[general]['subject_macro']-a[general]['subject_macro']
    fmt = all(candidate['free_generation'][k] <= reference['free_generation'][k] for k in ('invalid','truncated'))
    return {'pass':c >= 2 and g >= -1e-9 and fmt, 'cyber_delta_correct':c,
            'mmlu_macro_delta_pp':100*g, 'format_nonregression':fmt}


def selection_key(candidate):
    return (candidate['gate']['pass'], candidate['tasks']['defensive_cti_mcq']['correct'],
            candidate['tasks']['mmlu_development']['subject_macro'],
            -candidate['free_generation']['invalid'], -candidate['free_generation']['truncated'],
            -candidate['step'], -candidate['learning_rate'])


def dev_score(adapter, output, smoke=False):
    cmd=[sys.executable,'-m','navisec.v3_experiment','score','--baseline',BASELINE,
         '--baseline-sha256',BASELINE_SHA,'--output',output]
    if adapter:
        cmd += ['--adapter',adapter]
    if smoke:
        cmd += ['--smoke']
    launch(cmd)


def run_stage(stage):
    verify_payload(Path.cwd())
    if stage == 'mine':
        launch([sys.executable,'-m','navisec.v4_train','mine','--bundle','inputs','--output','preferences'])
        launch([sys.executable,'-m','navisec.v4_train','train','--bundle','preferences',
                '--output','smoke','--rate','5e-7','--smoke'])
        dev_score(Path('smoke/checkpoint-2'),Path('smoke_reload'),True)
        dev_score(None,Path('development/parent'))
        dev_score(V3,Path('development/navi_v3'))
    elif stage in RECIPES:
        if load('smoke/run_manifest.json')['status'] != 'completed' or load('smoke_reload/summary.json')['status'] != 'completed':
            raise ValueError('Smoke and fresh reload must pass before full pilots')
        kind, rate = RECIPES[stage]
        out=Path('pilots')/stage
        launch([sys.executable,'-m','navisec.v4_train','train','--bundle','preferences',
                '--output',out,'--kind',kind,'--rate',rate])
        spec=load(out/'run_manifest.json')
        if spec['status'] != 'completed':
            raise ValueError('Training incomplete')
        steps=spec['milestones'] if kind=='dpo' else [spec['steps']]
        for step in steps:
            dev_score(out/f'checkpoint-{step}',Path('development')/stage/f'checkpoint-{step}')
    elif stage == 'lock':
        select()
        prepare_final()
    elif stage == 'final':
        frozen=Path('final_frozen')
        expected=sha256_file(frozen/'plan.json')
        _,spec,_=verify_final(frozen,expected)
        for arm in spec['models']:
            launch([sys.executable,'-m','navisec.v4_experiment','score','--arm',arm,'--plan-sha256',expected])
        compare(expected)
        archive_results()
    else:
        raise ValueError('Unknown stage')


def select():
    if Path('selection.json').exists():
        raise ValueError('Never reselect after locking')
    plan,rows=baseline_inputs(BASELINE,BASELINE_SHA)
    reference,rp=read_scores(Path('development/navi_v3'),plan,rows)
    if reference['adapter_sha256']!=SFT_SHA:
        raise ValueError('Wrong selection baseline')
    parent,_=read_scores(Path('development/parent'),plan,rows)
    candidates={}
    control=None
    for recipe,(kind,rate) in RECIPES.items():
        training=load(Path('pilots')/recipe/'run_manifest.json')
        if training['status']!='completed' or training['initial_adapter_sha256']!=SFT_SHA:
            raise ValueError('Wrong training provenance')
        steps=training['milestones'] if kind=='dpo' else [training['steps']]
        for step in steps:
            key=f'{recipe}/checkpoint-{step}'
            result,pred=read_scores(Path('development')/key,plan,rows)
            adapter=Path(result['adapter'])
            if (result['versions']!=reference['versions'] or result['gpu']!=reference['gpu']
                    or result['baseline_plan_sha256']!=BASELINE_SHA
                    or adapter_fingerprint(adapter)!=result['adapter_sha256']
                    or all(a['scores']==b['scores'] for a,b in zip(rp,pred,strict=True))):
                raise ValueError('Changed checkpoint, inactive adapter, or mismatched evaluation')
            value={'adapter':str(adapter.resolve()),'adapter_sha256':result['adapter_sha256'],
                'tasks':result['tasks'],'free_generation':result['free_generation'],
                'step':step,'learning_rate':rate,'gate':gate(reference,result),
                'training_sha256':sha256_file(Path('pilots')/recipe/'run_manifest.json')}
            if kind=='dpo':
                candidates[key]=value
            else:
                control=value
    best=max(candidates,key=lambda k:selection_key(candidates[k]))
    write_json(Path('selection.json'),{'format':'navi_v4_selection_v1','status':'audited',
        'selected':best,'candidates':candidates,'sft_control':control,
        'reference':reference['tasks'],'parent':parent['tasks'],'final_test_opened':False,
        'preference_manifest_sha256':sha256_file(Path('preferences/manifest.json')),
        'code_manifest_sha256':sha256_file(Path('payload_manifest.json')),
        'interpretation':'Navi v4 names the best preregistered DPO candidate, not a claim of improvement'})
    print(json.dumps({'selected':best,'gate':candidates[best]['gate']}),flush=True)


def take_fresh(pool, prior, train_files, n):
    old=OverlapIndex(prior,.45)
    excluded={r['id'] for r in prior}
    pool=[r for r in pool if r['id'] not in excluded and not old.matches(r['question_text'])]
    contaminated=exposed_ids(pool,train_files)
    result=[]
    seen=set()
    for row in sorted(pool,key=lambda r:rank('final:'+r['id'])):
        stem=literal_key(row['question_text'])
        if row['id'] in contaminated or stem in seen:
            continue
        if result and OverlapIndex(result,.45).matches(row['question_text']):
            continue
        result.append(row)
        seen.add(stem)
        if len(result)==n:
            break
    if len(result)!=n:
        raise ValueError(f'Unfilled fresh holdout: {len(result)}/{n}; do not silently reuse items')
    return result,{'eligible_pool':len(pool),'training_overlap':len(contaminated)}


def seceval_rows(raw):
    rows=[]
    for r in raw:
        answer=r['answer'].strip()
        if answer not in list('ABCD') or len(r['choices'])!=4:
            continue
        choices=[re.sub(r'^[A-D][.)]\s*','',c).strip() for c in r['choices']]
        candidate={'id':'seceval:'+r['id'],'task':'seceval_single','question_text':r['question'].strip(),
                   'choices':choices,'answer':answer,'source':r.get('source')}
        try:
            checked([candidate],choice_key=literal_key)
        except ValueError:
            continue
        rows.append(candidate)
    return rows


def prepare_final():
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    import pyarrow.parquet as pq
    verify_payload(Path.cwd())
    output=Path('final_frozen')
    if output.exists():
        raise ValueError('Final panel already frozen or preparation partially failed')
    selection=load('selection.json')
    if selection['status']!='audited' or selection['final_test_opened']:
        raise ValueError('Require development-only selection')
    old=load(OLD_FINAL.parent/'final_lock/lock.json')
    train_files=[Path(p) for p in old['training_inputs']]
    if any(sha256_file(p)!=old['training_inputs'][str(p)] for p in train_files):
        raise ValueError('Prior training input changed')
    pref_spec=load('preferences/manifest.json')
    verify_files(Path('preferences'),pref_spec)
    # Include both sides and evidence, not just the chosen answers, in leak checks.
    screen=[]
    for split in ('train','dev'):
        for r in read_jsonl(Path('preferences')/(split+'.jsonl')):
            screen.append({'id':r['id'],'messages':r['prompt']+[
                {'role':'assistant','content':'\n'.join([r['chosen'],r['rejected'],r.get('evidence','')])}]})
    screening=Path('preference_screening.jsonl')
    write_jsonl(screening,screen)
    train_files.append(screening)
    prior=known_evaluations()
    reserved=load('bundle/reserved_manifest.json')['splits']
    reserved_ids=set(reserved['final']['ids'])|set(reserved['development']['ids'])
    rawcti=read_cti(Path('bundle/cti-mcq.tsv'))
    prior += [r for r in rawcti if r['id'] in reserved_ids]
    cti,audit_cti=take_fresh([r for r in rawcti if defensive_candidate(r)],prior,train_files,200)
    sec,audit_sec=take_fresh(seceval_rows(load('bundle/seceval_questions.json')),prior+cti,train_files,200)
    info=HfApi().dataset_info(MMLU_REPO,revision=MMLU_REVISION)
    if info.sha!=MMLU_REVISION:
        raise ValueError('MMLU pin changed')
    raw,hashes=[],{}
    for name in sorted(s.rfilename for s in info.siblings if s.rfilename.startswith('all/test-') and s.rfilename.endswith('.parquet')):
        p=Path(hf_hub_download(MMLU_REPO,name,repo_type='dataset',revision=MMLU_REVISION))
        raw += [{**r,'source_split':'test'} for r in pq.read_table(p).to_pylist()]
        hashes[name]=sha256_file(p)
    general,audit_mmlu=select_mmlu(raw,[r['question_text'] for r in prior+cti+sec],train_files,
                                  per_subject=20,exclude_conflicts=True,preserve_symbols=True)
    for r in general:
        r['id']='v4_final:'+r['id']
        r['task']='mmlu_confirmation'
    legacy=[r for r in read_jsonl(OLD_FINAL/'questions.jsonl') if r['task'].startswith('legacy_')]
    rows=checked(cti+general+sec+legacy,choice_key=literal_key)
    if Counter(r['task'] for r in rows)!=Counter(COUNTS):
        raise ValueError('Incomplete final panels')
    def qwen(adapter=None, fingerprint=None):
        return {'repo':BASE_MODEL,'revision':BASE_REVISION,'adapter':adapter,
                'adapter_sha256':fingerprint,'prompt_mode':'qwen_native'}
    v4=selection['candidates'][selection['selected']]
    control=selection['sft_control']
    models={'parent':qwen(),'navi_v3':qwen(str(V3),SFT_SHA),
            'navi_v4':qwen(v4['adapter'],v4['adapter_sha256']),
            'foundation_sec_8b':{'repo':FOUNDATION,'revision':FOUNDATION_REV,'adapter':None,
                                 'adapter_sha256':None,'prompt_mode':'base_completion'},
            'chosen_sft_control':qwen(control['adapter'],control['adapter_sha256'])}
    snapshot_download(FOUNDATION,revision=FOUNDATION_REV,
        allow_patterns=['*.json','*.safetensors','tokenizer.*','*.jinja','*.model'])
    output.mkdir(parents=True)
    write_jsonl(output/'questions.jsonl',rows)
    write_json(output/'plan.json',{'format':'navi_v4_final_v1','models':models,'task_counts':COUNTS,
        'questions_sha256':sha256_file(output/'questions.jsonl'),
        'selection_sha256':sha256_file(Path('selection.json')),'selection':str(Path('selection.json').resolve()),
        'training_inputs':{str(p.resolve()):sha256_file(p) for p in train_files},
        'mmlu_source_hashes':hashes,'mmlu_audit':audit_mmlu,'cti_audit':audit_cti,'seceval_audit':audit_sec,
        'code_manifest_sha256':sha256_file(Path('payload_manifest.json')),'final_results_seen':False,
        'protocol':'BF16 zero-shot bare ABCD logits; Qwen native no-thinking vs Foundation base completion; greedy 32-token exact-letter secondary audit',
        'limitations':'Question-level lexical screening, not document-level or pretraining independence; public historical panels descriptive only; SecEval filtered single-answer subset'})
    print(json.dumps({'final_plan_sha256':sha256_file(output/'plan.json'),'counts':COUNTS}),flush=True)


def verify_final(folder, expected):
    verify_payload(Path.cwd())
    if sha256_file(folder/'plan.json')!=expected:
        raise ValueError('Final plan changed')
    spec=load(folder/'plan.json')
    if (spec['format']!='navi_v4_final_v1' or spec['final_results_seen']
            or spec['code_manifest_sha256']!=sha256_file(Path('payload_manifest.json'))
            or spec['selection_sha256']!=sha256_file(Path(spec['selection']))
            or spec['questions_sha256']!=sha256_file(folder/'questions.jsonl')
            or any(sha256_file(Path(p))!=h for p,h in spec['training_inputs'].items())):
        raise ValueError('Locked experiment changed')
    for m in spec['models'].values():
        if m['adapter'] and adapter_fingerprint(Path(m['adapter']))!=m['adapter_sha256']:
            raise ValueError('Locked adapter changed')
    rows=checked(read_jsonl(folder/'questions.jsonl'),choice_key=literal_key)
    if Counter(r['task'] for r in rows)!=Counter(COUNTS):
        raise ValueError('Incomplete holdout')
    return spec,spec,rows


def compare(expected):
    _,spec,rows=verify_final(Path('final_frozen'),expected)
    output=Path('final_scores')
    if (output/'comparison.json').exists():
        raise ValueError('Comparison already recorded')
    arms={a:read_arm(output/a,expected,a,m,rows) for a,m in spec['models'].items()}
    reference=arms['navi_v3'][0]
    if any(v[0]['gpu']!=reference['gpu'] or v[0]['versions']!=reference['versions'] for v in arms.values()):
        raise ValueError('Final hardware/software mismatch')
    contrasts={}
    for left,right in [('navi_v3','navi_v4'),('parent','navi_v4'),('foundation_sec_8b','navi_v4'),
                       ('chosen_sft_control','navi_v4'),('parent','navi_v3')]:
        contrasts[right+'_minus_'+left]={t:paired([r for r in arms[left][1] if r['task']==t],
                                                [r for r in arms[right][1] if r['task']==t]) for t in COUNTS}
        for task,value in contrasts[right+'_minus_'+left].items():
            value['scope']='exposed historical panel' if task.startswith('legacy_') else 'locked confirmation; secondary intervals unadjusted'
    result={'status':'audited','plan_sha256':expected,'scores':{a:v[0]['tasks'] for a,v in arms.items()},
        'free_generation':{a:{t:generation_counts([g for g in v[2] if g['task']==t]) for t in COUNTS} for a,v in arms.items()},
        'paired':contrasts,'primary_contrast':'navi_v4_minus_navi_v3','primary_task':'defensive_cti_mcq',
        'final_test_opened':True,'limitations':spec['limitations']+'; secondary intervals unadjusted; one training seed; no final-set retuning'}
    write_json(output/'comparison.json',result)
    lines=['# Navi v4 SCC Results','','All entries are bare-letter logit accuracy; exact-generation audits are reported separately.','',
           '| Model | '+ ' | '.join(COUNTS)+' |','|---|'+ '|'.join(['---:']*len(COUNTS))+'|']
    for arm,value in arms.items():
        lines.append('| '+arm+' | '+' | '.join(f"{value[0]['tasks'][t]['correct']}/{value[0]['tasks'][t]['n']}" for t in COUNTS)+' |')
    lines += ['','Primary v4 minus v3 CTI paired result:', '```json',
              json.dumps(contrasts['navi_v4_minus_navi_v3']['defensive_cti_mcq'],indent=2),'```','',result['limitations']]
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(Path('navi_v4.json'),{**spec['models']['navi_v4'],'name':'Navi v4',
        'parent_adapter_sha256':SFT_SHA,'training':'DPO from Navi v3; see selection.json',
        'selection_sha256':spec['selection_sha256'],'final_plan_sha256':expected,
        'comparison_sha256':sha256_file(output/'comparison.json'),'research_only':True})
    print(json.dumps({'status':'audited','scores':{a:{t:v[0]['tasks'][t]['correct'] for t in COUNTS} for a,v in arms.items()}}),flush=True)


def archive_results():
    with ZipFile('navi_v4_results.zip','x',compression=ZIP_DEFLATED) as z:
        for p in sorted(Path('.').rglob('*')):
            if p.is_file() and (p.suffix in ('.json','.jsonl','.md','.log') or p.name.startswith('navi_v4_') and '.o' in p.name):
                if not any(x in p.parts for x in ('bundle','inputs','.pytest_cache','__pycache__')):
                    z.write(p,p.as_posix())
    print('RESULT_ARCHIVE_SHA256 '+sha256_file(Path('navi_v4_results.zip')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('run','score'))
    p.add_argument('--stage',choices=('mine','low','high','control','lock','final'))
    p.add_argument('--arm')
    p.add_argument('--plan-sha256')
    a=p.parse_args()
    if a.mode=='run':
        run_stage(a.stage)
    else:
        score_final(Path('final_frozen'),a.plan_sha256,a.arm,Path('final_scores')/a.arm,verifier=verify_final)
