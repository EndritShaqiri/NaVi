"""Evaluate immutable Qwen/Navi checkpoints on the code-only CTI-RCM protocol."""
import hashlib
import json
import os
import sys
from pathlib import Path

from navisec import cwe_specialist as cwe
from navisec.train_sft import environment_versions

E = Path(os.environ.get('NAVI_EXPERIMENTS', cwe.OUT.resolve().parents[1])).expanduser().resolve()
DATA_SHA = '57c42a6e2320ecc518ec1e92f1dc363571ff3ba899380c80fb01d28facb9d170'
MODELS = {
    'parent': (None, None),
    'navi_v3': (E/'navi_v3_official_dec8_v1/pilot_p2/sft/checkpoint-132',
                'd9382cc9ddc80902506a65a9cc17e9319c901522937050f71bd870724a732d72'),
    'navi_v4': (E/'navi_v4_dpo_dec9_v2/pilots/low/checkpoint-71',
                '6e135d05cdf13fbfa1ee4dbd92561d8b04d4c5c2e91f481cdbe24c6bad7e7cb8'),
}
OUT = Path('results')


def rows():
    if cwe.sha256_file(cwe.DATA/'cti_rcm.jsonl') != DATA_SHA:
        raise ValueError('Unexpected locked CTI-RCM panel')
    items = cwe.frozen('cti_rcm')
    if len(items) != 1000 or len({r['id'] for r in items}) != 1000:
        raise ValueError('Incomplete CTI-RCM panel')
    return items


def identity(r):
    return dict(id=r['id'], task=r['task'], answer=r['gold'],
                prompt_sha256=hashlib.sha256(cwe.prompt(r)[0]['content'].encode()).hexdigest())


def check_adapter(arm):
    path, expected = MODELS[arm]
    if path is not None and cwe.adapter_fingerprint(path) != expected:
        raise ValueError(f'{arm} adapter fingerprint mismatch')
    return path


def lock():
    cwe.self_test()
    items = rows()
    for arm in MODELS:
        check_adapter(arm)
    OUT.mkdir(exist_ok=False)
    plan = dict(base=cwe.BASE_MODEL, revision=cwe.BASE_REVISION, panel_sha256=DATA_SHA,
        source='AI4Sec/cti-bench@9237e1636ee3e168fbe5ebdcc1c571de0525e568', n=len(items),
        protocol='code-only; greediest zero-shot native no-thinking; at most 16 new tokens; '
                 'one distinct CWE code equal to any reference code; strict format separate',
        scope='Supplemental evaluation of fixed checkpoints, not a leaderboard reproduction. '
              'CVE/CWE IDs and URLs stripped from descriptions; original prompt requested a justification. '
              'Public benchmark pretraining and training-source overlap not ruled out.',
        models={name:dict(adapter=str(p) if p else None, fingerprint=h) for name,(p,h) in MODELS.items()},
        primary='navi_v4_minus_parent', code_sha256=cwe.sha256_file(Path(__file__)),
        evaluated_items=[identity(r) for r in items])
    cwe.write_json(OUT/'plan.json',plan)
    print('Locked', len(items), 'items:', cwe.sha256_file(OUT/'plan.json'),flush=True)


def locked():
    items = rows()
    plan = json.loads((OUT/'plan.json').read_text())
    if (plan['evaluated_items'] != [identity(r) for r in items]
            or plan['code_sha256'] != cwe.sha256_file(Path(__file__))
            or plan['models'] != {name:dict(adapter=str(p) if p else None, fingerprint=h)
                                  for name,(p,h) in MODELS.items()}):
        raise ValueError('Frozen execution plan changed')
    return items


def score(arm):
    import torch
    from peft import PeftModel
    items = locked()
    path = check_adapter(arm)
    dst = OUT/f'{arm}.jsonl'
    if dst.exists():
        raise ValueError('Preserve existing predictions')
    model, tokenizer = cwe.model_tok('parent')
    if path is not None:
        model = PeftModel.from_pretrained(model,str(path),is_trainable=False)
    print(f'Evaluating {arm}',flush=True)
    responses = cwe.generate(model,tokenizer,items)
    cwe.write_jsonl(dst,[{**identity(r),'response':text,'prediction':cwe.parse_response(text),
                         'strict':bool(cwe.CWE.fullmatch(text.strip()))}
                         for r,text in zip(items,responses,strict=True)])
    check_adapter(arm)
    cwe.write_json(OUT/f'{arm}_receipt.json', dict(arm=arm, job=os.environ.get('JOB_ID'),
        gpu=torch.cuda.get_device_name(0), plan_sha256=cwe.sha256_file(OUT/'plan.json'),
        predictions_sha256=cwe.sha256_file(dst), versions=environment_versions(),
        adapter_sha256=MODELS[arm][1]))


def summarize():
    items = locked()
    scores, correctness, receipts = {}, {}, []
    plan_sha = cwe.sha256_file(OUT/'plan.json')
    for arm in MODELS:
        file = OUT/f'{arm}.jsonl'
        receipt = json.loads((OUT/f'{arm}_receipt.json').read_text())
        if (receipt['arm']!=arm or receipt['plan_sha256']!=plan_sha
                or receipt['adapter_sha256']!=MODELS[arm][1]
                or receipt['predictions_sha256']!=cwe.sha256_file(file)):
            raise ValueError('Prediction receipt mismatch')
        receipts.append(receipt)
        raw = cwe.read_jsonl(file)
        for p,r in zip(raw,items,strict=True):
            if (any(p[k]!=v for k,v in identity(r).items())
                    or p['prediction']!=cwe.parse_response(p['response'])
                    or p['strict']!=bool(cwe.CWE.fullmatch(p['response'].strip()))):
                raise ValueError('Raw response audit failed')
        correct = [p['prediction'] in p['answer'] for p in raw]
        correctness[arm] = [{**p,'answer':True,'prediction':ok} for p,ok in zip(raw,correct,strict=True)]
        scores[arm] = dict(correct=sum(correct),n=len(raw),accuracy=sum(correct)/len(raw),
            unparseable=sum(p['prediction'] is None for p in raw), strict_format=sum(p['strict'] for p in raw),
            correct_and_strict=sum(ok and p['strict'] for p,ok in zip(raw,correct,strict=True)))
    job,gpu = receipts[0]['job'],receipts[0]['gpu']
    if not job or any(r['job']!=job or r['gpu']!=gpu or r['versions']!=receipts[0]['versions'] for r in receipts):
        raise ValueError('Evaluation arms did not share the allocation and environment')
    contrasts = {}
    for a,b in (('navi_v4','parent'),('navi_v3','parent'),('navi_v4','navi_v3')):
        contrasts[a+'_minus_'+b] = {**cwe.paired(correctness[b],correctness[a]),
            'scope':'supplemental held-out; secondary contrasts are not adjusted'}
    result = dict(job=job,gpu=gpu,plan_sha256=plan_sha,n_records=sum(s['n'] for s in scores.values()),
                  scores=scores,paired=contrasts)
    cwe.write_json(OUT/'comparison.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'score':
        score(sys.argv[2])
    else:
        {'lock':lock,'summarize':summarize}[mode]()
