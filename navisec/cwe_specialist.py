"""Bounded Qwen SFT -> DPO for defensive CWE triage; run on SCC."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from navisec.choice_panel import write_json
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.tokenize import chat_ids
from navisec.train_grpo import tensor_digest, TRL_VERSION
from navisec.train_sft import BASE_MODEL, BASE_REVISION, language_linear_names, collate
from navisec.v4_data import encode_pair
from navisec.v4_train import boundary_trainer_class, gpu
from navisec.v3_baseline import paired

DATA = Path('frozen')
OUT = Path('out')
CVE = re.compile(r'\bCVE-(\d{4})-\d{4,}\b', re.I)
CWE = re.compile(r'\bCWE-[1-9][0-9]{0,4}\b', re.I)
SPECIAL = re.compile(r'<\|[^|]*\|>|</?think>', re.I)
SEED = 42
MAX_LENGTH = 3072


def rank(value):
    return hashlib.sha256(('navi-cwe-1:' + value).encode()).hexdigest()


def clean(text):
    if not text or SPECIAL.search(text) or text.startswith('** REJECT **'):
        return ''
    text = re.sub(r'https?://\S+', ' ', text)
    text = CWE.sub(' ', CVE.sub(' ', text))
    return ' '.join(text.split())


def key(text):
    return tuple(re.findall(r'[a-z]+|#', re.sub(r'\d+', '#', text.lower())))


def grams(text):
    words = key(text)
    return set(zip(words, words[1:], words[2:]))


class NearIndex:
    def __init__(self):
        self.sizes = []
        self.index = defaultdict(list)
        self.exact = set()

    def add(self, text):
        self.exact.add(key(text))
        g = grams(text)
        i = len(self.sizes)
        self.sizes.append(len(g))
        for gram in g:
            self.index[gram].append(i)

    def matches(self, text):
        if key(text) in self.exact:
            return True
        g = grams(text)
        counts = Counter(i for gram in g for i in self.index.get(gram, ()))
        return any(n >= 10 and n >= .85 * min(len(g), self.sizes[i]) for i, n in counts.items())


def rcm_rows(path):
    rows = []
    excluded = Counter()
    all_ids = set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            m = CVE.search(r['URL'])
            if not m:
                raise ValueError('Benchmark URL missing CVE ID')
            i = m.group().upper()
            if i in all_ids:
                raise ValueError('Duplicate benchmark ID')
            all_ids.add(i)
            gold = sorted({x.upper() for x in CWE.findall(r['GT'])})
            text = clean(r['Description'])
            if not gold or not text:
                excluded['no_code_or_description'] += 1
                continue
            rows.append(dict(id=i, text=text, gold=gold, task='cti_rcm'))
    if len(all_ids) != 1000 or len(rows) < 800:
        raise ValueError('Wrong benchmark revision or unexpectedly many unscorable rows')
    return rows, all_ids, excluded


def prepare():
    if DATA.exists() or OUT.exists():
        raise ValueError('Preserve existing frozen experiment')
    rcm, rcm_ids, skipped = rcm_rows(Path('input/cti-rcm.tsv'))
    guarded = NearIndex()
    for r in rcm:
        guarded.add(r['text'])
    byid = defaultdict(set)
    with Path('input/CVE_CWE_2025.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            i = r['CVE-ID'].strip().upper()
            c = r['CWE-ID'].strip().upper()
            m = CVE.fullmatch(i)
            if not m or i in rcm_ids:
                continue
            year = int(m[1])
            if not 2013 <= year <= 2025 or year == 2024:
                continue
            byid[i].add((r['DESCRIPTION'], c))
    pools = defaultdict(list)
    for i, values in byid.items():
        if len(values) != 1:
            skipped['ambiguous_snapshot_id'] += 1
            continue
        desc, label = next(iter(values))
        text = clean(desc)
        if not CWE.fullmatch(label) or not 8 <= len(key(text)) or len(text) > 1800:
            skipped['snapshot_invalid_or_length'] += 1
            continue
        year = int(i.split('-')[1])
        split = 'temporal' if year == 2025 else 'dev' if year == 2023 else 'historical'
        pools[split].append(dict(id=i, text=text, gold=[label], task=split))
    chosen = {'cti_rcm': rcm}

    def take(pool, name, limit):
        chosen[name] = []
        for r in pool:
            if guarded.matches(r['text']):
                skipped[name + '_near_overlap'] += 1
                continue
            guarded.add(r['text'])
            chosen[name].append({**r, 'task': name})
            if len(chosen[name]) == limit:
                return
        raise ValueError(f'Not enough unique {name} rows')

    for name, limit in (('temporal', 400), ('dev', 160)):
        take(sorted(pools[name], key=lambda r: rank(r['id'])), name, limit)
    historical = sorted(pools['historical'], key=lambda r: rank(r['id']))
    # Fixed round-robin of common labels with square-root weighting smooths
    # class imbalance without selecting classes from either final benchmark.
    counts = Counter(r['gold'][0] for r in historical)
    position = Counter()
    def training_rank(r):
        c = r['gold'][0]
        position[c] += 1
        return position[c] / math.sqrt(counts[c])
    take(sorted(historical, key=training_rank), 'sft_train', 4096)
    take(historical, 'dpo_mine', 1200)
    ids = [r['id'] for rows in chosen.values() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Split ID overlap')
    DATA.mkdir()
    for name, rows in chosen.items():
        write_jsonl(DATA / f'{name}.jsonl', rows)
    write_json(DATA/'manifest.json', {'counts': {n:len(r) for n,r in chosen.items()},
        'files': {p.name:sha256_file(p) for p in DATA.glob('*.jsonl')}, 'exclusions':dict(skipped),
        'inputs': {p.name:sha256_file(p) for p in Path('input').iterdir() if p.is_file()},
        'base':BASE_MODEL, 'revision':BASE_REVISION, 'seed':SEED,
        'source_code_sha256':sha256_file(Path(__file__))})
    print((DATA/'manifest.json').read_text(), flush=True)


def frozen(split):
    spec = json.loads((DATA/'manifest.json').read_text())
    path = DATA / f'{split}.jsonl'
    if sha256_file(path) != spec['files'][path.name] or sha256_file(Path(__file__)) != spec['source_code_sha256']:
        raise ValueError('Frozen inputs or code changed')
    return read_jsonl(path)


def prompt(row):
    return [{'role':'user', 'content':'For defensive vulnerability triage, classify the root weakness in this public advisory description. Reply with exactly one CWE identifier (CWE- followed by its number), no explanation.\n\nAdvisory description: ' + row['text']}]


def parse_response(text):
    # Content accuracy and exact response-format compliance are separate.
    codes = {c.upper() for c in CWE.findall(text)}
    return next(iter(codes)) if len(codes) == 1 else None


def model_tok(arm, train=False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed
    gpu()
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
        dtype=torch.bfloat16, local_files_only=True).to('cuda')
    if arm != 'parent':
        path = OUT/arm
        manifest = json.loads((OUT/f'{arm}_manifest.json').read_text())
        if adapter_fingerprint(path) != manifest['adapter_sha256']:
            raise ValueError('Adapter fingerprint changed')
        return PeftModel.from_pretrained(base, str(path), is_trainable=train), tok
    if train:
        base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
                target_modules=language_linear_names(base, torch), task_type='CAUSAL_LM'))
    return base, tok


def generate(model, tok, rows):
    import torch
    model.eval()
    ordered = sorted(enumerate(rows), key=lambda ir: len(ir[1]['text']))
    responses = [None] * len(rows)
    with torch.inference_mode():
        for j in range(0,len(ordered),8):
            group = ordered[j:j+8]
            ids = [chat_ids(tok, prompt(r), add_generation_prompt=True) for _,r in group]
            n = max(map(len, ids))
            if n > MAX_LENGTH:
                raise ValueError('Overlength evaluation prompt')
            pad = tok.pad({'input_ids':ids}, padding=True, return_tensors='pt').to('cuda')
            tokens = model.generate(**pad, do_sample=False, max_new_tokens=16,
                temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id, use_cache=True)
            texts = tok.batch_decode(tokens[:,n:], skip_special_tokens=True)
            for (idx,_), txt in zip(group,texts,strict=True):
                responses[idx] = txt
            if j % 256 == 0:
                print(f'generated {j+len(group)}/{len(ordered)}',flush=True)
    return responses


def sft_encoding(tok, row):
    # Use the same exact no-thinking boundary as DPO and inference.
    rejected = 'CWE-1' if row['gold'][0] != 'CWE-1' else 'CWE-2'
    r = encode_pair(tok, {'prompt':prompt(row),'chosen':row['gold'][0],'rejected':rejected,
        'source_groups':[row['id']]}, MAX_LENGTH)
    ids = r['prompt_ids'] + r['chosen_ids']
    return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*len(r['prompt_ids'])+r['chosen_ids']}


def train(stage):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from trl import DPOConfig
    OUT.mkdir(exist_ok=True)
    if (OUT/stage).exists():
        raise ValueError('Refusing to overwrite a checkpoint')
    if importlib.metadata.version('trl') != TRL_VERSION:
        raise ValueError('Wrong TRL version')
    dpo = stage == 'dpo'
    model,tok = model_tok('sft' if dpo else 'parent', train=True)
    initial = tensor_digest(model, 'default')
    kwargs = dict(output_dir=str(OUT/(stage+'_trainer')), num_train_epochs=2 if not dpo else 1,
        max_steps=-1, learning_rate=3e-6 if dpo else 3e-5,
        per_device_train_batch_size=4, gradient_accumulation_steps=4, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        lr_scheduler_type='cosine', warmup_ratio=.05, max_grad_norm=1.,
        optim='adamw_torch', seed=SEED, data_seed=SEED, logging_steps=10,
        logging_nan_inf_filter=False, report_to='none', save_strategy='no', remove_unused_columns=False)
    if dpo:
        raw = read_jsonl(OUT/'pairs.jsonl')
        expected = json.loads((OUT/'mining_manifest.json').read_text())
        if expected['sha256'] != sha256_file(OUT/'pairs.jsonl') or expected['sft_sha256'] != adapter_fingerprint(OUT/'sft'):
            raise ValueError('Mining provenance mismatch')
        enc = [encode_pair(tok,r,MAX_LENGTH) for r in raw]
        trainer = boundary_trainer_class()(model=model, processing_class=tok,
            args=DPOConfig(**kwargs,beta=.1,loss_type=['sigmoid'],disable_dropout=True,
                precompute_ref_log_probs=True,precompute_ref_batch_size=4,max_length=MAX_LENGTH),
            train_dataset=Dataset.from_list(enc))
        if 'ref' not in model.peft_config or tensor_digest(model,'ref') != initial:
            raise RuntimeError('Reference is not a copy of trained SFT')
        batch = trainer.data_collator(enc[:2])
        if int(batch['completion_mask'].sum()) != sum(len(r[k]) for r in enc[:2] for k in ('chosen_ids','rejected_ids')):
            raise RuntimeError('DPO completion mask mismatch')
        for n,p in model.named_parameters():
            if '.ref.' in n:
                p.requires_grad_(False)
    else:
        raw = frozen('sft_train')
        trainer = Trainer(model=model,args=TrainingArguments(**kwargs),processing_class=tok,
            train_dataset=Dataset.from_list([sft_encoding(tok,r) for r in raw]),
            data_collator=lambda b:collate(b,tok.pad_token_id,torch))
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('.language_model.layers.' not in n or 'lora_' not in n or '.default.' not in n for n,_ in trainable):
        raise RuntimeError('Unexpected trainable parameters')
    steps = []
    class Guard(TrainerCallback):
        def on_pre_optimizer_step(self,args,state,control,**kw):
            grads = [p.grad for _,p in trainable if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                raise RuntimeError('Missing or nonfinite gradient')
            steps.append(any(torch.count_nonzero(g).item() for g in grads))
    trainer.add_callback(Guard())
    metrics = trainer.train().metrics
    if not any(steps) or not math.isfinite(metrics['train_loss']) or tensor_digest(model,'default') == initial:
        raise RuntimeError('No verified finite weight update')
    if dpo and (tensor_digest(model,'ref') != initial or expected['sft_sha256'] != adapter_fingerprint(OUT/'sft')):
        raise RuntimeError('Frozen reference or SFT checkpoint changed')
    model.save_pretrained(OUT/stage, selected_adapters=['default'])
    tok.save_pretrained(OUT/stage)
    write_json(OUT/f'{stage}_manifest.json', dict(status='complete',stage=stage, rows=len(raw),
        config=kwargs, adapter_sha256=adapter_fingerprint(OUT/stage),
        initial_tensor_sha256=initial, nonzero_steps=sum(steps), metrics=metrics,
        reference_unchanged=True if dpo else None, beta=.1 if dpo else None,
        trainable=sum(p.numel() for _,p in trainable), job=os.environ.get('JOB_ID'),
        data_sha256=sha256_file(DATA/'manifest.json')))


def mine():
    rows = frozen('dpo_mine')
    model,tok = model_tok('sft')
    texts = generate(model,tok,rows)
    pairs = []
    for r,text in zip(rows,texts,strict=True):
        neg = parse_response(text)
        if neg and neg not in r['gold'] and text.strip().upper() == neg:
            pairs.append(dict(id=r['id'],prompt=prompt(r),chosen=r['gold'][0],rejected=neg,source_groups=[r['id']]))
    pairs = sorted(pairs,key=lambda r:rank('pair:'+r['id']))[:512]
    if len(pairs) < 96:
        raise ValueError('Insufficient genuine incorrect CWE generations for DPO')
    write_jsonl(OUT/'pairs.jsonl',pairs)
    write_json(OUT/'mining_manifest.json',dict(n=len(pairs),pool=len(rows),
        sha256=sha256_file(OUT/'pairs.jsonl'),sft_sha256=adapter_fingerprint(OUT/'sft')))
    print(f'Frozen {len(pairs)} DPO pairs',flush=True)


def evaluate(arm):
    rows = [r for s in ('dev','cti_rcm','temporal') for r in frozen(s)]
    OUT.mkdir(exist_ok=True)
    model,tok = model_tok(arm)
    responses = generate(model,tok,rows)
    write_jsonl(OUT/f'{arm}_predictions.jsonl',[dict(id=r['id'],task=r['task'],answer=r['gold'],
        prompt_sha256=hashlib.sha256(prompt(r)[0]['content'].encode()).hexdigest(),
        response=t,prediction=parse_response(t),valid=bool(CWE.fullmatch(t.strip())))
        for r,t in zip(rows,responses,strict=True)])


def compare():
    arms = {a:read_jsonl(OUT/f'{a}_predictions.jsonl') for a in ('parent','sft','dpo')}
    report = {'job':os.environ.get('JOB_ID'),'scores':{},'paired':{},
        'data_sha256':sha256_file(DATA/'manifest.json'),'primary_contrast':'dpo_vs_parent:cti_rcm'}
    for s in ('dev','cti_rcm','temporal'):
        rows = frozen(s)
        byarm = {}
        report['scores'][s],report['paired'][s] = {},{}
        for a,pred in arms.items():
            selected = [p for p in pred if p['task']==s]
            for p,r in zip(selected,rows,strict=True):
                if p['id']!=r['id'] or p['answer']!=r['gold'] or p['prediction']!=parse_response(p['response']):
                    raise ValueError('Prediction audit mismatch')
            byarm[a] = [{**p,'answer':True,'prediction':p['prediction'] in p['answer']} for p in selected]
            correct = sum(p['prediction'] for p in byarm[a])
            report['scores'][s][a] = dict(n=len(selected),correct=correct,accuracy=correct/len(selected),
                valid=sum(p['valid'] for p in selected),missing=sum(p['prediction'] is None for p in selected))
        for b,a in (('parent','sft'),('parent','dpo'),('sft','dpo')):
            report['paired'][s][a+'_vs_'+b] = {**paired(byarm[b],byarm[a]),
                'scope':'development' if s=='dev' else 'held-out; secondary comparisons unadjusted'}
    p = report['paired']['cti_rcm']['dpo_vs_parent']
    report['dpo_gain_demonstrated'] = p['paired_bootstrap_95_percent_interval_pp'][0] > 0 and p['exact_mcnemar_p'] < .05
    write_json(OUT/'comparison.json',report)
    print(json.dumps(report,indent=2),flush=True)


def self_test():
    assert parse_response('CWE-79') == 'CWE-79'
    assert parse_response('CWE-79 and CWE-20') is None
    assert parse_response('CWE-79\nCWE-79') == 'CWE-79'
    assert clean('CVE-2000-0001 label CWE-20') == 'label'
    assert not clean('text <|im_end|>')
    x = NearIndex()
    x.add('one two three four five six seven eight nine ten eleven twelve thirteen 123')
    assert x.matches('one two three four five six seven eight nine ten eleven twelve thirteen 456')
    assert x.matches('one two three four five six seven eight nine ten eleven twelve thirteen 456 extra')
    assert not x.matches('unrelated text')
    print('Defensive CWE data and parser self-tests passed',flush=True)


def preflight():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    lengths = {}
    for split in ('sft_train','dpo_mine','dev','cti_rcm','temporal'):
        rows = frozen(split)
        if split in ('sft_train','dpo_mine'):
            lengths[split] = max(len(sft_encoding(t,r)['input_ids']) for r in rows)
        else:
            lengths[split] = max(len(chat_ids(t,prompt(r),add_generation_prompt=True)) for r in rows)
    if max(lengths.values()) > MAX_LENGTH:
        raise ValueError('A frozen row exceeds the untruncated token budget')
    print(json.dumps({'token_preflight_maxima':lengths, 'cap':MAX_LENGTH}),flush=True)


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage in ('sft','dpo'):
        train(stage)
    elif stage == 'eval':
        evaluate(sys.argv[2])
    else:
        {'prepare':prepare,'mine':mine,'compare':compare,'self-test':self_test,'preflight':preflight}[stage]()
