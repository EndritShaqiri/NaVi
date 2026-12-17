"""Versioned source-labelled hard negatives and general preference replay."""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from navisec.choice_panel import prompt_for, write_json
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import read_jsonl, sha256_file, digest
from navisec.prepare_redsage import OverlapIndex
from navisec.tokenize import chat_ids, final_response_labels
from navisec.train_sft import BASE_MODEL, BASE_REVISION
from navisec.v3_baseline import checked, literal_key

EXPERIMENTS = Path(os.environ.get('NAVI_EXPERIMENTS', 'experiments')).expanduser().resolve()
V3 = EXPERIMENTS / 'navi_v3_official_dec8_v1/pilot_p2/sft/checkpoint-132'
BASELINE = EXPERIMENTS / 'navi_v3_stage0_dec8_v2'
OLD_FINAL = EXPERIMENTS / 'navi_grpo_dec9_v4/final_frozen'
TULU = 'allenai/llama-3.1-tulu-3-8b-preference-mixture'
TULU_REVISION = '78a6f00785946cd24276c5dd075f83a143a3b1e6'
CONTROL = re.compile(r'<\|(?:im_start|im_end|endoftext)\|>|</?think>', re.I)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rank(value):
    return digest('navi-v4-dec9-v1:' + value)


def unambiguous_source_form(row):
    if not row['id'].startswith('knowledge:'):
        return True
    # NIST assessment objects can have several valid options; control fragments
    # and broad cheat-sheet recommendations are not exclusive preference labels.
    return (row.get('kind') == 'match-requirement'
            and row.get('fact_id','').startswith(('asvs:', 'd3csv:')))


def clean_pair(row):
    prompt, chosen, rejected = row['prompt'], row['chosen'], row['rejected']
    if not prompt or prompt[-1]['role'] != 'user':
        raise ValueError('Pair must end its shared context with user')
    if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
        raise ValueError('Empty or identical preference responses')
    if any(CONTROL.search(t) for t in [chosen, rejected, *[m['content'] for m in prompt]]):
        raise ValueError('Chat control/reasoning tokens in preference data')
    if not row.get('source_groups'):
        raise ValueError('Missing source provenance')
    return row


def encode_pair(tokenizer, row, max_length=2048):
    clean_pair(row)
    prompt = chat_ids(tokenizer, row['prompt'], add_generation_prompt=True)
    result = {'prompt_ids': prompt}
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    for key in ('chosen', 'rejected'):
        ids = chat_ids(tokenizer, row['prompt'] + [{'role': 'assistant', 'content': row[key]}],
                       add_generation_prompt=False)
        labels = final_response_labels(ids, prompt, eos)
        completion = [x for x in labels if x != -100]
        if len(prompt) + len(completion) > max_length:
            raise ValueError('Overlength pair; never truncate')
        if completion[-1] != eos:
            raise ValueError('Missing preference EOS')
        result[key + '_ids'] = completion
    return result


def hard_pair(row, scores):
    import math
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise ValueError('Invalid negative-mining scores')
    gold = 'ABCD'.index(row['answer'])
    wrong = max((i for i in range(4) if i != gold), key=lambda i: scores[i])
    text = int(rank(row['id'])[:4], 16) % 2 == 0
    prompt = prompt_for(row)
    if text:
        prompt = prompt.replace('Reply with exactly one letter: A, B, C, or D.',
                                'Start with the answer letter, then give only the selected answer text.')
    answer = lambda i: 'ABCD'[i] + ('\n' + row['choices'][i] if text else '')
    return clean_pair({'id': row['id'], 'prompt': [{'role': 'user', 'content': prompt}],
        'chosen': answer(gold), 'rejected': answer(wrong), 'topic': row['topic'],
        'source_groups': row['source_groups'], 'source': row['source'],
        'evidence': row.get('evidence', ''), 'assigned_split': row['assigned_split'],
        'gold': row['answer'], 'negative': 'ABCD'[wrong], 'scores': scores,
        'gold_margin': scores[gold] - scores[wrong], 'response_type': 'answer_text' if text else 'letter',
        'validation': 'source-labelled constrained hard negative; not free-form sampling'})


def known_evaluations():
    rows = read_jsonl(BASELINE / 'frozen/questions.jsonl') + read_jsonl(OLD_FINAL / 'questions.jsonl')
    for p in Path('bundle/protected').glob('*.jsonl'):
        rows += [r for r in read_jsonl(p) if r.get('question_text')]
    return rows


def prepare(output):
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    from navisec.package_scc import verify_payload
    verify_payload(Path.cwd())
    if output.exists():
        raise ValueError('Preserve existing preparation')
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    # Screen against every public CTI/SecEval stem, not just scored subsets.
    from navisec.choice_panel_data import read_cti
    protected = known_evaluations() + read_cti(Path('bundle/cti-mcq.tsv'))
    protected += [{'id': 'sec:' + r['id'], 'question_text': r['question']}
                  for r in load('bundle/seceval_questions.json')]
    index = OverlapIndex(protected, .45)
    candidates, seen, facts, rejected = [], set(), set(), Counter()
    raw = []
    for split in ('train', 'dev'):
        for r in read_jsonl(Path('bundle/knowledge_' + split + '.jsonl')):
            raw.append({**r, 'id': 'knowledge:' + r['id'], 'topic': 'cybersecurity' if r['task'] == 'defensive' else 'general_reasoning',
                'source_groups': [r['split_group']], 'assigned_split': split,
                'source': r['source_url'], 'evidence': r['messages'][-1]['content']})
    raw += read_jsonl(Path('bundle/grpo_candidates.jsonl'))
    for r in sorted(raw, key=lambda x: rank(x['id'])):
        if not unambiguous_source_form(r):
            rejected['nonexclusive_source_question'] += 1
            continue
        try:
            checked([r], choice_key=literal_key)
        except ValueError:
            rejected['malformed'] += 1
            continue
        text = prompt_for(r)
        fact = r.get('fact_id', r['id'])
        stem = literal_key(r['question_text'])
        if fact in facts or stem in seen:
            rejected['duplicate_fact_or_stem'] += 1
            continue
        if re.search(r'organization-defined|all of the above|none of the above', text, re.I):
            rejected['context_dependent'] += 1
            continue
        if index.matches(text) or index.matches(r.get('evidence', '')):
            rejected['benchmark_overlap'] += 1
            continue
        if len(chat_ids(tokenizer, [{'role': 'user', 'content': text}], add_generation_prompt=True)) > 1400:
            rejected['overlength_mcq'] += 1
            continue
        seen.add(stem)
        facts.add(fact)
        candidates.append(r)
    pools = defaultdict(list)
    for r in candidates:
        pools[(r['assigned_split'], r['topic'])].append(r)
    selected = []
    for (split, topic), rows in pools.items():
        cap = (2400 if topic == 'cybersecurity' else 1200) if split == 'train' else 150
        selected += rows[:cap]
    if len(pools[('train', 'cybersecurity')]) < 500:
        raise ValueError('Insufficient source-labelled cyber questions')

    info = HfApi().dataset_info(TULU, revision=TULU_REVISION)
    if info.sha != TULU_REVISION:
        raise ValueError('Could not pin Tulu revision')
    general_pools, hashes, seen = defaultdict(list), {}, set()
    for file in sorted(f.rfilename for f in info.siblings if f.rfilename.endswith('.parquet')):
        path = Path(hf_hub_download(TULU, file, repo_type='dataset', revision=info.sha))
        hashes[file] = sha256_file(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for r in batch.to_pylist():
                a, b = r['chosen'], r['rejected']
                if len(a) != 2 or len(b) != 2 or a[:-1] != b[:-1] or a[0]['role'] != 'user':
                    rejected['tulu_context'] += 1
                    continue
                prompt = a[0]['content']
                key = digest(literal_key(prompt))
                # Deterministic subsampling before tokenization bounds CPU work.
                if int(rank(key)[:4], 16) % 5 or key in seen:
                    continue
                if not (100 <= len(a[-1]['content']) <= 1600 and 100 <= len(b[-1]['content']) <= 1600):
                    continue
                if max(len(a[-1]['content']), len(b[-1]['content'])) / min(len(a[-1]['content']), len(b[-1]['content'])) > 1.5:
                    continue
                split = 'dev' if int(rank('split:' + key)[:4], 16) % 20 == 0 else 'train'
                pair = {'id': 'tulu:' + r['id'], 'prompt': a[:-1], 'chosen': a[-1]['content'],
                    'rejected': b[-1]['content'], 'topic': 'general_instruction', 'source_groups': ['tulu:' + key],
                    'source': TULU + '@' + info.sha + ':' + r['source'], 'assigned_split': split,
                    'validation': 'inherited preference; not independently fact verified'}
                try:
                    enc = encode_pair(tokenizer, pair)
                except ValueError:
                    rejected['tulu_format_or_length'] += 1
                    continue
                lengths = [len(enc[k + '_ids']) for k in ('chosen', 'rejected')]
                if not (max(lengths) <= 384 and min(lengths) >= 25 and max(lengths)/min(lengths) <= 1.5
                        and len(enc['prompt_ids']) <= 512):
                    continue
                if any(index.matches(t) for t in [prompt, pair['chosen'], pair['rejected']]):
                    rejected['tulu_benchmark_overlap'] += 1
                    continue
                seen.add(key)
                general_pools[(split, r['source'])].append(pair)
    general = []
    for split, cap in (('train', 1200), ('dev', 100)):
        buckets = [sorted(v, key=lambda x: rank(x['id'])) for (s, _), v in sorted(general_pools.items()) if s == split]
        picked = []
        for offset in range(max(map(len, buckets), default=0)):
            for bucket in buckets:
                if offset < len(bucket) and len(picked) < cap:
                    picked.append(bucket[offset])
            if len(picked) == cap:
                break
        if len(picked) < (100 if split == 'train' else 20):
            raise ValueError('Insufficient screened Tulu preferences')
        general += picked
    train_groups = {g for r in selected + general if r['assigned_split'] == 'train' for g in r['source_groups']}
    dev_groups = {g for r in selected + general if r['assigned_split'] == 'dev' for g in r['source_groups']}
    if train_groups & dev_groups:
        raise ValueError('Source-group train/dev leakage')
    output.mkdir(parents=True)
    write_jsonl(output / 'mcq.jsonl', selected)
    write_jsonl(output / 'general.jsonl', general)
    write_jsonl(output / 'protected.jsonl', protected)
    write_json(output / 'manifest.json', {'format': 'navi_v4_inputs_v1', 'rejected': dict(rejected),
        'tulu_revision': info.sha, 'tulu_source_sha256': hashes,
        'counts': dict(Counter(r['assigned_split'] + ':' + r['topic'] for r in selected + general)),
        'files': {n: sha256_file(output/n) for n in ('mcq.jsonl', 'general.jsonl', 'protected.jsonl')},
        'limitations': 'Cyber catalog/requirement association, not expert distractor audit; NIST and broad recommendations excluded; general inherited preferences; prior SFT reuse disclosed'})
    print(json.dumps(load(output/'manifest.json')), flush=True)


def package(root, output):
    files = {p.relative_to(root).as_posix(): p for folder, pattern in
             (('navisec', '*.py'), ('tests', 'test_*.py'), ('scripts', 'scc_v4*.sh')) for p in (root/folder).glob(pattern)}
    for name in ('pyproject.toml', 'NAVI_V4_DPO_PLAN.md', 'models/navi_v3.json'):
        files[name] = root/name
    for original, target in (
        ('data/knowledge_full/full_v1/train.jsonl','knowledge_train.jsonl'),
        ('data/knowledge_full/full_v1/dev.jsonl','knowledge_dev.jsonl'),
        ('data/grpo/candidates_dec9_v2/candidates.jsonl','grpo_candidates.jsonl'),
        ('data/eval_raw/cti-mcq.tsv','cti-mcq.tsv'),
        ('data/eval_raw/seceval_questions.json','seceval_questions.json'),
        ('tmp/v3_attack_LICENSE.txt','ATTACK_LICENSE.txt'), ('tmp/v3_cwe_terms.html','CWE_TERMS.html')):
        files['bundle/'+target] = root/original
    for original in ('midway_public.jsonl','phase1_diagnostics.jsonl','phase1_quick_diagnostics.jsonl',
                     'redsage_v1/development.jsonl','choice_panel_v1/cti.jsonl'):
        files['bundle/protected/'+original.replace('/','_')] = root/'data/eval'/original
    files['bundle/reserved_manifest.json'] = root/'data/eval/redsage_v1/manifest.json'
    manifest = {'format':'navi_scc_payload_v1','files':{n:sha256_file(p) for n,p in sorted(files.items())}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as z:
        for name,path in sorted(files.items()):
            z.write(path,name)
        z.writestr('payload_manifest.json',json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'archive':str(output),'sha256':sha256_file(output),'bytes':output.stat().st_size}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','package'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    prepare(a.output) if a.mode=='prepare' else package(Path.cwd(),a.output)
