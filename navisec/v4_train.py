"""SCC-only hard-negative mining, reference-checked DPO, and chosen-only control."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from navisec.choice_panel import score_model, write_json
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_grpo import SFT_SHA, tensor_digest, TRL_VERSION
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions
from navisec.v4_data import V3, load, rank, encode_pair, clean_pair, hard_pair

RATES = (5e-7, 2e-6)


def gpu():
    import torch
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError('Exactly one SCC BF16 GPU required')


def model_and_tokenizer(train=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    gpu()
    if adapter_fingerprint(V3) != SFT_SHA:
        raise ValueError('Immutable Navi v3 fingerprint mismatch')
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
             dtype=torch.bfloat16, local_files_only=True).to('cuda')
    return PeftModel.from_pretrained(model, str(V3), is_trainable=train), tok


def verify_files(folder, spec):
    for name, value in spec['files'].items():
        if Path(name).name != name or sha256_file(folder/name) != value:
            raise ValueError('Frozen input changed: ' + name)


def validate_parts(parts):
    all_ids, all_prompts, groups = set(), set(), {}
    for split, rows in parts.items():
        for row in rows:
            clean_pair(row)
            key = json.dumps(row['prompt'], sort_keys=True)
            if row['id'] in all_ids or key in all_prompts or row['assigned_split'] != split:
                raise ValueError('Duplicate preference or split mismatch')
            all_ids.add(row['id'])
            all_prompts.add(key)
            for g in row['source_groups']:
                if g in groups and groups[g] != split:
                    raise ValueError('Preference source leakage')
                groups[g] = split


def mine(inputs, output):
    import torch
    verify_payload(Path.cwd())
    spec = load(inputs/'manifest.json')
    verify_files(inputs, spec)
    if output.exists():
        raise ValueError('Preserve earlier preference mining')
    rows = read_jsonl(inputs/'mcq.jsonl')
    model, tokenizer = model_and_tokenizer()
    model.eval()
    predictions, _ = score_model(model, tokenizer, [{**r, 'task': r['topic']} for r in rows], qwen=True)
    if len(predictions) != len(rows):
        raise ValueError('Missing mining predictions')
    pools, rejected = defaultdict(list), Counter()
    for r, prediction in zip(rows, predictions, strict=True):
        if prediction['id'] != r['id'] or prediction['answer'] != r['answer']:
            raise ValueError('Mining row mismatch')
        pair = hard_pair(r, prediction['scores'])
        if pair['gold_margin'] > 8:
            rejected['very_easy_margin'] += 1
            continue
        try:
            encode_pair(tokenizer, pair)
        except ValueError:
            rejected['pair_length_or_prefix'] += 1
            continue
        pools[(r['assigned_split'], r['topic'])].append(pair)
    for r in read_jsonl(inputs/'general.jsonl'):
        pools[(r['assigned_split'], r['topic'])].append(r)
    parts = {}
    for split in ('train', 'dev'):
        cyber = pools[(split, 'cybersecurity')]
        n = min(2000 if split == 'train' else 150, len(cyber))
        if split == 'train' and n < 500:
            raise ValueError('Too few accepted cyber preference pairs')
        cap = n//2 if split == 'train' else 75
        science = pools[(split, 'general_reasoning')][:cap]
        general = pools[(split, 'general_instruction')][:cap]
        if split == 'train' and (len(science) < 100 or len(general) < 100):
            raise ValueError('General replay quota failed')
        parts[split] = sorted(cyber[:n] + science + general, key=lambda r: rank('mix:' + r['id']))
    validate_parts(parts)
    output.mkdir(parents=True)
    write_jsonl(output/'mining_predictions.jsonl', predictions)
    for split, part in parts.items():
        write_jsonl(output/(split+'.jsonl'), part)
    token_counts = {}
    for split, part in parts.items():
        tokens = Counter()
        for row in part:
            enc = encode_pair(tokenizer, row)
            for side in ('chosen','rejected'):
                tokens[row['topic'] + ':' + side] += len(enc[side+'_ids'])
        token_counts[split] = dict(tokens)
    write_json(output/'manifest.json', {'format':'navi_v4_preferences_v1', 'initial_adapter_sha256':SFT_SHA,
        'input_manifest_sha256':sha256_file(inputs/'manifest.json'), 'rejected':dict(rejected),
        'files':{n:sha256_file(output/n) for n in ('train.jsonl','dev.jsonl','mining_predictions.jsonl')},
        'counts':{s:dict(Counter(r['topic'] for r in rs)) for s,rs in parts.items()},
        'response_tokens':token_counts, 'job_id':os.environ.get('JOB_ID'), 'gpu':torch.cuda.get_device_name(0),
        'mining_correct':sum(r['prediction']==r['answer'] for r in predictions), 'mining_n':len(predictions),
        'restrictions':'Research only; source-labelled MCQs, inherited Tulu preferences; no expert broad-audit claim'})
    print(json.dumps(load(output/'manifest.json')), flush=True)


def training_config(output, rate, steps, kind):
    if kind not in ('dpo','sft') or (kind=='dpo' and rate not in RATES) or (kind=='sft' and rate!=1e-5):
        raise ValueError('Outside bounded training recipe')
    if not 1 <= steps <= 125:
        raise ValueError('Outside half-epoch bound')
    return dict(output_dir=str(output), max_steps=steps, learning_rate=rate,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        lr_scheduler_type='cosine', warmup_steps=min(5, steps//10), max_grad_norm=.5,
        weight_decay=0., optim='adamw_torch', seed=42, data_seed=42,
        logging_steps=1, logging_nan_inf_filter=False, report_to='none', push_to_hub=False,
        save_strategy='no', dataloader_num_workers=0, remove_unused_columns=False)


def boundary_trainer_class():
    from trl import DPOTrainer
    class BoundaryDPOTrainer(DPOTrainer):
        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            # Tokenize ourselves to fail closed on Qwen's no-thinking prefix mismatch.
            required = {'prompt_ids','chosen_ids','rejected_ids'}
            if not required.issubset(dataset.column_names):
                raise ValueError('Only preflighted completion boundaries are accepted')
            return dataset
    return BoundaryDPOTrainer


def train(bundle, output, rate, kind, smoke=False):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from trl import DPOConfig
    verify_payload(Path.cwd())
    if output.exists():
        raise ValueError('Preserve existing training attempt')
    if importlib.metadata.version('trl') != TRL_VERSION:
        raise ValueError('Unverified TRL version')
    spec = load(bundle/'manifest.json')
    verify_files(bundle,spec)
    if spec['format']!='navi_v4_preferences_v1' or spec['initial_adapter_sha256']!=SFT_SHA:
        raise ValueError('Wrong frozen preference specification')
    parts = {s:read_jsonl(bundle/(s+'.jsonl')) for s in ('train','dev')}
    validate_parts(parts)
    rows = parts['train'][:32] if smoke else parts['train']
    steps = 2 if smoke else math.ceil(len(rows)/32)
    set_seed(42)
    model, tokenizer = model_and_tokenizer(train=True)
    encoded = [encode_pair(tokenizer,r) for r in rows]
    initial = tensor_digest(model,'default')
    args = training_config(output,rate,steps,kind)
    if kind=='dpo':
        args.update(beta=.1,loss_type=['sigmoid'],disable_dropout=True,max_length=2048,
                    precompute_ref_log_probs=True,precompute_ref_batch_size=1,pad_to_multiple_of=8)
        trainer=boundary_trainer_class()(model=model,processing_class=tokenizer,
                    args=DPOConfig(**args),train_dataset=Dataset.from_list(encoded),
                    eval_dataset=Dataset.from_list([encode_pair(tokenizer,r) for r in parts['dev'][:(4 if smoke else 300)]]))
        if 'ref' not in model.peft_config or tensor_digest(model,'ref')!=initial:
            raise RuntimeError('DPO reference is not an exact copy of trained Navi v3')
        batch=trainer.data_collator(encoded[:2])
        if int(batch['completion_mask'].sum())!=sum(len(r[k]) for r in encoded[:2] for k in ('chosen_ids','rejected_ids')):
            raise RuntimeError('DPO collator changed response boundaries')
        probe=torch.tensor([encoded[0]['prompt_ids']+encoded[0]['chosen_ids']],device='cuda')
        model.eval()
        with torch.inference_mode():
            model.set_adapter('default')
            policy_logits=model(input_ids=probe,use_cache=False,logits_to_keep=1).logits.float()
            model.set_adapter('ref')
            reference_logits=model(input_ids=probe,use_cache=False,logits_to_keep=1).logits.float()
        if not torch.equal(policy_logits,reference_logits):
            raise RuntimeError('Initial policy/reference logits differ')
        del policy_logits,reference_logits,probe,batch
        model.set_adapter('default')
        model.train()
        for name,p in model.named_parameters():
            if '.ref.' in name:
                p.requires_grad_(False)
    else:
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout):
                module.p=0.
        chosen=[{'input_ids':r['prompt_ids']+r['chosen_ids'],
                 'labels':[-100]*len(r['prompt_ids'])+r['chosen_ids']} for r in encoded]
        def collate(batch):
            size=max(len(r['input_ids']) for r in batch)
            return {k:torch.tensor([r[k]+[pad]*(size-len(r[k])) for r in batch])
                    for k,pad in (('input_ids',tokenizer.pad_token_id),('labels',-100))} | {
                    'attention_mask':torch.tensor([[1]*len(r['input_ids'])+[0]*(size-len(r['input_ids'])) for r in batch])}
        trainer=Trainer(model=model,args=TrainingArguments(**args),train_dataset=Dataset.from_list(chosen),
                        data_collator=collate,processing_class=tokenizer)
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n or '.default.' not in n or '.language_model.layers.' not in n for n,_ in trainable):
        raise RuntimeError('Unexpected trainable weights')
    milestones=sorted({max(1,math.ceil(steps/2)),steps})
    output.mkdir(parents=True,exist_ok=True)
    metadata={'status':'starting','kind':kind,'config':args,'smoke':smoke,'steps':steps,'milestones':milestones,
        'initial_tensor_sha256':initial,'initial_adapter_sha256':SFT_SHA,
        'training_manifest_sha256':sha256_file(bundle/'manifest.json'),'versions':environment_versions(),
        'gpu':torch.cuda.get_device_name(0),'job_id':os.environ.get('JOB_ID'),
        'code_manifest_sha256':sha256_file(Path('payload_manifest.json'))}
    write_json(output/'run_manifest.json',metadata)
    gradient_seen=[]
    class Guard(TrainerCallback):
        def on_pre_optimizer_step(self,args,state,control,**kwargs):
            gs=[p.grad for _,p in trainable if p.grad is not None]
            if not gs or not all(torch.isfinite(g).all().item() for g in gs):
                raise RuntimeError('Missing/nonfinite preference gradient')
            gradient_seen.append(any(torch.count_nonzero(g).item()>0 for g in gs))
        def on_log(self,args,state,control,logs=None,**kwargs):
            if any(isinstance(v,(float,int)) and not math.isfinite(v) for v in (logs or {}).values()):
                raise RuntimeError('Nonfinite training metric')
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step in milestones:
                if kind=='dpo' and tensor_digest(model,'ref')!=initial:
                    raise RuntimeError('Frozen reference drift')
                folder=output/f'checkpoint-{state.global_step}'
                model.save_pretrained(folder,selected_adapters=['default'])
                tokenizer.save_pretrained(folder)
            return control
    trainer.add_callback(Guard())
    result=trainer.train()
    heldout=trainer.evaluate() if kind=='dpo' else None
    trainer.save_state()
    final=tensor_digest(model,'default')
    if final==initial or not any(gradient_seen) or not math.isfinite(result.metrics['train_loss']):
        raise RuntimeError('Training did not make a finite nonzero update')
    if kind=='dpo' and tensor_digest(model,'ref')!=initial:
        raise RuntimeError('Reference changed')
    if adapter_fingerprint(V3)!=SFT_SHA or any(not torch.isfinite(p).all().item() for _,p in trainable):
        raise RuntimeError('Source changed or nonfinite final weights')
    write_json(output/'run_manifest.json',{**metadata,'status':'completed','metrics':result.metrics,
        'policy_changed':True,'reference_unchanged':kind=='dpo','final_tensor_sha256':final,
        'nonzero_gradient_steps':sum(gradient_seen),'heldout_preference_metrics':heldout,
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('mine','train'))
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kind',choices=('dpo','sft'),default='dpo')
    p.add_argument('--rate',type=float,default=5e-7)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    mine(a.bundle,a.output) if a.mode=='mine' else train(a.bundle,a.output,a.rate,a.kind,a.smoke)
