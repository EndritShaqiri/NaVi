# Navi-9B-Sec

Endrit Shaqiri, Boston University. Code accompanying the CS599 B1 final report.
The report's Navi v1 SFT and Navi v2 DPO correspond to `v3` and `v4` in the internal experiment paths. The initial 18,000-example SFT pilot is separate from both.

## Install

In an isolated Python environment on Linux/SCC:

```sh
python -m pip install -e '.[data,train,test]' 'trl==1.17.1'
python -m pytest -q
```

GPU training and evaluation require a CUDA device with BF16 support. Download the model snapshots into your Hugging Face cache before running commands that use offline loading. Set `NAVI_EXPERIMENTS` to the absolute path of your local experiment directory, and set `REPAIR_ROOT`, `BASELINE_ROOT`, and the input hashes when using the SCC launchers. No BU login or account path is embedded in this checkout.

## Data and model sources

Download from the upstream sources rather than redistributing training data or checkpoints:

| Purpose | Source and expected input |
| --- | --- |
| Parent | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), pinned in `navisec/train_sft.py` |
| Cyber SFT | [MITRE ATT&CK STIX data](https://github.com/mitre-attack/attack-stix-data/tree/a8db2f52eb933c9c99060c123e088b3326d3a607) and [CWE 5.0](https://cwe.mitre.org/data/downloads.html); the enterprise JSON and XML ZIP are verified in `navisec/v3_sources.py` as `tmp/v3_official_attack.json` and `tmp/v3_official_cwe.zip`. |
| General SFT | [SciQ](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815) science questions and support passages, and the [SmolTalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) Magpie shard `data/raw/smoltalk2_magpie_0.parquet`. `navisec/knowledge_full.py` specifies the SciQ checksums. |
| Preference sources | ATT&CK/CWE, [OWASP ASVS 5.0.0](https://github.com/OWASP/ASVS/tree/v5.0.0), [D3FEND 1.6.0 CSV](https://d3fend.mitre.org/ontologies/d3fend/1.6.0/d3fend.csv), SciQ, and the [pinned Tulu 3 preference mixture](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture/tree/78a6f00785946cd24276c5dd075f83a143a3b1e6). `navisec/v4_data.py` defines the expected bundle. |
| Pilot | [Trendyol instructions](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset), SmolTalk2, and the generated policy and CVSS examples from `navisec/generate_verified.py`. |
| Evaluation only | [CTIBench](https://huggingface.co/datasets/AI4Sec/cti-bench/tree/9237e1636ee3e168fbe5ebdcc1c571de0525e568) (`cti-mcq.tsv` and `cti-rcm.tsv`), [SecEval](https://huggingface.co/datasets/XuanwuAI/SecEval), and [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe). The comparison model is [Foundation-Sec-8B](https://huggingface.co/fdtn-ai/Foundation-Sec-8B). |

Follow upstream data licenses and retain required notices. Some sources have separate reuse terms. The public sources alone do not supply the exact frozen panels, intermediate experiment manifests, or trained adapters for the original SCC jobs.

## Run order

1. **Pilot:** `navisec.generate_verified`, `navisec.prepare_public`, `navisec.prepare_eval`, `navisec.train_sft`, and `navisec.evaluate` generate and evaluate the initial mixed-data experiment. See each module's `--help` for input paths.
2. **Source-grounded SFT:** Construct the baseline and protected sets using `navisec.v3_baseline`. Use `navisec.v3_data` to build the source-separated candidates and freeze the 4,205/103 train/dev mixture. Run the half-epoch SFT pilots via `navisec.v3_experiment pilot` (rates `5e-6` and `1e-5`); step 132 of the latter is the reported adapter. See `scripts/scc_v3_*.sh` for the original invocation pattern with each bundle and manifest hash.
3. **DPO and control:** In an isolated run directory with the original frozen inputs available, run `python -m navisec.v4_data prepare --output inputs`. Run `python -m navisec.v4_experiment run --stage STAGE` for `mine`, `low`, `high`, `control`, `lock`, and `final`, in that order. `mine` includes a smoke test and generates labels and hard negatives; `lock` captures selection and the evaluation plan before final scoring. The low-rate step 71 checkpoint is the reported experimental DPO adapter; the `control` uses only the chosen responses. The code checks manifests and checkpoint fingerprints rather than treating substituted inputs as the original run.
4. **CTI-RCM:** The evaluation uses the frozen `frozen/cti_rcm.jsonl` derived using `navisec.cwe_specialist.rcm_rows` from the pinned TSV. Use `python /path/to/NaVi/scripts/eval_navi_rcm.py lock` in the evaluation run directory, then `score parent`, `score navi_v3`, and `score navi_v4` as separate invocations of the same script, then `summarize`. The zero-shot prompt requests a single CWE code and scores it against the accepted labels; it does not ask for reproduction instructions.

Exact numerical replication needs the corresponding frozen SCC inputs and adapters. The final report aggregates below come from the author's final rerun, not the earlier locked job outputs used for the separate paired analyses.

| Final rerun | CTI-MCQ /200 | SecEval /200 | CTI-RCM /1,000 | MMLU /1,140 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B parent | 150 | 171 | 652 | 904 |
| Navi v1 SFT | 151 | 168 | 646 | 911 |
| Navi v2 DPO | 150 | 169 | 646 | 908 |
| Foundation-Sec-8B base | 135 | 136 | Not reported | 603 |
