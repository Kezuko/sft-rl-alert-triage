# sft-rl-alert-triage

Post-training a small open LLM (Qwen2.5-0.5B-Instruct) to triage security alerts, in two stages:

1. **SFT** (supervised fine-tuning with LoRA) on labelled alerts, so the model learns the task and the output format.
2. **GRPO** (reinforcement learning) with rule-based rewards that penalise a missed intrusion more than a false alarm.

Each stage is measured on the same held-out alerts with SOC metrics: detection rate, false-positive rate, triage accuracy, ATT&CK technique accuracy and valid-output rate. A second eval set contains attack types the model never saw in training, to test whether it generalises or only memorises.

## The task

Input: one alert (EDR, SIEM or CloudTrail) as JSON. Output: JSON only.

```json
{"verdict": "true_positive", "technique": "T1003.001", "confidence": "high",
 "reason": "LSASS memory is dumped to a file, which indicates credential theft."}
```

## Data

`triage/data_gen.py` generates seeded, labelled synthetic alerts. Every scenario fires the **same detection rule** for a malicious variant and a benign look-alike, so the rule name gives nothing away and the model has to read the evidence (parent process, signer, path, destination, volume, timing, change tickets).

| Group | Scenarios |
|---|---|
| Training and in-distribution eval | encoded PowerShell from Office vs endpoint-management scripts; certutil download vs CRL refresh; LSASS dump vs security product access; ClickFix-style mshta vs internal HTA app; persistence via scheduled task vs vendor updaters; web-shell account creation vs approved provisioning; password spraying vs post-password-change failures; C2 beaconing vs update polling |
| Held out (never trained on) | web shell child process vs ASP.NET compilation; rclone exfiltration to MEGA vs OneDrive sync; AWS IAM enumeration with a new foreign IP vs a scheduled CSPM scanner |

Splits: 1,200 SFT examples, 400 RL prompts, 240 in-distribution eval, 120 out-of-distribution eval, about 40% malicious. Unit tests check that no alert appears in two splits, held-out scenarios never reach training data, severity is fixed per rule (so it cannot leak the label), and every scenario has both classes.

## Rewards (GRPO)

| Reward | Value |
|---|---|
| Valid JSON with an allowed verdict | +0.5 (invalid: -1) |
| Correct verdict | +2 |
| Missed intrusion (said benign, was malicious) | -3 |
| False alarm (said malicious, was benign) | -1 |
| Correct ATT&CK technique on a detected intrusion | +1 (same parent technique: +0.5) |

The same parser scores RL rewards and evaluation, so the model is rewarded for exactly what it is measured on.

## Results

First run, Colab T4, Qwen2.5-0.5B-Instruct, SFT 1 epoch then GRPO 200 steps. Raw predictions are in `results/`.

| Model | Eval set | Detection rate | Missed | FP rate | Precision | Triage acc. | ATT&CK acc. | Valid JSON |
|---|---|---|---|---|---|---|---|---|
| base | eval_iid | 0.0% | 94 | 0.0% | 0.0% | 60.8% | 0.0% | 100.0% |
| sft | eval_iid | 90.4% | 9 | 0.7% | 98.8% | 95.8% | 100.0% | 100.0% |
| grpo | eval_iid | 100.0% | 0 | 2.1% | 96.9% | 98.8% | 98.9% | 100.0% |
| base | eval_ood | 0.0% | 58 | 0.0% | 0.0% | 51.7% | 0.0% | 100.0% |
| sft | eval_ood | 100.0% | 0 | 100.0% | 48.3% | 48.3% | 0.0% | 100.0% |
| grpo | eval_ood | 100.0% | 0 | 88.7% | 51.3% | 48.3% | 0.0% | 94.2% |

What happened:

- The base model calls everything benign. 61% "accuracy" with 0% detection, which is why accuracy alone is useless here.
- SFT missed 9 intrusions, all C2 beaconing. GRPO fixed all 9 and paid for it with a few more false alarms on beaconing (0.7% to 2.1%). That is the asymmetric reward doing its job.
- On attack types it never saw, it falls apart: it flags nearly everything and maps each new attack to the closest one it knows (web shell became "local account creation", AWS recon became "brute force"). It learned shortcuts like "w3wp.exe = bad" because w3wp only ever appeared in attacks during training. GRPO also broke the JSON on 7 answers (unescaped quotes in the reason).
- Next thing to try: add benign web-server and cloud scenarios to training to break those shortcuts, and see if the held-out FP rate drops.

## Run it

On Google Colab (free T4 GPU): open `run_in_colab.ipynb` and run the cells top to bottom (about 1 to 1.5 hours).

Locally with a GPU:

```bash
pip install -r requirements.txt
python -m triage.data_gen --out data && python -m pytest -q
python -m triage.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --data data/eval_iid.jsonl --tag base
python -m triage.train_sft --out out/sft
python -m triage.evaluate --model out/sft_merged --data data/eval_iid.jsonl --tag sft
python -m triage.train_grpo --model out/sft_merged --out out/grpo
python -m triage.evaluate --model out/grpo_merged --data data/eval_iid.jsonl --tag grpo
python -m triage.report
```

## Limitations

- The alerts are synthetic and template-based, so in-distribution scores will be optimistic. The held-out set is the more honest number.
- A 0.5B model and a few hundred eval alerts: this demonstrates the method and the measurement, not production performance.
- The model sees one alert at a time with no tools. In a real system it would sit behind a validation gate and human review, and investigate with queries.
