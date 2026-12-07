"""Evaluate a model on a held-out alert set and report SOC triage metrics.

Example:
  python -m triage.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --data data/eval_iid.jsonl --tag base
  python -m triage.evaluate --model out/sft_merged --data data/eval_ood.jsonl --tag sft
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .modeling import load
from .prompts import prompt_messages
from .scoring import compute_metrics, parse_output


def generate(model, tok, examples, batch_size=16, max_new_tokens=160) -> list[str]:
    outs = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        texts = [tok.apply_chat_template(prompt_messages(e["alert"]), tokenize=False, add_generation_prompt=True)
                 for e in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True))
        print(f"  {min(i + batch_size, len(examples))}/{len(examples)}", flush=True)
    return outs


def run(model_path: str, data: str, tag: str, out_dir: str = "results", adapter: str | None = None,
        limit: int | None = None, batch_size: int = 16) -> dict:
    examples = [json.loads(l) for l in Path(data).read_text().splitlines() if l.strip()]
    if limit:
        examples = examples[:limit]
    model, tok = load(model_path, adapter)
    raw = generate(model, tok, examples, batch_size=batch_size)
    preds = [parse_output(r) for r in raw]
    metrics = compute_metrics([e["label"] for e in examples], preds)
    metrics.update({"model": tag, "eval_set": Path(data).stem})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"preds_{tag}_{Path(data).stem}.jsonl").open("w") as f:
        for e, r, p in zip(examples, raw, preds):
            f.write(json.dumps({"id": e["id"], "scenario": e["scenario"], "gold": e["label"],
                                "raw": r, "parsed": p}) + "\n")
    with (out / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(metrics) + "\n")
    print(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    run(a.model, a.data, a.tag, a.out, a.adapter, a.limit, a.batch_size)


if __name__ == "__main__":
    main()
