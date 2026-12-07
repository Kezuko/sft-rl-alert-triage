"""Stage 1: supervised fine-tuning (SFT) with LoRA on labelled triage examples.

Then merges the LoRA adapter into the base weights so stage 2 (GRPO) can start from it.
"""
from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from .modeling import DEFAULT_MODEL, model_dtype, precision_flags

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="data/sft_train.jsonl")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    a = ap.parse_args()

    ds = load_dataset("json", data_files=a.data, split="train")
    cfg = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        logging_steps=10,
        save_strategy="no",
        max_length=1024,
        report_to="none",
        model_init_kwargs={"dtype": model_dtype()},
        seed=42,
        **precision_flags(),
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()

    merged_dir = a.out + "_merged"
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    trainer.processing_class.save_pretrained(merged_dir)
    print(f"Saved merged SFT model to {merged_dir}")


if __name__ == "__main__":
    main()
