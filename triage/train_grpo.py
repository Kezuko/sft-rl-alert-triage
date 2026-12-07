"""Stage 2: reinforcement learning with GRPO, starting from the SFT model.

For each alert the model samples several answers; each is scored by the reward
functions in scoring.py (valid JSON, correct verdict with a larger penalty for a
missed intrusion, correct ATT&CK technique). GRPO pushes the model toward the
answers that scored above the group average.
"""
from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from .modeling import model_dtype, precision_flags
from .scoring import REWARD_FUNCS
from .train_sft import LORA_TARGETS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/sft_merged")
    ap.add_argument("--data", default="data/rl_train.jsonl")
    ap.add_argument("--out", default="out/grpo")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8, help="completions per step; multiple of num-generations")
    a = ap.parse_args()

    ds = load_dataset("json", data_files=a.data, split="train")
    cfg = GRPOConfig(
        output_dir=a.out,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=1,
        num_generations=a.num_generations,
        max_completion_length=128,
        temperature=1.0,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        model_init_kwargs={"dtype": model_dtype()},
        seed=42,
        **precision_flags(),
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=a.model, reward_funcs=REWARD_FUNCS, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()

    merged_dir = a.out + "_merged"
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    trainer.processing_class.save_pretrained(merged_dir)
    print(f"Saved merged GRPO model to {merged_dir}")


if __name__ == "__main__":
    main()
