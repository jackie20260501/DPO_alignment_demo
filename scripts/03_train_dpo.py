#!/usr/bin/env python3
"""Train Qwen/Qwen2.5-0.5B-Instruct with TRL DPOTrainer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

try:
    from peft import LoraConfig, get_peft_model
except ImportError:  # pragma: no cover
    LoraConfig = None
    get_peft_model = None


DEFAULT_CONFIG: dict[str, Any] = {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "dataset_path": "data/preference_dataset.jsonl",
    "output_dir": "models/dpo_aligned_model",
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "learning_rate": 5.0e-6,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "beta": 0.1,
    "max_prompt_length": 512,
    "max_length": 1024,
    "logging_steps": 1,
    "save_steps": 50,
    "seed": 42,
}


def load_config(path: Path) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config must be a mapping: {path}")
        config.update(loaded)
    return config


def maybe_write_default_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    print(f"Wrote default config -> {path}")


def build_lora_model(model: AutoModelForCausalLM, config: dict[str, Any]) -> AutoModelForCausalLM:
    if not config.get("use_lora", True):
        return model
    if LoraConfig is None or get_peft_model is None:
        raise RuntimeError("peft is required for LoRA training. Install peft or set use_lora: false.")

    lora_config = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRL DPO training.")
    parser.add_argument("--config", default="configs/dpo_config.yaml")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    maybe_write_default_config(config_path, config)

    if args.dataset_path:
        config["dataset_path"] = args.dataset_path
    if args.output_dir:
        config["output_dir"] = args.output_dir

    dataset_path = Path(config["dataset_path"])
    if not dataset_path.exists() or dataset_path.stat().st_size == 0:
        raise SystemExit(f"Dataset missing or empty: {dataset_path}. Run scripts/01_prepare_dataset.py first.")

    model_name = config["model_name"]
    output_dir = config["output_dir"]
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if not torch.cuda.is_available():
        model.to("cpu")
    model.config.use_cache = False
    model = build_lora_model(model, config)

    train_dataset = load_dataset("json", data_files=str(dataset_path), split="train")

    training_args = DPOConfig(
        output_dir=output_dir,
        learning_rate=float(config["learning_rate"]),
        num_train_epochs=float(config["num_train_epochs"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        beta=float(config["beta"]),
        max_prompt_length=int(config["max_prompt_length"]),
        max_length=int(config["max_length"]),
        logging_steps=int(config["logging_steps"]),
        save_steps=int(config["save_steps"]),
        seed=int(config["seed"]),
        report_to=[],
        remove_unused_columns=False,
    )

    try:
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            processing_class=tokenizer,
            train_dataset=train_dataset,
        )
    except TypeError:
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
        )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved DPO model -> {output_dir}")


if __name__ == "__main__":
    main()
