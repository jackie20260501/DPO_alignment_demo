#!/usr/bin/env python3
"""Generate responses from a base model or a DPO LoRA adapter for comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except ImportError:  # pragma: no cover
    PeftModel = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def adapter_config_path(model_path: str) -> Path | None:
    path = Path(model_path)
    config_path = path / "adapter_config.json"
    if path.exists() and config_path.exists():
        return config_path
    return None


def load_adapter_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid adapter config: {config_path}")
    return config


def tokenizer_source_for(model_path: str, base_model_name: str | None) -> str:
    local_path = Path(model_path)
    tokenizer_files = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
    if local_path.exists() and any((local_path / name).exists() for name in tokenizer_files):
        return model_path
    return base_model_name or model_path


def load_model_and_tokenizer(model_path: str, dtype: torch.dtype) -> tuple[Any, Any]:
    adapter_config = adapter_config_path(model_path)
    is_adapter = adapter_config is not None

    base_model_name: str | None = None
    if is_adapter:
        if PeftModel is None:
            raise RuntimeError("peft is required to load a LoRA adapter. Install peft or pass a full model path.")
        adapter_data = load_adapter_config(adapter_config)
        base_model_name = adapter_data.get("base_model_name_or_path")
        if not base_model_name:
            raise RuntimeError(f"adapter_config.json does not contain base_model_name_or_path: {adapter_config}")
        print(f"Detected LoRA adapter: {model_path}")
        print(f"Loading base model: {base_model_name}")
    else:
        print(f"Loading full/base model: {model_path}")

    tokenizer_source = tokenizer_source_for(model_path, base_model_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_or_full_path = base_model_name if is_adapter else model_path
    model = AutoModelForCausalLM.from_pretrained(
        base_or_full_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_path)
        print("Loaded LoRA adapter on top of base model.")

    if not torch.cuda.is_available():
        model.to("cpu")
    model.eval()
    return model, tokenizer


def build_inputs(tokenizer: AutoTokenizer, prompt: str, device: torch.device) -> dict[str, torch.Tensor]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = f"User: {prompt}\nAssistant:"
    return tokenizer(text, return_tensors="pt").to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model outputs for prompts in a preference dataset.")
    parser.add_argument("--model_path", "--model-name", dest="model_path", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset_path", default="data/preference_dataset.jsonl")
    parser.add_argument("--output_path", default="outputs/baseline_outputs.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of prompts to generate. 0 means all.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists() or dataset_path.stat().st_size == 0:
        raise SystemExit(f"Dataset missing or empty: {dataset_path}. Run scripts/01_prepare_dataset.py first.")

    rows = read_jsonl(dataset_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model, tokenizer = load_model_and_tokenizer(args.model_path, dtype)

    outputs: list[dict[str, str]] = []
    for row in tqdm(rows, desc="Generating"):
        prompt = row["prompt"]
        inputs = build_inputs(tokenizer, prompt, device)
        input_len = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            generate_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "top_p": args.top_p,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generate_kwargs["temperature"] = args.temperature
            generated = model.generate(**inputs, **generate_kwargs)
        response = tokenizer.decode(generated[0][input_len:], skip_special_tokens=True).strip()
        outputs.append({"prompt": prompt, "response": response})

    output_path = Path(args.output_path)
    write_jsonl(output_path, outputs)
    print(f"Wrote {len(outputs)} generations -> {output_path}")


if __name__ == "__main__":
    main()
