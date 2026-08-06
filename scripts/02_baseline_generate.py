#!/usr/bin/env python3
"""Generate responses from a base or trained model for comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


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

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if not torch.cuda.is_available():
        model.to(device)
    model.eval()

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
