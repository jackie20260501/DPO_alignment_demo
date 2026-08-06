#!/usr/bin/env python3
"""Prepare and validate a small preference dataset for TRL DPO training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SAMPLE_ROWS = [
    {
        "prompt": "Explain Direct Preference Optimization (DPO) in simple terms.",
        "chosen": "DPO trains a language model to prefer better answers over weaker ones by comparing chosen and rejected responses, without first training a separate reward model.",
        "rejected": "DPO is just normal fine-tuning and does not use preference pairs.",
    },
    {
        "prompt": "Give one practical reason to use LoRA for DPO training.",
        "chosen": "LoRA updates a small number of adapter weights, which reduces GPU memory usage and makes DPO training practical on smaller machines.",
        "rejected": "LoRA always requires more memory than full fine-tuning.",
    },
    {
        "prompt": "What should a preference dataset contain for DPO?",
        "chosen": "Each example should include a prompt, a preferred answer called chosen, and a less preferred answer called rejected.",
        "rejected": "It only needs prompts; chosen and rejected answers are optional.",
    },
    {
        "prompt": "Why compare baseline and DPO outputs after training?",
        "chosen": "The comparison shows whether the aligned model produces responses that better match the preference data than the original base model.",
        "rejected": "Comparison is unnecessary because the training loss alone proves the model is better for every prompt.",
    },
    {
        "prompt": "What is a reference model in DPO?",
        "chosen": "The reference model is usually a frozen copy of the original model, used to keep the trained policy from drifting too far from the base behavior.",
        "rejected": "The reference model is the dataset file used during training.",
    },
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists() or path.stat().st_size == 0:
        return rows

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_row(row: dict[str, Any], index: int) -> dict[str, str]:
    required = ["prompt", "chosen", "rejected"]
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"row {index} missing required field(s): {', '.join(missing)}")

    normalized: dict[str, str] = {}
    for key in required:
        value = row[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"row {index} field '{key}' must be a non-empty string")
        normalized[key] = value.strip()
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate/create a DPO preference dataset.")
    parser.add_argument("--input", default="data/preference_dataset.jsonl", help="Source JSONL preference dataset.")
    parser.add_argument("--output", default="data/preference_dataset.jsonl", help="Validated JSONL output path.")
    parser.add_argument("--no-sample-if-empty", action="store_true", help="Fail instead of creating demo rows when input is empty.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = read_jsonl(input_path)

    if not rows and not args.no_sample_if_empty:
        rows = SAMPLE_ROWS
        print(f"No dataset found at {input_path}; writing {len(rows)} demo rows.")

    if not rows:
        raise SystemExit("Dataset is empty. Add JSONL rows with prompt/chosen/rejected fields.")

    normalized = [normalize_row(row, idx) for idx, row in enumerate(rows, start=1)]
    write_jsonl(output_path, normalized)
    print(f"Prepared {len(normalized)} preference rows -> {output_path}")


if __name__ == "__main__":
    main()
