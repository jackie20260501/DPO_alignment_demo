#!/usr/bin/env python3
"""Create a Markdown comparison report for baseline and DPO outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def short(text: str, limit: int = 900) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and DPO model generations.")
    parser.add_argument("--baseline", default="outputs/baseline_outputs.jsonl")
    parser.add_argument("--dpo", default="outputs/dpo_outputs.jsonl")
    parser.add_argument("--output", default="outputs/comparison.md")
    args = parser.parse_args()

    baseline_rows = read_jsonl(Path(args.baseline))
    dpo_rows = read_jsonl(Path(args.dpo))

    if not baseline_rows:
        raise SystemExit(f"Baseline output missing or empty: {args.baseline}")
    if not dpo_rows:
        raise SystemExit(
            f"DPO output missing or empty: {args.dpo}. Generate it with scripts/02_baseline_generate.py "
            "--model_path models/dpo_aligned_model --output_path outputs/dpo_outputs.jsonl"
        )

    dpo_by_prompt = {row.get("prompt", ""): row for row in dpo_rows}
    lines: list[str] = [
        "# Baseline vs DPO Comparison",
        "",
        f"- Baseline rows: {len(baseline_rows)}",
        f"- DPO rows: {len(dpo_rows)}",
        "",
    ]

    matched = 0
    for index, base in enumerate(baseline_rows, start=1):
        prompt = base.get("prompt", "")
        dpo = dpo_by_prompt.get(prompt)
        if dpo is None:
            continue
        matched += 1
        lines.extend(
            [
                f"## Example {index}",
                "",
                "**Prompt**",
                "",
                short(prompt),
                "",
                "**Baseline output**",
                "",
                short(base.get("response", "")),
                "",
                "**DPO output**",
                "",
                short(dpo.get("response", "")),
                "",
                "**Manual note**",
                "",
                "- Judge which answer better follows the preference style: clearer, safer, more accurate, and less overconfident.",
                "",
            ]
        )

    lines.insert(4, f"- Matched prompts: {matched}")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote comparison report -> {output_path}")


if __name__ == "__main__":
    main()
