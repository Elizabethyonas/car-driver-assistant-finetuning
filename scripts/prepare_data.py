"""
prepare_data.py

Converts raw car manual QA data into a clean, model-ready training format.
Input:  data/raw/
Output: data/processed/
"""

import json
import os
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_raw_data(filepath: Path) -> list[dict]:
    """Load raw QA pairs from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def format_as_instruction(sample: dict) -> dict:
    """
    Convert a raw QA pair into an instruction-following format.

    Expected input:
        {"question": "...", "answer": "..."}

    Output (chat / instruction format):
        {"instruction": "...", "input": "", "output": "..."}
    """
    return {
        "instruction": sample["question"],
        "input": "",
        "output": sample["answer"],
    }


def save_processed(data: list[dict], output_path: Path) -> None:
    """Save processed data as a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} samples to {output_path}")


def main():
    raw_files = list(RAW_DIR.glob("*.json"))

    if not raw_files:
        print(f"No JSON files found in {RAW_DIR}. Add your raw QA data first.")
        return

    all_samples = []
    for filepath in raw_files:
        print(f"Loading: {filepath}")
        raw = load_raw_data(filepath)
        formatted = [format_as_instruction(s) for s in raw]
        all_samples.extend(formatted)

    print(f"Total samples: {len(all_samples)}")
    save_processed(all_samples, PROCESSED_DIR / "train.jsonl")


if __name__ == "__main__":
    main()
