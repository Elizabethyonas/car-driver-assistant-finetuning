"""
train.py

Fine-tunes a language model on the prepared car manual QA dataset.
Uses PEFT (LoRA) + TRL (SFTTrainer) for efficient fine-tuning.

Config is loaded from configs/train.yaml.
"""

import yaml
from pathlib import Path

# Placeholder – training logic will be added in a later step.
CONFIG_PATH = Path("configs/train.yaml")


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config(CONFIG_PATH)
    print("Training config loaded:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    print("\nTraining script is not yet implemented.")
    print("Next steps:")
    print("  1. Run scripts/prepare_data.py to generate data/processed/train.jsonl")
    print("  2. Choose a base model (e.g. mistralai/Mistral-7B-Instruct-v0.2)")
    print("  3. Implement SFTTrainer fine-tuning loop here")


if __name__ == "__main__":
    main()
