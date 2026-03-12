import os
from datasets import load_dataset

RAW_PATH = "data/raw"

os.makedirs(RAW_PATH, exist_ok=True)

print("Downloading DelucionQA dataset...")

dataset = load_dataset("corvicai/delucionqa")

dataset.save_to_disk(f"{RAW_PATH}/delucionqa")

print("Dataset saved to data/raw/")