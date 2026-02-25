# Car Driver Assistant – Fine Tuning

This repository is the initial setup for a driver assistant model that answers
questions about a specific car using its manual and technical documentation.

The project focuses on preparing car manual QA data and fine-tuning a language model
for closed-domain question answering.

## Project Structure

```
car-driver-assistant-finetuning/
│
├── data/
│   ├── raw/              # Original datasets (manual QA, PDFs, CSV, etc.)
│   └── processed/        # Prepared data ready for training
│
├── notebooks/
│   └── explore_dataset.ipynb   # Inspect & clean data
│
├── scripts/
│   ├── prepare_data.py   # Convert raw data to training format
│   └── train.py          # Fine-tuning script
│
├── configs/
│   └── train.yaml        # Training hyperparameters
│
├── models/
│   └── .gitkeep          # Saved checkpoints (git-ignored)
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Pipeline

1. Place raw data (QA JSON, PDFs, CSVs) in `data/raw/`
2. Run `scripts/prepare_data.py` to clean and format data into `data/processed/`
3. Configure training parameters in `configs/train.yaml`
4. Run `scripts/train.py` to fine-tune the model
5. Checkpoints are saved to `models/`

## Goal

Build a closed-domain question-answering assistant grounded in a specific car manual,
capable of answering driver questions accurately and concisely.
