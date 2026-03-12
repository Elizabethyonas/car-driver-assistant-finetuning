from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments, Trainer

MODEL = "openai/gpt-oss-20b"

dataset = load_dataset(
    "json",
    data_files="data/processed/train.jsonl"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL)

def tokenize(example):
    prompt = f"""
    Question: {example['instruction']}
    Context: {example['input']}
    Answer:
    {example['output']}
    """
    return tokenizer(prompt, truncation=True, max_length=512)

dataset = dataset.map(tokenize)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    device_map="auto"
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","v_proj"],
    lora_dropout=0.05,
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="models",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

trainer.train()