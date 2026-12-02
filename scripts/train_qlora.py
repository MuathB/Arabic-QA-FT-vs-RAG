# === TRAINING SCRIPT (Cell 1) ===
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
import torch
import pandas as pd

# Step 1: Load model in 4-bit
model_id = "./c4ai-command-r7b-arabic-02-2025"

bnb_config = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": torch.float16,
    "device_map": "auto",
}

# Load tokenizer and base model
tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, trust_remote_code=True, **bnb_config)

# Step 2: Prepare model for QLoRA
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# Step 3: Load and split dataset
raw_df = pd.read_json("qa_4_variations_dataset.json", lines=True)
train_df, val_df = train_test_split(raw_df, test_size=0.2, random_state=42)
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# Step 4: Tokenization function
def preprocess(example):
    tokenized = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=True,
        return_tensors=None,
        padding="max_length",
        truncation=True,
        max_length=1024
    )
    return {
        "input_ids": tokenized,
        "attention_mask": [1] * len(tokenized),
        "labels": tokenized
    }

train_dataset = train_dataset.map(preprocess)
val_dataset = val_dataset.map(preprocess)

# Step 5: Training configuration
training_args = TrainingArguments(
    output_dir="./qlora-output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=8,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=4,
    report_to="none"
)

# Step 6: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer
)

# Step 7: Start training
model.config.use_cache = False
print("Model is on device:", model.base_model.model.model.layers[0].self_attn.q_proj.weight.device)
trainer.train()

# Step 8: Save final model
model.save_pretrained("qlora-checkpoints")
tokenizer.save_pretrained("qlora-checkpoints")
