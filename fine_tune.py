from pathlib import Path

import torch
import unsloth  # noqa: F401 - Import unsloth at the top for optimizations
from datasets import load_dataset
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from unsloth import FastLanguageModel

# --- CONFIGURATION ---
# We use the BASE model, not Instruct, because we are teaching it
# raw code completion patterns, not "Q&A" chat behavior.
MODEL_NAME = "Qwen/Qwen2.5-Coder-3B"
# Keep this in sync with prepare_dataset.py's OUTPUT_FILE
DATASET_FILE = "data/fim_dataset.jsonl"
OUTPUT_DIR = "qwen_fim_finetuned"
MAX_SEQ_LENGTH = 2048  # Should match your dataset generation window
DTYPE = None  # None = auto detection (Float16 or Bfloat16)
LOAD_IN_4BIT = False

# 1. Load Model & Tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)

# 2. Add LoRA Adapters
# We target all linear layers to maximize the "style transfer" effect
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # Rank: 16 is a good balance for code.
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,  # Optimized to 0 for Unsloth
    bias="none",  # Optimized to "none" for Unsloth
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

# 3. Load Your Dataset
# The dataset is already formatted as a single string in the "text" column
dataset_path = Path(DATASET_FILE)
if not dataset_path.is_file():
    raise FileNotFoundError(
        f"Dataset not found at {dataset_path}. "
        "Run prepare_dataset.py first or update DATASET_FILE."
    )
dataset = load_dataset("json", data_files=str(dataset_path), split="train")

# 4. Training Configuration
training_args = SFTConfig(
    per_device_train_batch_size=4,  # Adjust based on VRAM (Try 4 or 8 for 16GB)
    gradient_accumulation_steps=4,
    warmup_steps=10,
    max_steps=100,  # Start small! 100 steps is often enough for ~2k samples style transfer
    # If you have a large dataset, use num_train_epochs = 1 instead of max_steps
    learning_rate=2e-4,  # Standard LoRA learning rate
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10,
    output_dir=OUTPUT_DIR,
    optim="adamw_8bit",  # Saves VRAM
    seed=3407,
    # SFT-specific knobs
    dataset_text_field="text",  # Pointing to the column in your JSONL
    dataset_num_proc=2,
    packing=False,  # We don't need packing for FIM usually, but can turn True for speed
    max_length=MAX_SEQ_LENGTH,
)
trainer = SFTTrainer(
    model=model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=dataset,  # type: ignore[arg-type]
)


# 5. Train
print("--- Starting Training ---")
trainer_stats = trainer.train()

# 6. Save & Export to GGUF (For llama.cpp)
print("--- Saving Model ---")
model.save_pretrained(OUTPUT_DIR)  # Local LoRA adapters

# EXPORT TO GGUF
# This will merge the LoRA adapters into the base model and convert to GGUF
# We use q8_0 for the best speed/quality balance in your engine.
print("--- Converting to GGUF (Q8_0) ---")
model.save_pretrained_gguf(OUTPUT_DIR, tokenizer, quantization_method="q8_0")

print(
    f"Done! Your model is located in: {OUTPUT_DIR}/{MODEL_NAME.split('/')[-1]}.q8_0.gguf"
)
