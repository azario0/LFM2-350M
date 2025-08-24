from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# --- Step 1: Log in ---
# Make sure you have already run:
#   huggingface-cli login
# in your terminal with your token

# --- Step 2: Model ID and local path ---
model_id = "LiquidAI/LFM2-350M"
save_directory = "./LFM2-350M-local"

# --- Step 3: Download with progress bar ---
print(f"📥 Downloading model '{model_id}' with progress...")
local_model_path = snapshot_download(repo_id=model_id, local_dir=save_directory)
print(f"✅ Model snapshot saved to: {local_model_path}")

# --- Step 4: Load from local folder ---
print("🔄 Loading model and tokenizer from local folder...")
tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True)
print("🎉 Model and tokenizer loaded successfully!")
