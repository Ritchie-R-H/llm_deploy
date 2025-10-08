from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

base = "Qwen/Qwen2.5-1.5B-Instruct"                            # 你的基座
lora = r"E:\llm_deploy\lora\checkpoint-12533"                   # 你的 LoRA 路径（改成实际）
save_dir = r"E:\llm_deploy\merged_model"                        # 合并后输出目录

os.makedirs(save_dir, exist_ok=True)
tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, lora)
merged = model.merge_and_unload()                               # 关键：把 LoRA 合进来

merged.save_pretrained(save_dir, safe_serialization=True)
tok.save_pretrained(save_dir)
print("✅ merged model saved to:", save_dir)
