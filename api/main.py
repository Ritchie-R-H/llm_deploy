# import torch
# from transformers import (
#     AutoModelForCausalLM, 
#     AutoTokenizer
# )
# from peft import PeftModel, PeftConfig
# import os

# os.environ['HF_HOME'] = os.path.join(os.getcwd(), '.cache')

# def load_fine_tuned_model(peft_model_path=None, base_model_name="Qwen/Qwen2.5-1.5B-Instruct"):
#     """
#     从checkpoint加载微调后的模型，如果peft_model_path为None则加载原始模型
#     """
#     # 加载基础模型
#     print(f"Loading base model: {base_model_name}")
#     model = AutoModelForCausalLM.from_pretrained(
#         base_model_name, 
#         cache_dir="./.cache",
#         torch_dtype=torch.float16,
#         device_map="auto"
#     )
    
#     # 如果提供了peft_model_path，则加载LoRA适配器
#     if peft_model_path is not None:
#         print(f"Loading LoRA adapter from: {peft_model_path}")
#         model = PeftModel.from_pretrained(model, peft_model_path)
#     else:
#         print("No LoRA adapter provided, using base model only")
    
#     # 加载tokenizer
#     tokenizer = AutoTokenizer.from_pretrained(base_model_name, cache_dir="./.cache")
    
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
    
#     return model, tokenizer

# def format_prompt(system_message, user_input):
#     """
#     格式化输入提示，与训练时的格式一致
#     """
#     prompt = f"### System: {system_message} \n\n ### Instruction: 这是你要回答的问题: {user_input} \n\n \
#     ### Response:"
#     return prompt

# def generate_response(model, tokenizer, prompt, max_length=512, temperature=0.5, top_p=0.9):
#     """
#     生成模型回复
#     """
#     # 编码输入
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    
#     # 将输入移动到模型所在的设备
#     inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
#     # 生成回复
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_length=max_length,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.pad_token_id,
#             eos_token_id=tokenizer.eos_token_id,
#             repetition_penalty=1.1
#         )
    
#     # 解码回复
#     response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # 提取生成的回复部分（去掉原始prompt）
#     generated_text = response[len(prompt):].strip()
    
#     return generated_text, response


# peft_model_path = "lora/checkpoint-12533"  # 修改为你的checkpoint路径
# base_model_name = "Qwen/Qwen2.5-1.5B-Instruct"  # 基础模型名称

# print("正在加载模型...")
# model, tokenizer = load_fine_tuned_model(peft_model_path, base_model_name)
# print("模型加载完成!")

# text_input = "关于法条关系，下列选项是正确的(不考虑数额)? 即使认为盗窃与诈骗是对立关系，一行为针对同一具体对象(同一具体结果)也完全可能同时触犯盗窃罪与诈骗罪"

# # 系统提示（与训练时一致）
# system_message = "扮演一名中国的法律考试助手，根据用户的问题给出恰当的答案，在必要的时候给出参考法条。"

# user_input = "以下说法是否正确: "

# user_input += f"{text_input}"

# user_input += "请给出详细的推理过程之后再给出答案。"

# prompt = format_prompt(system_message, user_input)

# response, origin_response = generate_response(model, tokenizer, prompt)
# print(f"\n助手回答: {response}")


import os, httpx
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List

LMDEPLOY_BASE = os.getenv("LMDEPLOY_BASE", "http://llm:8000/v1")
LMDEPLOY_MODEL = os.getenv("LMDEPLOY_MODEL", "mylora")  # 走 LoRA 版本
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
TEMP = float(os.getenv("TEMP", "0.5"))
TOP_P = float(os.getenv("TOP_P", "0.9"))

app = FastAPI(title="Simple Chatbot API")

def format_prompt(system_message: str, user_input: str) -> str:
    # 可按你训练时的格式再调整
    return (
        f"### System: {system_message}\n\n"
        f"### Instruction: 这是你要回答的问题: {user_input}\n\n"
        f"### Response:"
    )

class ChatIn(BaseModel):
    query: str
    system: Optional[str] = "你是一名严谨的中文法律学习助手，回答要准确、简洁，如信息不足请说明。"
    history: Optional[List[dict]] = None  # OpenAI 样式 [{"role":"user","content":"..."}]

@app.post("/api/chat")
async def chat(body: ChatIn):
    prompt = format_prompt(body.system, body.query)
    messages = [{"role": "user", "content": prompt}]
    if body.history:
        messages = body.history + messages

    async with httpx.AsyncClient(timeout=600) as client:
        r = await client.post(
            f"{LMDEPLOY_BASE}/chat/completions",
            json={
                "model": LMDEPLOY_MODEL,
                "messages": messages,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMP,
                "top_p": TOP_P,
                "stream": False
            }
        )
        r.raise_for_status()
        data = r.json()
    return {"answer": data["choices"][0]["message"]["content"]}
