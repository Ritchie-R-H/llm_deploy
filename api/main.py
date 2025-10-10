# api/main.py
from __future__ import annotations
import os, json, time
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import httpx

from memory import memory_store
from chain_mixed import mixed_rag_answer
from chain import ChatMemoryStore

LMDEPLOY_BASE  = os.getenv("LMDEPLOY_BASE", "http://llm:8000/v1")
LMDEPLOY_MODEL = os.getenv("LMDEPLOY_MODEL", "/models/merged_model")
TEMP = float(os.getenv("TEMP", "0.5"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))

app = FastAPI()
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
memory_store = ChatMemoryStore()

# 页面
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "v": int(time.time())}
    )

# 普通对话
@app.post("/api/chat")
async def chat(request: Request):
    payload = await request.json()
    query: str = payload.get("query", "").strip()
    session_id: str = payload.get("session_id", "default")

    if not query:
        return {"answer": "", "conversation": memory_store.history_as_admin_user_lines(session_id)}

    memory_store.add_user(session_id, query)
    messages = memory_store.history_as_openai_messages(session_id)

    body = {
        "model": LMDEPLOY_MODEL,
        "messages": messages,
        "temperature": TEMP,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{LMDEPLOY_BASE}/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()

    try:
        answer = data["choices"][0]["message"]["content"]
    except Exception:
        answer = json.dumps(data, ensure_ascii=False)

    memory_store.add_ai(session_id, answer)
    return {"answer": answer, "conversation": memory_store.history_as_admin_user_lines(session_id)}

# RAG（如果你用得到）
@app.post("/api/chat_rag")
async def chat_rag(request: Request):
    body = await request.json()
    query = body.get("query", "").strip()
    session_id = body.get("session_id", "default")
    k = int(body.get("k", 4))

    if not query:
        return {"answer": "", "sources": [], "conversation": memory_store.history_as_admin_user_lines(session_id)}

    memory_store.add_user(session_id, query)
    history_msgs = memory_store.history_as_openai_messages(session_id)
    result = await mixed_rag_answer(query, k=k, history_msgs=history_msgs)
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    memory_store.add_ai(session_id, answer)

    return {
        "answer": answer,
        "sources": sources,
        "conversation": memory_store.history_as_admin_user_lines(session_id)
    }

# —— RAG（原始 JSON，适合调试 / 保存 result.json）——
@app.post("/api/chat_rag_raw")
async def chat_rag_raw(request: Request):
    payload = await request.json()
    query: str = payload.get("query", "").strip()
    session_id: str = payload.get("session_id", "default")
    k: int = int(payload.get("k", 3))

    if query:
        memory_store.add_user(session_id, query)

    history_msgs = memory_store.history_as_openai_messages(session_id)
    result = await mixed_rag_answer(query, k=k, history_msgs=history_msgs)
    answer = result["answer"]
    memory_store.add_ai(session_id, answer)

    admin_lines = memory_store.history_as_admin_user_lines(session_id)
    obj = {
        "answer": answer,
        "sources": result.get("sources", []),
        "conversation": admin_lines,
    }

    # 关键：漂亮打印 + UTF-8
    pretty = json.dumps(obj, ensure_ascii=False, indent=2)
    return Response(content=pretty, media_type="application/json; charset=utf-8")

# —— 清空记忆 ——（前端按钮与 PowerShell 都用它）
@app.post("/api/clear")
async def api_clear(request: Request):
    payload = await request.json()
    session_id: str = payload.get("session_id", "default")
    memory_store.clear(session_id)
    return {"ok": True, "session_id": session_id}

@app.get("/api/history")
async def get_history(session_id: str = "default"):
    return {"session_id": session_id, "conversation": memory_store.history_as_admin_user_lines(session_id)}
