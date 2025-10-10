# api/chain_mixed.py
from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import os

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)

# -------------------------
# 路径与模型
# -------------------------
KNOWLEDGE_DIR = "/app/knowledge"     # 挂载的语料目录
STORAGE_DIR   = "/app/li_storage"    # LlamaIndex 持久化目录
OPENAI_MODEL  = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo-0125")

# -------------------------
# 检索器：若有落地索引就加载，否则构建
# -------------------------
def _load_retriever(k: int = 3):
    if os.path.exists(STORAGE_DIR) and os.path.isdir(STORAGE_DIR):
        storage = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
        index = load_index_from_storage(storage)
    else:
        docs = SimpleDirectoryReader(KNOWLEDGE_DIR).load_data()
        index = VectorStoreIndex.from_documents(docs)
        index.storage_context.persist(STORAGE_DIR)
    return index.as_retriever(similarity_top_k=k)

# -------------------------
# 将检索结果拼成上下文块
# -------------------------
def _build_context_text(nodes: List[Any]) -> Tuple[str, List[Dict[str, Any]]]:
    pieces = []
    sources = []
    for i, n in enumerate(nodes, 1):
        meta = n.node.metadata or {}
        page = meta.get("page_label") or meta.get("page_label_new") or meta.get("page") or ""
        src  = meta.get("file_name") or meta.get("source") or "unknown"
        snippet = (n.node.get_content() or "").strip()
        pieces.append(f"[{i}] Source: {src} (page {page})\n{snippet}\n")
        sources.append({"id": i, "source": src, "page": str(page), "snippet": snippet[:800]})
    return "\n".join(pieces), sources

# -------------------------
# 把 FastAPI 那边传来的 history（OpenAI messages 结构）
# 转成 LangChain 的 Message 列表（按原样送给模型）
# -------------------------
def _lc_messages_from_history(history_msgs: List[Dict[str, str]]) -> List[Any]:
    lc_msgs: List[Any] = []
    for m in history_msgs:
        role = m.get("role")
        content = m.get("content", "")
        if role == "system":
            lc_msgs.append(SystemMessage(content=content))
        elif role == "assistant":
            lc_msgs.append(AIMessage(content=content))
        else:
            lc_msgs.append(HumanMessage(content=content))
    return lc_msgs

# -------------------------
# 主函数：融合“历史对话 + RAG 检索” 一起推理
# -------------------------
async def mixed_rag_answer(
    query: str,
    *,
    k: int = 3,
    history_msgs: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    history_msgs: 服务器端维护的对话历史（OpenAI messages 格式）
    这里会把它放在 system 之后、当前 user 之前，一起送进模型。
    """
    history_msgs = history_msgs or []

    # 1) 检索
    retriever = _load_retriever(k=k)
    nodes = retriever.retrieve(query)
    ctx_text, sources = _build_context_text(nodes)

    # 2) 系统提示（明确优先遵循对话历史；若用户说“我叫X”要记住并复述）
    system_prompt = (
        "扮演一名中国的法律考试助手，根据用户的问题给出恰当的答案，在必要的时候给出参考法条。"
    )

    # 3) 把历史对话放进来（LangChain Message）
    lc_msgs: List[Any] = [SystemMessage(content=system_prompt)]
    lc_msgs.extend(_lc_messages_from_history(history_msgs))

    # 4) 当前用户消息：把检索上下文和真实问题拼在一个 user 消息里
    user_content = (
        f"以下是检索到的参考材料（可能有噪声）：\n{ctx_text}\n\n"
        f"请回答用户问题：{query}\n"
        "要求：若材料里有答案则基于材料作答；"
        "若材料无关，则按常识作答。"
        "请给出详细的推理过程之后再给出答案。"
    )
    lc_msgs.append(HumanMessage(content=user_content))

    # 5) 调用 OpenAI
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.3)
    resp = await llm.ainvoke(lc_msgs)
    answer = resp.content.strip()

    return {"answer": answer, "sources": sources}
