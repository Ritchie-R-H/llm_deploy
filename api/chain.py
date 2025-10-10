# api/chain.py
from typing import Dict, List, Tuple
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage, BaseMessage


class ChatMemoryStore:
    """为每个 session_id 管理独立的记忆。"""
    def __init__(self):
        self.sessions: Dict[str, ConversationBufferMemory] = {}

    def _get_or_create(self, session_id: str) -> ConversationBufferMemory:
        if session_id not in self.sessions:
            # return_messages=True 使我们可以拿到结构化的历史消息
            self.sessions[session_id] = ConversationBufferMemory(
                memory_key="history", input_key="input", return_messages=True
            )
        return self.sessions[session_id]

    def add_user(self, session_id: str, content: str) -> None:
        mem = self._get_or_create(session_id)
        mem.chat_memory.add_message(HumanMessage(content=content))

    def add_ai(self, session_id: str, content: str) -> None:
        mem = self._get_or_create(session_id)
        mem.chat_memory.add_message(AIMessage(content=content))

    def clear(self, session_id: str) -> None:
        if session_id in self.sessions:
            self.sessions[session_id].clear()

    def history_messages(self, session_id: str) -> List[BaseMessage]:
        return self._get_or_create(session_id).chat_memory.messages

    def history_as_admin_user_lines(self, session_id: str) -> List[str]:
        """以 Admin/User 文本行返回全部上下文，便于验证记忆。"""
        lines: List[str] = []
        for m in self.history_messages(session_id):
            if isinstance(m, HumanMessage):
                lines.append(f"User: {m.content}")
            elif isinstance(m, AIMessage):
                lines.append(f"Admin: {m.content}")
        return lines

    def history_as_openai_messages(self, session_id: str) -> List[dict]:
        """转为 OpenAI/LMDeploy chat.completions 的 messages 格式。"""
        msgs = []
        for m in self.history_messages(session_id):
            if isinstance(m, HumanMessage):
                msgs.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                msgs.append({"role": "assistant", "content": m.content})
        return msgs
