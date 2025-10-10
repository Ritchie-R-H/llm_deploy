# api/memory.py
from __future__ import annotations
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import time

@dataclass
class Message:
    role: str         # "system" | "admin" | "user" | "assistant"
    content: str
    ts: float = field(default_factory=lambda: time.time())

class MemoryStore:
    """
    统一的内存会话存储（RAG 与普通对话共用）。
    - 支持 System/Admin/User/Assistant 四类消息
    - 支持查看 OpenAI 兼容的 messages
    - 支持以 “Admin/User” 行为主的调试视图
    """
    def __init__(self, max_turns: Optional[int] = 50):
        self._store: Dict[str, List[Message]] = {}
        self._max_turns = max_turns

    def _ensure(self, session_id: str) -> List[Message]:
        return self._store.setdefault(session_id, [])

    # ---- 写入 ----
    def add_system(self, session_id: str, content: str) -> None:
        self._ensure(session_id).append(Message("system", content))
        self._maybe_trim(session_id)

    def add_admin(self, session_id: str, content: str) -> None:
        self._ensure(session_id).append(Message("admin", content))
        self._maybe_trim(session_id)

    def add_user(self, session_id: str, content: str) -> None:
        self._ensure(session_id).append(Message("user", content))
        self._maybe_trim(session_id)

    def add_ai(self, session_id: str, content: str) -> None:
        self._ensure(session_id).append(Message("assistant", content))
        self._maybe_trim(session_id)

    # ---- 读出 ----
    def history_as_openai_messages(self, session_id: str) -> List[dict]:
        """
        返回给 LMDeploy/OpenAI 兼容接口的 messages。
        - admin 会转换为 system，便于调试把“指令”显式注入到系统提示里
        """
        msgs = []
        for m in self._ensure(session_id):
            role = m.role
            if role == "admin":
                role = "system"
            msgs.append({"role": role, "content": m.content})
        return msgs

    def history_as_admin_user_lines(self, session_id: str) -> List[str]:
        """
        调试视图：按 “System/Admin/User/Assistant” 前缀打印每行。
        """
        lines = []
        for m in self._ensure(session_id):
            prefix = m.role.capitalize()
            lines.append(f"{prefix}: {m.content}")
        return lines

    def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)

    def _maybe_trim(self, session_id: str) -> None:
        if not self._max_turns:
            return
        buf = self._ensure(session_id)
        # 一个 turn = user+assistant；这里按消息条数近似截断
        max_msgs = self._max_turns * 2 + 8  # 额外给 system/admin 一些余量
        if len(buf) > max_msgs:
            self._store[session_id] = buf[-max_msgs:]

# 单例
memory_store = MemoryStore(max_turns=50)
