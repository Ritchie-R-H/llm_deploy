// === 配置：确保与 PowerShell 一致 ===
const API_CHAT_URL   = "/api/chat_rag_raw"; // 和你保存 result.json 的接口一致
const API_CLEAR_URL  = "/api/clear";
const SESSION_ID     = "s1";                // 和 PowerShell 一致
const USE_RAG        = true;                // 走 RAG 原始 JSON 接口

// 选择器
const chatBox   = document.getElementById("chat-box");
const inputEl   = document.getElementById("user-input");
const sendBtn   = document.getElementById("send-btn");
const clearBtn  = document.getElementById("clear-btn");

// 工具：加一条气泡
function appendMsg(role, text) {
  const row = document.createElement("div");
  row.className = `row ${role === "user" ? "user" : "bot"}`;
  const bubble = document.createElement("div");
  bubble.className = "msg";
  bubble.textContent = text;
  row.appendChild(bubble);
  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;
}

// 工具：POST JSON
async function postJSON(url, payload) {
  // 为了避免某些代理/缓存，附带一个时间戳
  const finalUrl = `${url}?_=${Date.now()}`;
  const resp = await fetch(finalUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${text}`);
  }
  // 这个接口返回 application/json（UTF-8），直接解析即可
  return resp.json();
}

// 发送按钮
sendBtn.addEventListener("click", async () => {
  const q = (inputEl.value || "").trim();
  if (!q) return;

  appendMsg("user", q);
  inputEl.value = "";
  sendBtn.disabled = true;

  try {
    // 和 PowerShell 完全一致的 payload
    const body = {
      query: q,
      session_id: SESSION_ID
    };

    // 这里走 /api/chat_rag_raw，返回的结构是 { answer, sources, conversation? }
    const data = await postJSON(API_CHAT_URL, body);

    // 取 answer 展示
    const answer = (data && data.answer) ? data.answer : "[无内容]";
    appendMsg("bot", answer);

    // 调试：把返回的 sources / conversation 打到控制台
    console.log("[chat_rag_raw] response:", data);

  } catch (err) {
    console.error(err);
    appendMsg("bot", `出错了：${err.message || err}`);
  } finally {
    sendBtn.disabled = false;
  }
});

// 回车发送
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

// 清空按钮
clearBtn.addEventListener("click", async () => {
  try {
    const data = await postJSON(API_CLEAR_URL, { session_id: SESSION_ID });
    console.log("[clear] response:", data);
    // UI 清空
    chatBox.innerHTML = "";
    appendMsg("bot", "已清空当前会话。");
  } catch (err) {
    console.error(err);
    appendMsg("bot", `清空失败：${err.message || err}`);
  }
});

// 初次进入，给个欢迎语
appendMsg("bot", "你好！我在，随时提问～（当前会话ID：" + SESSION_ID + "）");
