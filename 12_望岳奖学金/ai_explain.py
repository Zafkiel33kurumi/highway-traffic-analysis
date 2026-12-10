# -*- coding: utf-8 -*-
"""AI 划词解释服务：本地静态页 + /api/explain（解释）+ /api/ask（追问）。

启动：python3 ai_explain.py  → 浏览器打开 http://127.0.0.1:8772
Key 优先用请求里带的，其次读 ~/.config/wangyue/ai_config.json（或 WY_AI_CONFIG）。
"""
import json
import os
import urllib.error
import urllib.request

from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
PAGE = "项目汇报_AI划词版.html"
CONFIG = os.environ.get("WY_AI_CONFIG") or os.path.expanduser("~/.config/wangyue/ai_config.json")
KB = os.path.join(BASE, "项目知识库.md")
API = "https://api.deepseek.com/chat/completions"

SYSTEM = (
    "你是给高中生讲技术报告的老师。用中文、口语化、简短地回答。"
    "解释词句时：先用一句话说它是什么，再结合所在段落说它在这里具体指什么，必要时给一个生活化类比。"
    "回答追问时：紧扣原文与已给出的解释，不编造原文没有的数据或结论；不确定就直说。"
    "不要超过 200 字，不要用 Markdown。"
)

app = Flask(__name__, static_folder=None)


def load_kb():
    try:
        with open(KB, encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def system_prompt():
    kb = load_kb()
    if kb:
        return SYSTEM + "\n\n以下为项目背景知识（回答优先依据它；与报告原文冲突时以它为准；它没有的不要编）：\n" + kb[:9000]
    return SYSTEM


def load_config():
    try:
        with open(CONFIG, encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def call_llm(messages, key):
    cfg = load_config()
    key = key or str(cfg.get("apiKey") or "").strip()
    model = str(cfg.get("model") or "deepseek-chat")
    if not key:
        return False, "needKey", None
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 500,
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = (body.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
        if not text:
            return False, "模型没有返回内容", None
        return True, text, None
    except urllib.error.HTTPError as e:
        return False, f"接口返回 {e.code}：{e.read().decode('utf-8', 'ignore')[:200]}", None
    except Exception as e:  # noqa: BLE001
        return False, f"请求失败：{e}", None


@app.get("/")
def index():
    return send_from_directory(BASE, PAGE)


@app.get("/<path:name>")
def static_files(name):
    return send_from_directory(BASE, name)


@app.get("/api/health")
def health():
    return jsonify(ok=True, kb_chars=len(load_kb()), page=PAGE)


@app.post("/api/explain")
def explain():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or "").strip()[:200]
    context = str(data.get("context") or "").strip()[:900]
    if not text:
        return jsonify(ok=False, error="没有选中文字")
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"选中的内容：{text}\n\n所在段落：{context or '（无）'}\n\n请解释。"},
    ]
    ok, text_or_err, _ = call_llm(messages, str(data.get("key") or "").strip())
    if ok:
        return jsonify(ok=True, explanation=text_or_err)
    if text_or_err == "needKey":
        return jsonify(ok=False, needKey=True, error="还没有配置 API Key")
    return jsonify(ok=False, error=text_or_err)


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or "").strip()[:200]
    context = str(data.get("context") or "").strip()[:900]
    explanation = str(data.get("explanation") or "").strip()[:800]
    question = str(data.get("question") or "").strip()[:300]
    history = data.get("history") or []
    if not question:
        return jsonify(ok=False, error="没有输入问题")
    if not text:
        return jsonify(ok=False, error="缺少选中的内容")

    messages = [{"role": "system", "content": system_prompt()}]
    messages.append({
        "role": "user",
        "content": f"选中的内容：{text}\n\n所在段落：{context or '（无）'}\n\n请解释。",
    })
    if explanation:
        messages.append({"role": "assistant", "content": explanation})
    for item in history[-6:]:
        q = str((item or {}).get("q") or "").strip()
        a = str((item or {}).get("a") or "").strip()
        if q:
            messages.append({"role": "user", "content": q})
        if a:
            messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})

    ok, text_or_err, _ = call_llm(messages, str(data.get("key") or "").strip())
    if ok:
        return jsonify(ok=True, answer=text_or_err)
    if text_or_err == "needKey":
        return jsonify(ok=False, needKey=True, error="还没有配置 API Key")
    return jsonify(ok=False, error=text_or_err)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8772, debug=False)
