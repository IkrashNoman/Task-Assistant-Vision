import base64
import json
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from groq import Groq
from ultralytics import YOLO

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

load_dotenv(Path(__file__).with_name(".env"))

app = Flask(__name__, static_folder="static")
WEIGHTS = "yolov8s.pt"
CONF = 0.25
PLAN_COOLDOWN = 4.0
PREFERRED = ["openai/gpt-oss-20b", "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "allam-2-7b"]
SKIP_WORDS = ("whisper", "guard", "embed", "tts", "orpheus", "vision", "prompt")

detector = YOLO(WEIGHTS)
api_key = os.getenv("GROQ_API_KEY", "").strip()
groq = Groq(api_key=api_key) if api_key else None
print("Groq key loaded:", bool(api_key))

lock = threading.Lock()
plan = {"task": None, "labels": (), "actions": {}, "query": None, "busy": False, "last": 0.0}
dead_models = set()


def find_models():
    if groq is None:
        return []
    try:
        available = [m.id for m in groq.models.list().data]
    except Exception as e:
        print("Could not list models:", e)
        return PREFERRED
    chat = [m for m in available if not any(w in m for w in SKIP_WORDS)]
    ordered = [m for m in PREFERRED if m in chat] + [m for m in chat if m not in PREFERRED]
    forced = os.getenv("GROQ_MODEL", "").strip()
    if forced:
        ordered = [forced] + [m for m in ordered if m != forced]
    print("Model order:", ordered)
    return ordered


MODELS = find_models()


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else json.loads(text)


def call_model(model, prompt, strict=False):
    msg = prompt + ("\nOutput only a valid JSON object." if strict else "")
    resp = groq.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": msg}],
        temperature=0.2,
        max_tokens=300,
    )
    return extract_json(resp.choices[0].message.content or "")


def ask_groq(prompt):
    last_error = None
    for model in MODELS:
        if model in dead_models:
            continue
        for strict in (False, True):
            try:
                data = call_model(model, prompt, strict)
                print("Answered by model:", model)
                return data
            except Exception as e:
                last_error = e
                if "model_not_found" in str(e) or "404" in str(e):
                    dead_models.add(model)
                    print(f"Model {model} unavailable, skipping it from now on.")
                    break
                if "json_validate_failed" in str(e) or isinstance(e, json.JSONDecodeError):
                    continue
                break
    raise last_error or RuntimeError("No Groq models are working for this key.")


def plan_job(task, labels):
    """Background: decide which visible objects help and what to do with them."""
    words = [w.strip(".,!?").lower() for w in task.split() if len(w) > 2]
    hits = [l for l in labels if any(w in l or l in w for w in words)]
    actions = {h: f"SEARCH {task[:22]}" for h in hits}
    query = task
    if MODELS:
        prompt = (
            f'The user wants to: "{task}"\n'
            f"Objects visible in the camera: {', '.join(labels)}\n"
            "Pick only the visible objects that help with this task. For each one, give a very short "
            "action (max 5 words) telling the user what to do with it.\n"
            'Reply with JSON only: {"actions": {"object name": "short action"}, '
            '"query": "a web search query that finds how to do this task"}'
        )
        try:
            data = ask_groq(prompt)
            lab = set(labels)
            actions = {k.lower(): v for k, v in data.get("actions", {}).items() if k.lower() in lab}
            query = data.get("query") or task
        except Exception as e:
            print("Groq fallback to keywords:", str(e)[:120])
    with lock:
        plan.update(task=task, labels=labels, actions=actions, query=query, busy=False)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/detect")
def detect():
    body = request.get_json(force=True)
    task = (body.get("task") or "").strip()
    raw = base64.b64decode(body["image"].split(",", 1)[-1])
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(boxes=[], query=task, error="bad image"), 400

    res = detector(frame, conf=CONF, verbose=False)[0]
    boxes = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "name": detector.names[int(b.cls)]})
    labels = tuple(sorted({b["name"] for b in boxes}))

    with lock:
        needs_plan = (
            bool(task and labels)
            and not plan["busy"]
            and (plan["task"] != task or plan["labels"] != labels)
            and time.time() - plan["last"] > PLAN_COOLDOWN
        )
        if needs_plan:
            plan.update(busy=True, last=time.time())
    if needs_plan:
        threading.Thread(target=plan_job, args=(task, labels), daemon=True).start()

    with lock:
        current = plan["task"] == task
        actions = plan["actions"] if current else {}
        query = plan["query"] if current and plan["query"] else task
    for b in boxes:
        b["action"] = actions.get(b["name"])
    return jsonify(boxes=boxes, query=query)


@app.post("/search")
def search():
    query = (request.get_json(force=True).get("query") or "").strip()
    if not query:
        return jsonify(results=[])
    if DDGS is None:
        return jsonify(results=[], error="run: pip install ddgs")
    try:
        hits = DDGS().text(query, max_results=5)
        results = [{"title": h.get("title", ""), "url": h.get("href", ""), "body": h.get("body", "")} for h in hits]
        return jsonify(results=results)
    except Exception as e:
        return jsonify(results=[], error=str(e)[:120])


SYSTEM_PROMPT = """You are Glasses, an AI assistant the user wears on their face. Your camera sees what the user sees, and you hear them through a microphone.
You help with ordinary requests: answering questions, explaining things, writing assignments, essays, emails, plans, code, and homework. Do not refuse ordinary requests.
You receive two extra facts with each message: the user's current task, and the objects the camera sees right now. Use them. If the user asks what is in front of them or what something is, answer from the visible objects list. If the list is empty, say the camera does not see anything clearly yet.
Keep conversational replies to 2 to 4 sentences. If the user asks you to write or draft something, write the full text. Plain text only, no markdown."""


def chat_reply(history, task, objects):
    if groq is None:
        return "My Groq key is not set, so I can only run commands."
    scene = f"Current task: {task or 'none set'}. Objects the camera sees: {', '.join(objects) or 'nothing clear'}."
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + scene}] + history
    for model in MODELS:
        if model in dead_models:
            continue
        try:
            resp = groq.chat.completions.create(
                model=model, messages=messages, temperature=0.6, max_tokens=700,
            )
            return (resp.choices[0].message.content or "").strip() or "Sorry, could you say that again?"
        except Exception as e:
            if "model_not_found" in str(e) or "404" in str(e):
                dead_models.add(model)
            print("Chat model failed:", model, str(e)[:160])
    return "Sorry, I could not reach my brain right now. Check the terminal for the error."


@app.post("/chat")
def chat():
    body = request.get_json(force=True)
    history = body.get("history") or []
    clean = [
        {"role": m["role"], "content": str(m["content"])[:2000]}
        for m in history[-20:] if m.get("role") in ("user", "assistant")
    ]
    objects = [str(o)[:40] for o in (body.get("objects") or [])][:20]
    task = str(body.get("task") or "")[:300]
    return jsonify(reply=chat_reply(clean, task, objects))

@app.post("/convert")
def convert():
    import subprocess
    import tempfile
    upload = request.files.get("video")
    if upload is None:
        return "no video", 400
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.webm")
        dst = os.path.join(tmp, "out.mp4")
        upload.save(src)
        cmd = ["ffmpeg", "-y", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", dst]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return proc.stderr[-300:], 500
        with open(dst, "rb") as f:
            data = f.read()
    return app.response_class(data, mimetype="video/mp4")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)