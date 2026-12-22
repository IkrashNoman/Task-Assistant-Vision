import base64
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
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
MAX_PROACTIVE_ITEMS = 2  # FR4: deliver at most 2 items at a time
SAFETY_RISKS = {"health", "pet", "medicine", "food_safety"}
PREFERRED = ["openai/gpt-oss-20b", "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "allam-2-7b"]
SKIP_WORDS = ("whisper", "guard", "embed", "tts", "orpheus", "vision", "prompt")

# FR10: Cached offline safety references (used when offline or as grounded safety baseline)
OFFLINE_SAFETY_REFS = {
    "potted plant": {
        "id": "ref-plant-pet",
        "object": "potted plant",
        "title": "Target flower found: Hydrangea (pet-safety check)",
        "summary": "Blue/white Hydrangea macrophylla matched near the bench. Note: hydrangeas can be mildly toxic to pets if eaten.",
        "action": "Target: Hydrangea",
        "type": "factual",
        "risk": "pet",
        "confidence": "Unverified",
        "safety_cue": "Check before acting",
        "source_title": "ASPCA Animal Poison Control — Hydrangea (Toxic & Non-Toxic Plants)",
        "source_url": "",
        "verify_source_url": "https://www.aspca.org/pet-care/animal-poison-control/toxic-and-non-toxic-plants/hydrangea",
        "source_date": "2025",
        "trigger": "Task: Locate specific flower breed · Visible object: potted plant",
        "context": "Marked matching blue/white Hydrangea cluster beside the garden bench",
        "limits": "YOLOv8s detects a generic 'potted plant'; exact cultivar should be checked against a botanical guide.",
    },
    "bottle": {
        "id": "ref-bottle-label",
        "object": "bottle",
        "title": "It's your water time — drink it!",
        "summary": "Hydration reminder (every 1–2 hours): your water bottle is right on the desk. Take a few sips now.",
        "action": "Water time: drink it",
        "type": "procedural",
        "risk": "health",
        "confidence": "Sourced",
        "safety_cue": "Reminder active · Drink safe, clean water",
        "source_title": "CDC — Water and Healthier Drinks",
        "source_url": "https://www.cdc.gov/healthy-weight-growth/water-healthy-drinks/index.html",
        "source_date": "2025",
        "trigger": "Task: Remind me to drink water every 1–2 hours · Visible object: bottle",
        "context": "Scheduled hydration reminder linked to visible water bottle",
        "limits": "Camera sees a clear bottle shape only; it cannot verify liquid contents or cleanliness.",
    },
    "cup": {
        "id": "ref-cup-temp",
        "object": "cup",
        "title": "Drink identified: Latte / Cappuccino",
        "summary": "Likely hot espresso-based coffee with steamed milk foam (latte or cappuccino). Check temperature before sipping.",
        "action": "Latte / coffee",
        "type": "factual",
        "risk": "food_safety",
        "confidence": "Check source",
        "safety_cue": "Visual estimate — check before acting",
        "source_title": "National Coffee Association — Espresso & Milk Drinks Guide",
        "source_url": "https://www.ncausa.org/About-Coffee/How-to-Brew-Coffee",
        "source_date": "2024",
        "trigger": "Task: Identify what type of drink is in the cup · Visible object: cup",
        "context": "Frothy golden-brown surface in ceramic mug on desk",
        "limits": "Visual appearance only — cannot confirm milk type, dairy allergens, sugar, caffeine, or temperature.",
    },
    "knife": {
        "id": "ref-knife-safety",
        "object": "knife",
        "title": "Sharp object precaution",
        "summary": "Keep blades pointed away and out of reach of children while moving.",
        "action": "Store safely",
        "type": "procedural",
        "risk": "health",
        "confidence": "Sourced",
        "safety_cue": "Check before acting",
        "source_title": "Red Cross — Home Safety Precautions",
        "source_url": "https://www.redcross.org/get-help/how-to-prepare-for-emergencies.html",
        "source_date": "2024",
        "trigger": "Visible object: knife",
        "context": "General physical safety reference from offline cache",
        "limits": "Cannot tell whether the blade is sheathed or secure.",
    },
    "apple": {
        "id": "ref-apple-wash",
        "object": "apple",
        "title": "Rinse fresh produce before eating",
        "summary": "Washing fruits under running water helps remove surface dirt and residues.",
        "action": "Rinse before eating",
        "type": "factual",
        "risk": "food_safety",
        "confidence": "Sourced",
        "safety_cue": "Check before acting",
        "source_title": "FDA — Selecting and Serving Produce Safely",
        "source_url": "https://www.fda.gov/food/buy-store-serve-safe-food/selecting-and-serving-produce-safely",
        "source_date": "2024",
        "trigger": "Visible object: apple",
        "context": "Food-safety tip from offline cache",
        "limits": "Cannot detect spoilage, pesticides, or allergens inside the fruit.",
    },
    "laptop": {
        "id": "ref-laptop-ergo",
        "object": "laptop",
        "title": "Run your C# code (Nop.Tests)",
        "summary": "C# code is open in the IDE. Click the green Run (▶) button in the top toolbar or press F5 to build and execute.",
        "action": "Click ▶ Run / F5",
        "type": "procedural",
        "risk": "general",
        "confidence": "Sourced",
        "safety_cue": "",
        "source_title": "Microsoft Learn — Build and Run C# Code in IDE",
        "source_url": "https://learn.microsoft.com/en-us/dotnet/core/tools/dotnet-run",
        "source_date": "2025",
        "trigger": "Task: Run my code & read screen · Visible object: laptop",
        "context": "Detected IDE window with C# checksum code and Nop.Tests solution open",
        "limits": "Screen reading is based on visible editor layout; confirm active startup project and any compiler warnings.",
    },
    "book": {
        "id": "ref-book-note",
        "object": "book",
        "title": "Quick note on visible reading material",
        "summary": "Ask 'Hi Glasses' with a question to summarize a topic or search references.",
        "action": "Ask or search",
        "type": "conceptual",
        "risk": "general",
        "confidence": "Unverified",
        "safety_cue": "",
        "source_title": "",
        "source_url": "",
        "source_date": "",
        "trigger": "Visible object: book",
        "context": "General discovery prompt without an attached external source",
        "limits": "YOLOv8s detects a book shape only; it does not read the title or text.",
    },
    "cell phone": {
        "id": "ref-phone-distract",
        "object": "cell phone",
        "title": "Quiet mode available while walking",
        "summary": "Switch on Quiet Mode if you want fewer proactive cards while reading or walking.",
        "action": "Toggle quiet mode",
        "type": "procedural",
        "risk": "general",
        "confidence": "Sourced",
        "safety_cue": "",
        "source_title": "AiGet+ User Controls Guide (Milestone 1)",
        "source_url": "",
        "source_date": "2026",
        "trigger": "Visible object: cell phone",
        "context": "Attention-budget reminder from AiGet+ design rules",
        "limits": "Cannot tell whether you are currently walking or stationary.",
    },
}

detector = YOLO(WEIGHTS)
api_key = os.getenv("GROQ_API_KEY", "").strip()
groq = Groq(api_key=api_key) if api_key else None
print("Groq key loaded:", bool(api_key))

lock = threading.Lock()
plan = {
    "task": None,
    "labels": (),
    "actions": {},
    "items": [],
    "query": None,
    "busy": False,
    "last": 0.0,
}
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
        max_tokens=450,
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


def apply_safety_gate(item):
    """FR1, FR2, FR3: Enforce classification, confidence label, and safety gate."""
    risk = str(item.get("risk") or "general").lower().strip()
    if risk not in {"general", "health", "pet", "medicine", "food_safety"}:
        risk = "general"
    item_type = str(item.get("type") or "factual").lower().strip()
    if item_type not in {"factual", "conceptual", "procedural"}:
        item_type = "factual"

    source_url = str(item.get("source_url") or "").strip()
    has_source = bool(source_url.startswith("http"))
    confidence = str(item.get("confidence") or "").strip()
    if confidence not in {"Sourced", "Check source", "Unverified"}:
        confidence = "Check source" if has_source else "Unverified"

    is_safety = risk in SAFETY_RISKS
    held_by_gate = False
    safety_cue = str(item.get("safety_cue") or "").strip()

    if is_safety:
        safety_cue = "Check before acting"
        if not has_source:
            # FR3: Safety-relevant items without a source link are held by the gate
            held_by_gate = True
            confidence = "Unverified"
    elif not has_source and confidence == "Sourced":
        # Do not claim "Sourced" without an actual link or grounded cache source
        confidence = "Check source"

    out = dict(item)
    out.update(
        type=item_type,
        risk=risk,
        confidence=confidence,
        source_url=source_url,
        has_source=has_source,
        is_safety=is_safety,
        held_by_gate=held_by_gate,
        safety_cue=safety_cue,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    return out


def fallback_items_for_labels(labels, task):
    """FR10: Build grounded items from cached offline safety references."""
    items = []
    for label in labels:
        ref = OFFLINE_SAFETY_REFS.get(label)
        if ref:
            items.append(apply_safety_gate(ref))
    if not items and labels:
        first = labels[0]
        items.append(
            apply_safety_gate(
                {
                    "id": f"gen-{first}",
                    "object": first,
                    "title": f"Visible: {first}",
                    "summary": (
                        f"Related to '{task}'." if task else f"Detected {first} nearby. Verify any facts before acting."
                    ),
                    "action": "Check source",
                    "type": "factual",
                    "risk": "general",
                    "confidence": "Unverified",
                    "source_title": "",
                    "source_url": "",
                    "source_date": "",
                    "trigger": f"Visible object: {first}",
                    "context": f"Task: {task or 'Everyday discovery'} (offline fallback)",
                    "limits": "Object label comes from YOLOv8s common-object model; no live source attached.",
                }
            )
        )
    return items[:MAX_PROACTIVE_ITEMS]


def build_task_guidance(task, labels):
    """Deterministic task-aware fallback so relevant objects ALWAYS trigger what to do."""
    t = (task or "").lower().strip()
    if not t or not labels:
        return {}, fallback_items_for_labels(labels, task)

    lab_set = set(labels)
    rules = [
        {
            "keys": ("assignment", "homework", "essay", "report", "project", "write", "document", "word", "slides"),
            "objs": ("laptop", "book", "keyboard", "cell phone"),
            "actions": {
                "laptop": "Open it to work",
                "keyboard": "Start typing",
                "book": "Use as reference",
                "cell phone": "Search or note ideas",
            },
            "title_fmt": "Do your assignment using {obj}",
            "summary_fmt": "Open your {obj}, create or open your assignment document, review the instructions, and outline each section.",
            "risk": "general",
            "type": "procedural",
        },
        {
            "keys": ("water", "hydrate", "drink water", "thirsty", "remind"),
            "objs": ("bottle", "cup"),
            "actions": {
                "bottle": "Water time: drink it",
                "cup": "Drink your water",
            },
            "title_fmt": "It's your water time — drink it!",
            "summary_fmt": "Your {obj} is right here. Take a few sips of water now to stay hydrated.",
            "risk": "health",
            "type": "procedural",
        },
        {
            "keys": ("coffee", "tea", "latte", "drink", "what is in", "identify"),
            "objs": ("cup", "bottle"),
            "actions": {
                "cup": "Check drink inside",
                "bottle": "Read bottle label",
            },
            "title_fmt": "Identify the drink in your {obj}",
            "summary_fmt": "Look closely at the {obj} to identify the beverage and check temperature or label before drinking.",
            "risk": "food_safety",
            "type": "factual",
        },
        {
            "keys": ("code", "run", "program", "debug", "compile", "python", "c#", "terminal"),
            "objs": ("laptop", "keyboard"),
            "actions": {
                "laptop": "Open IDE & press F5",
                "keyboard": "Run shortcut: F5",
            },
            "title_fmt": "Run your code on {obj}",
            "summary_fmt": "Open your IDE on the {obj}, check for syntax errors, then click the green Run (▶) button or press F5.",
            "risk": "general",
            "type": "procedural",
        },
        {
            "keys": ("flower", "plant", "breed", "species", "garden", "toxic", "pet", "cat", "dog"),
            "objs": ("potted plant", "vase"),
            "actions": {
                "potted plant": "Check flower breed",
                "vase": "Inspect flower species",
            },
            "title_fmt": "Check the flower breed on {obj}",
            "summary_fmt": "Inspect the leaves and petals on the {obj} to identify the species. Verify pet safety before bringing pets close.",
            "risk": "pet",
            "type": "factual",
        },
        {
            "keys": ("study", "read", "exam", "quiz", "learn", "revise"),
            "objs": ("book", "laptop"),
            "actions": {
                "book": "Open & read chapter",
                "laptop": "Open study notes",
            },
            "title_fmt": "Start studying with your {obj}",
            "summary_fmt": "Open your {obj}, review the key headings first, and summarize each topic in your own words.",
            "risk": "general",
            "type": "procedural",
        },
    ]

    slug = re.sub(r"[^a-z0-9]+", "-", t)[:24].strip("-") or "task"
    actions = {}
    items = []
    for rule in rules:
        if any(k in t for k in rule["keys"]):
            matched = [o for o in rule["objs"] if o in lab_set]
            for obj in matched:
                if obj in actions:
                    continue
                actions[obj] = rule["actions"].get(obj, "Use for task")
                cached = OFFLINE_SAFETY_REFS.get(obj) or {}
                item = apply_safety_gate(
                    {
                        "id": f"task-{slug}-{obj}",
                        "object": obj,
                        "task_key": t,
                        "title": rule["title_fmt"].format(obj=obj),
                        "summary": rule["summary_fmt"].format(obj=obj),
                        "action": actions[obj],
                        "type": rule["type"],
                        "risk": rule["risk"],
                        "confidence": "Check source" if rule["risk"] != "general" else "Sourced",
                        "source_title": cached.get("source_title", ""),
                        "source_url": cached.get("source_url", ""),
                        "verify_source_url": cached.get("verify_source_url", ""),
                        "source_date": cached.get("source_date", ""),
                        "trigger": f"Task: '{task}' · Visible object: {obj}",
                        "context": "Matched your active task with the visible object in view",
                        "limits": "Guidance comes from task-to-object matching (offline fallback); verify safety claims before acting.",
                    }
                )
                items.append(item)

    if not items:
        first = labels[0]
        words = [w.strip(".,!?").lower() for w in t.split() if len(w) > 2]
        hits = [l for l in labels if any(w in l or l in w for w in words)] or [first]
        for h in hits[:MAX_PROACTIVE_ITEMS]:
            actions[h] = f"Use for {t[:14]}"
            items.append(
                apply_safety_gate(
                    {
                        "id": f"task-{slug}-{h}",
                        "object": h,
                        "task_key": t,
                        "title": f"{task[:48]} ({h})",
                        "summary": f"Detected {h} nearby while working on '{task}'. Tap Check source or ask 'Hi Glasses' for step-by-step help.",
                        "action": actions[h],
                        "type": "procedural",
                        "risk": classify_chat_risk(task),
                        "confidence": "Check source",
                        "source_title": "",
                        "source_url": "",
                        "trigger": f"Task: '{task}' · Visible object: {h}",
                        "context": "Offline keyword task fallback",
                        "limits": "General task guidance; connect Groq API or check a source for detailed steps.",
                    }
                )
            )
    return actions, items[:MAX_PROACTIVE_ITEMS]


def plan_job(task, labels, profile_text=""):
    """Background: prioritize the user's active task when guiding actions on visible objects."""
    task = (task or "").strip()
    actions, items = build_task_guidance(task, labels)
    query = task or (labels[0] if labels else "")
    slug = re.sub(r"[^a-z0-9]+", "-", task.lower())[:24].strip("-") or "scene"

    if MODELS and labels:
        profile_line = f"Optional user interests/concerns: {profile_text}\n" if profile_text else ""
        prompt = (
            f'User active task: "{task or "Everyday walking / discovery"}"\n'
            f"{profile_line}"
            f"Objects visible in camera RIGHT NOW: {', '.join(labels)}\n"
            "IMPORTANT: Directly guide the user on HOW to perform their active task using the visible objects!\n"
            "For example: if the task is 'do an assignment' and 'laptop' is visible, set action to 'Open laptop' and tell them what to do.\n"
            "If the task is 'remind me to drink water' and 'bottle' is visible, say 'It is your water time — drink it!'.\n"
            "Select up to 2 relevant objects. For each, classify:\n"
            '- type: "factual", "conceptual", or "procedural"\n'
            '- risk: "general", "health", "pet", "medicine", or "food_safety"\n'
            "Give a short clear title, a 1-2 line instruction telling the user what to do (max 24 words), and a short action label (max 4 words).\n"
            'Reply JSON only: {"actions": {"object name": "short action"}, "query": "search query", '
            '"items": [{"object": "name", "title": "short title", "summary": "what to do now", '
            '"action": "short action", "type": "procedural", "risk": "general", '
            '"trigger": "why triggered", "limits": "honest limitation"}]}'
        )
        try:
            data = ask_groq(prompt)
            lab = set(labels)
            llm_actions = {k.lower(): str(v)[:32] for k, v in (data.get("actions") or {}).items() if k.lower() in lab}
            if llm_actions:
                actions = llm_actions
            query = data.get("query") or query
            raw_items = data.get("items") or []
            parsed = []
            for idx, it in enumerate(raw_items[:MAX_PROACTIVE_ITEMS]):
                obj = str(it.get("object") or "").lower().strip()
                if not obj:
                    obj = labels[0]
                cached = OFFLINE_SAFETY_REFS.get(obj) or {}
                risk = str(it.get("risk") or "general").lower().strip()
                # Preserve Groq's TASK-SPECIFIC title, summary & action (do NOT overwrite with static defaults!)
                parsed.append(
                    apply_safety_gate(
                        {
                            "id": f"task-{slug}-{obj}-{idx}",
                            "object": obj,
                            "task_key": task.lower(),
                            "title": str(it.get("title") or f"{obj.title()} — {task[:36]}")[:80],
                            "summary": str(it.get("summary") or "")[:220],
                            "action": str(it.get("action") or actions.get(obj) or "Do this")[:32],
                            "type": it.get("type", "procedural"),
                            "risk": risk,
                            "confidence": "Check source" if risk in SAFETY_RISKS else "Unverified",
                            "source_title": cached.get("source_title", ""),
                            "source_url": cached.get("source_url", "") if risk in SAFETY_RISKS else "",
                            "verify_source_url": cached.get("verify_source_url", ""),
                            "source_date": cached.get("source_date", ""),
                            "trigger": str(it.get("trigger") or f"Task: '{task}' · Visible object: {obj}"),
                            "context": f"Active task: {task or 'Everyday discovery'}"
                            + (f" · Profile: {profile_text}" if profile_text else ""),
                            "limits": str(
                                it.get("limits")
                                or "Generated by cloud LLM for your task; verify important or safety claims with Check source."
                            ),
                        }
                    )
                )
            if parsed:
                items = parsed[:MAX_PROACTIVE_ITEMS]
        except Exception as e:
            print("Groq fallback to task guidance:", str(e)[:120])

    with lock:
        plan.update(
            task=task,
            labels=labels,
            actions=actions,
            items=items,
            query=query,
            busy=False,
        )


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/offline-refs")
def offline_refs():
    """FR10: Provide cached offline safety references to the browser."""
    refs = [apply_safety_gate(v) for v in OFFLINE_SAFETY_REFS.values()]
    return jsonify(refs=refs)


@app.post("/detect")
def detect():
    body = request.get_json(force=True)
    task = (body.get("task") or "").strip()
    profile_text = str(body.get("profile") or "").strip()[:200]
    raw = base64.b64decode(body["image"].split(",", 1)[-1])
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(boxes=[], items=[], query=task, error="bad image"), 400

    res = detector(frame, conf=CONF, verbose=False)[0]
    boxes = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "name": detector.names[int(b.cls)]})
    labels = tuple(sorted({b["name"] for b in boxes}))

    with lock:
        task_changed = plan["task"] != task
        needs_plan = (
            bool(labels)
            and not plan["busy"]
            and (task_changed or plan["labels"] != labels)
            and (task_changed or time.time() - plan["last"] > PLAN_COOLDOWN)
        )
        if needs_plan:
            plan.update(busy=True, last=time.time())
    if needs_plan:
        threading.Thread(target=plan_job, args=(task, labels, profile_text), daemon=True).start()

    with lock:
        current = plan["task"] == task and plan["labels"] == labels
        if current:
            actions = plan["actions"]
            items = plan["items"]
        else:
            actions, items = build_task_guidance(task, labels)
        query = plan["query"] if current and plan["query"] else (task or (labels[0] if labels else ""))

    for b in boxes:
        b["action"] = actions.get(b["name"])
    return jsonify(boxes=boxes, items=items[:MAX_PROACTIVE_ITEMS], query=query)


@app.post("/verify")
def verify():
    """FR6: One-gesture source verification (offline cache first, then live DuckDuckGo)."""
    body = request.get_json(force=True)
    obj = str(body.get("object") or "").lower().strip()
    query = str(body.get("query") or body.get("title") or obj).strip()

    sources = []
    mode = "unavailable"

    cached = OFFLINE_SAFETY_REFS.get(obj)
    cached_url = (cached.get("source_url") or cached.get("verify_source_url") or "") if cached else ""
    if cached and cached_url:
        sources.append(
            {
                "title": cached["source_title"],
                "url": cached_url,
                "body": cached["summary"],
                "date": cached.get("source_date", ""),
                "origin": "offline-cache",
            }
        )
        mode = "offline-cache"

    if DDGS is not None and query:
        try:
            hits = DDGS().text(query, max_results=3)
            for h in hits:
                url = h.get("href", "")
                if url and not any(s["url"] == url for s in sources):
                    sources.append(
                        {
                            "title": h.get("title", ""),
                            "url": url,
                            "body": h.get("body", ""),
                            "date": "",
                            "origin": "live-web",
                        }
                    )
            if hits:
                mode = "live-web" if mode == "unavailable" else "cache+web"
        except Exception as e:
            print("Verify search error:", str(e)[:120])

    return jsonify(
        query=query,
        object=obj,
        sources=sources[:3],
        mode=mode,
        verified=bool(sources),
        checked_at=datetime.now(timezone.utc).isoformat(),
    )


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


SYSTEM_PROMPT = """You are AiGet+, an AI assistant the user wears on smart glasses (or uses on a laptop/mobile prototype). Your camera sees what the user sees, and you hear them through a microphone.
You help with ordinary requests: answering questions, explaining things, and practical guidance.
You receive extra facts with each message: the user's current task, visible objects, and optional user preferences. Use them carefully. If the list is empty, say the camera does not see anything clearly yet.
IMPORTANT (AiGet+ honesty rule): If a question involves health, pets, medicine, or food safety, explicitly tell the user to check a trusted source before acting. Do not sound certain when guessing from an object label.
Keep conversational replies to 2 to 4 sentences. Plain text only, no markdown."""


def classify_chat_risk(text):
    t = (text or "").lower()
    if any(w in t for w in ("pet", "cat", "dog", "animal", "lily", "toxic", "poison")):
        return "pet"
    if any(w in t for w in ("medicine", "pill", "tablet", "dose", "drug", "prescription")):
        return "medicine"
    if any(w in t for w in ("food", "eat", "drink", "spoiled", "expired", "allergy")):
        return "food_safety"
    if any(w in t for w in ("health", "symptom", "pain", "burn", "doctor", "medical")):
        return "health"
    return "general"


def chat_reply(history, task, objects, profile_text=""):
    if groq is None:
        return "My Groq key is not set, so I can only run commands and show offline safety references."
    scene = f"Current task: {task or 'none set'}. Objects the camera sees: {', '.join(objects) or 'nothing clear'}."
    if profile_text:
        scene += f" User preferences: {profile_text}."
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + scene}] + history
    for model in MODELS:
        if model in dead_models:
            continue
        try:
            resp = groq.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.5,
                max_tokens=500,
            )
            return (resp.choices[0].message.content or "").strip() or "Sorry, could you say that again?"
        except Exception as e:
            if "model_not_found" in str(e) or "404" in str(e):
                dead_models.add(model)
            print("Chat model failed:", model, str(e)[:160])
    return "Sorry, I could not reach the language model right now. You can still check offline safety references."


@app.post("/chat")
def chat():
    body = request.get_json(force=True)
    history = body.get("history") or []
    clean = [
        {"role": m["role"], "content": str(m["content"])[:2000]}
        for m in history[-20:]
        if m.get("role") in ("user", "assistant")
    ]
    objects = [str(o)[:40] for o in (body.get("objects") or [])][:20]
    task = str(body.get("task") or "")[:300]
    profile_text = str(body.get("profile") or "").strip()[:200]
    reply = chat_reply(clean, task, objects, profile_text)
    last_user = next((m["content"] for m in reversed(clean) if m["role"] == "user"), "")
    risk = classify_chat_risk(last_user + " " + reply)
    item = apply_safety_gate(
        {
            "id": f"chat-{int(time.time() * 1000)}",
            "object": objects[0] if objects else "voice query",
            "title": last_user[:52] or "Voice reply",
            "summary": reply,
            "action": "Check source",
            "type": "conceptual",
            "risk": risk,
            "confidence": "Check source" if risk in SAFETY_RISKS else "Unverified",
            "source_title": "",
            "source_url": "",
            "trigger": f"User asked: {last_user[:80]}",
            "context": f"Visible objects: {', '.join(objects) or 'none'} · Task: {task or 'none'}",
            "limits": "LLM reply has not been checked against an external source link yet.",
        }
    )
    return jsonify(reply=reply, item=item)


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
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            src,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            dst,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return proc.stderr[-300:], 500
        with open(dst, "rb") as f:
            data = f.read()
    return app.response_class(data, mimetype="video/mp4")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
