# Task-Assistant-Vision

A browser-based, glasses-style AR assistant. It streams your camera to a
canvas, draws YOLOv8 boxes on nearby objects, and lets you speak a task
("Hi Glasses, what is this plant?"). A Groq-hosted LLM then suggests short
actions per object, and you can search the web from the same overlay.

Everything runs locally. The only external services are the **Groq API**
(free tier) and **DuckDuckGo** (used by the `/search` endpoint).

---

## Features

### Baseline (Milestone 1 stand-in)
- Live camera view with **YOLOv8 object boxes** and per-object action labels
- **Voice wake phrase** — say **"Hi Glasses"** followed by a command
- **Chat mode** — ask anything after the wake phrase
- **Web search** overlay (DuckDuckGo, last 5 results)
- **Google / Google Lens** shortcuts
- **Screen + voice recording** with server-side WebM → MP4 conversion
- Auto model fallback across Groq chat models

### AiGet+ Additions (Milestone 2)
- **Source-confidence labels** on every proactive card: `✓ Sourced`, `? Check source`, `⚠ Unverified` (FR2)
- **Safety gate** holding unverified `health`, `pet`, `medicine`, and `food_safety` claims until a source link is checked (FR1, FR3)
- **Attention budget**: max **2 cards at once** + editable **hourly alert cap** (default 4/hr) + **Quiet mode** (FR4, FR11)
- **One-tap & voice Pause, Dismiss, and 10-second Undo** bar (FR5)
- **Check source** modal (≤ 2 interactions) with link, **Read aloud**, **Accept & Save**, and **Defer for later** (FR6)
- **History & Recall Digest** drawer with search, stored locally in `localStorage` (FR7)
- **"Why this?"** explanation panel (Trigger, Context, Limits) + editable local **Profile** (FR8)
- **Simple mode** toggle for low-familiarity users (larger buttons, reduced clutter) + keyboard shortcuts (`P`, `U`, `H`, `S`, `Esc`) + ARIA/high-contrast accessibility (FR9, UR6, UR7)
- **Cached offline safety references** + **Demo View (No Camera)** fallback so the prototype can be demonstrated smoothly on any laptop or mobile browser even without a webcam or smart glasses (FR10)

---

## Repository layout

```
Task-Assistant-Vision/
├── server.py           # Flask app: /detect, /search, /chat, /convert
├── static/
│   └── index.html      # Frontend (canvas AR overlay + voice)
├── requirements.txt
├── .env.example        # Copy to .env and fill in
└── README.md
```

`server.py` serves `static/index.html` at `/`.

---

## Prerequisites

| Software | Version | Why |
|---|---|---|
| Python | 3.10 or 3.11 recommended | Runtime |
| pip + venv | latest | Install dependencies |
| ffmpeg | any recent build | Only needed for MP4 conversion in `/convert` |
| A Groq API key | free | `https://console.groq.com` |

You do **not** need a GPU or smart glasses. YOLOv8s runs on CPU at a few FPS,
which is enough for this prototype.

---

## 1. Get a Groq API key

1. Go to <https://console.groq.com>.
2. Sign in and create an API key.
3. Copy it — you will paste it into `.env`.

---

## 2. Install ffmpeg

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install -y ffmpeg
```

**Windows (Chocolatey):**
```powershell
choco install ffmpeg
```
Or download a static build from <https://www.gyan.dev/ffmpeg/builds/> and add
`bin/` to your PATH.

Verify with:
```bash
ffmpeg -version
```

ffmpeg is only needed for the **Record → MP4** feature. If you skip it, recordings
fall back to `.webm`.

---

## 3. Clone and install

```bash
git clone https://github.com/IkrashNoman/Task-Assistant-Vision.git
cd Task-Assistant-Vision

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

Optional — keep torch CPU-only and smaller on Windows:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

First launch of `python server.py` will download `yolov8s.pt` (~22 MB) from
Ultralytics. Needs internet the first time; cached afterwards.

---

## 4. Create `.env`

Create `.env` in the project root:

```env
GROQ_API_KEY=gsk_your_key_here
# Optional: force a specific Groq chat model
# GROQ_MODEL=llama-3.3-70b-versatile
```

A reference `.env.example` is included in the repo:

```env
GROQ_API_KEY=
# GROQ_MODEL=
```

Without a valid `GROQ_API_KEY`, `/chat` and `/detect` (LLM planning) will fall
back to keyword heuristics and plain chat failures. The camera, YOLO boxes,
and `/search` will still work.

---

## 5. Run the server

```bash
python server.py
```

You should see:
```
Groq key loaded: True
Model order: [...]
Running on http://0.0.0.0:5000
```

Open:
```
http://localhost:5000
```

Click **Start camera** and allow camera + microphone. Then:
- Say **"Hi Glasses"** followed by a command, e.g. `Hi Glasses, what is this?`
- Or use the bottom toolbar (`Search`, `Google`, `Lens`, `Record`, `Read`, `Close`).

### Voice commands

| Say | Effect |
|---|---|
| `Hi Glasses <question>` | Start a chat session with the LLM |
| `task <text>` | Set the current task |
| `search [for] <query>` | Web search overlay |
| `google` | Open the search query in Google |
| `lens` | Snapshot for Google Lens |
| `record` / `stop record` | Start / stop screen+voice recording |
| `read` | Read out the first 3 search results |
| `open <n>` / `number <n>` | Open the nth result |
| `close` / `hide` | Hide the results overlay |
| `quit` / `goodbye` | End the session |

The voice session times out after 20 seconds of silence.

---

## 6. Using your phone as the camera (HTTPS required)

Browsers block camera access on plain `http://`. On the same Wi-Fi, you can
expose the local server over HTTPS with ngrok:

```bash
# one-time
brew install ngrok    # or download from https://ngrok.com/download
ngrok config add-authtoken <YOUR_TOKEN>

# each run
ngrok http 5000
```

Open the `https://…ngrok-free.app` URL on the phone. Your camera should now
work over HTTPS.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Camera blocked: this page is not HTTPS` | Use `http://localhost:5000` on the same machine, or open the ngrok HTTPS URL on a phone. |
| `Port 5000 in use` (common on macOS) | AirPlay Receiver holds port 5000. Disable AirPlay Receiver, or change `port=5000` in `server.py` to `5001`. |
| `Groq key loaded: False` | `.env` is missing or `.env` is not in the same folder as `server.py`. |
| `model_not_found` in terminal | The Groq model in `.env` (`GROQ_MODEL`) is retired. Delete that line or pick another from `PREFERRED` in `server.py`. |
| `No module named ddgs` | `pip install ddgs`. If you have the older `duckduckgo-search`, `pip uninstall duckduckgo-search` first. |
| `MP4 conversion failed, saving WebM` | ffmpeg is missing on PATH. See step 2. |
| YOLO misses the object you care about | It only knows COCO's 80 classes (person, bottle, cup, book, chair, potted plant, etc.). Small or unusual objects will not be boxed. |
| First run is slow | YOLO weights are downloading and Ultralytics is building the model. |

---

## Security and cost notes

- The Groq free tier is rate-limited but generous for a demo.
- `/search` uses DuckDuckGo via `ddgs` — no API key. Results depend on DDG uptime.
- No user data is stored on disk. Recordings stay in the browser unless you download them.
- Never commit your `.env`. `.env` is already listed in `.gitignore`? If not, add it.

---

## License

For educational/coursework use. Respect Groq's terms of service and DuckDuckGo's
acceptable-use policy.