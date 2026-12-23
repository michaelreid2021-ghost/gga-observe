# gga-observe

Open-source local **observability, debugging, and replay harness** for the Kaggle [Generalist Gaming Agent (GGA)](https://www.kaggle.com/competitions/generalist-gaming-agent) competition.

`gga-observe` gives you a live web UI to see **exactly what your VLM/agent saw, what it returned, and how the game reacted** — locally, without burning Kaggle's 5 daily submissions.

> **Important:** This repository intentionally ships with a minimal placeholder `StarterAgent` (no competitive prompts, policies, perception pipelines, or game-specific heuristics). Plug in your own `Agent.step(obs, tools) -> Action` using [PLUG_IN_YOUR_AGENT.md](PLUG_IN_YOUR_AGENT.md).

## Features
- **Live Arcade Feed & Exact AI Frame:** Compare raw game frames side-by-side with the exact image bytes sent to your model.
- **Sent to AI / AI Response Inspector:** View exact messages, image attachments, tool-call JSON, reasoning output, token usage, and per-call latency.
- **Engine Events & Console Logs:** Track every dispatched action, frame delta, transition, and fail-closed error traceback.
- **Saved Run Replay:** Browse past runs under `runs/`, inspect turn-by-turn history, and compare iterations.
- **Human Mode:** Take over the game manually to verify controls and mechanics.
- **Any OpenAI-Compatible Backend:** Works with `llama-server`, **SGLang**, **vLLM**, and **LM Studio** (auto-detects `/props` vs `/v1/models`).
- **Community Game Packs:** Optional `scripts/import_games.py` helper for adding local proxy game packs.

## Quickstart

### 1. Install `gga-observe`
```bash
git clone https://github.com/<your-username>/gga-observe.git
cd gga-observe
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
playwright install chromium
```

### 2. Add the official GGA competition data
Download the competition files from Kaggle and place/extract them into `data/` so `data/gga/protocol.py` and `data/games.json` exist (or set `GGA_ROOT=/path/to/gga-data`).

### 3. Start your local model server & launch the UI
```bash
# Example: start llama-server, LM Studio, SGLang, or vLLM locally, then:
gga-observe
```
Open the URL printed in the terminal (default `http://127.0.0.1:8000`), pick your server URL and game, and click **Start Run**.

CLI headless run:
```bash
gga-observe-run --game off_line --server-url http://127.0.0.1:8080
```

## Plug In Your Own Agent
See **[PLUG_IN_YOUR_AGENT.md](PLUG_IN_YOUR_AGENT.md)** — written to be easy to follow for both humans and coding agents (Claude Code, Codex, Cursor, Antigravity, etc.).

## License
MIT
