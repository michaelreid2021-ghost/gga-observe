# Kaggle Discussion Post Draft

**Title:** Open-Source Local Observability & Replay Harness for GGA (`gga-observe`)

---

Hey everyone! I've never really shared tooling with the community before, so here's my first shot at giving something back.

While iterating on my GGA agent locally, I kept running blind — guessing what the VLM actually saw, whether coordinates lined up, why a tool call failed, or how long each step took. So I broke out the **pure observability, replay, and debugging harness** into a clean standalone repo with a pluggable placeholder agent:

**GitHub:** `https://github.com/<your-username>/gga-observe`

### What it gives you
- **Live Arcade Feed + Exact AI Frame** side-by-side so you can verify what the model actually sees
- **Sent to AI / AI Response inspector** — exact messages, image attachments, tool-call JSON, reasoning output, token usage, and latency
- **Engine Events & Console** — action dispatch log, transitions, and fail-closed tracebacks
- **Saved Run Replay** — browse and inspect previous runs turn-by-turn
- **Human Mode** — play manually to check game controls and mechanics
- **Any OpenAI-compatible backend** — `llama-server`, **SGLang**, **vLLM**, or **LM Studio**

### Screenshots *(capture using `StarterAgent` on a public sample game)*
1. `[Screenshot 1: Live Arcade Feed + Exact AI Frame / Sent to AI inspector]`
2. `[Screenshot 2: AI Response JSON + reasoning + latency view]`
3. `[Screenshot 3: Saved Run Replay browser]`

### Intentionally No Secret Sauce Included
To keep things fair and let everyone bring their own ideas, this repo ships with a minimal `StarterAgent` and clearly marked `# PLACEHOLDER HOOK` methods (`preprocess_frame`, `update_perception`, `build_system_prompt`, `run_synthesis`, `summarize_episode`).

I also wrote a short **`PLUG_IN_YOUR_AGENT.md`** designed for both humans and coding agents so you can wrap your existing `Agent.step(obs, tools) -> Action` into the harness in a few minutes while keeping it 100% Kaggle-portable.

### Quickstart
```bash
git clone https://github.com/<your-username>/gga-observe.git
cd gga-observe
pip install -e .
playwright install chromium
gga-observe
```
*(Just drop the official competition `gga/` data into `data/` or set `GGA_ROOT`.)*

Hope this helps people debug faster without burning through their 5 daily submissions. Feedback, issues, and PRs welcome!
