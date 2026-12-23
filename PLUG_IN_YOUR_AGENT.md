# Plugging Your Own Agent into `gga-observe`

This guide is written for **both humans and coding agents**. Everything inside `src/gga_observe/` outside of `agent.py` is pure observability/UI/recording plumbing — you never need to touch `server.py`, `runner.py`, or `recorder.py` to test your own GGA strategy.

## The Architecture Boundary

```
runner.py (Playwright game loop + telemetry recorder + live WebSocket UI)
   │
   └── calls: agent.step_with_telemetry(obs, tools, on_request_ready=...) -> (Action, TurnTelemetry | None)
              └── or: agent.step(obs, tools) -> Action   (exact Kaggle submission signature)
```

Keep **100% of your gameplay logic** (prompting, perception, calibration, motion encoding, local policies, memory) inside your `Agent` class so it stays copy-paste portable into Kaggle's `GGAInferenceServer`.

---

## Option A: Drop-In Hooks on `StarterAgent` (Fastest)
Edit `src/gga_observe/agent.py` and fill in any of the `# PLACEHOLDER HOOK` methods:

| Hook | Purpose |
|---|---|
| `preprocess_frame(raw_rgb, obs)` | Cropping, coordinate grid overlays, motion compositing, multi-frame packing |
| `update_perception(processed_rgb, obs)` | Object tracking, HUD monitoring, state/novelty detection |
| `build_system_prompt(width, height)` | Your system prompt instructions |
| `run_synthesis(trigger)` | Periodic or manual memory/playbook updates (populates **Memory / Playbook** tab) |
| `summarize_episode(final_obs)` | End-of-episode report |

---

## Option B: Wrap an Existing Kaggle `Agent(obs, tools) -> Action` Class
If you already have a working `my_agent.py` with `class Agent: def step(self, obs, tools) -> Action`:

1. Instantiate your agent inside `StarterAgent.__init__()` in `src/gga_observe/agent.py`.
2. In `step_with_telemetry(obs, tools, on_request_ready=None)`:
   - Call `action = self.my_agent.step(obs, tools)`.
   - Return `(action, None)` for silent intermediate ticks (e.g., local reflex ticks or wait states), **or**
   - Return `(action, TurnTelemetry(...))` whenever your agent makes an LLM call so the UI logs the request, sent image, reasoning, tool call, and latency.
3. Optional callbacks passed into `StarterAgent.__init__()` by `runner.py`:
   - `save_calib_image_cb(filename: str, jpeg_bytes: bytes)` — saves custom images into `runs/<id>/turns/` so they appear in the UI image inspector.
   - `on_fsm_state_cb(state: str, info: dict)` — updates the FSM state badge in the header.
   - `on_strategy_cb(strategy: dict, playbook: dict)` — updates the active strategy/playbook view.
   - `on_synthesis_cb(synth_record: dict, playbook: dict)` — logs memory synthesis updates.
   - `on_reflex_attempt_cb(attempt: dict, playbook: dict)` — logs local controller attempts.
   - `on_reflex_tick_cb(tick: dict)` — streams live overlay detections to the UI canvas.

---

## Prompt for Your Coding Agent
You can paste this directly into your coding agent inside a clone of `gga-observe`:

> Read `PLUG_IN_YOUR_AGENT.md` and `src/gga_observe/agent.py`. Wire my existing Kaggle GGA agent (`<path/to/my_agent.py>`) into `StarterAgent.step_with_telemetry()` without modifying `server.py`, `runner.py`, or `recorder.py`. Emit `TurnTelemetry` on every LLM call and return `(action, None)` on non-LLM ticks. Keep my agent's `step(obs, tools) -> Action` boundary intact for Kaggle submission portability.

---

## Adding Extra Local Games for Testing
See `scripts/import_games.py` if you want to pull public community proxy game packs (e.g. from Kaggle datasets) into `data/` alongside the official competition sample games.
