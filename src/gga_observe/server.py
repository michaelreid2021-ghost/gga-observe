"""FastAPI + WebSocket server for the GGA Arcade + Dev Console observability UI."""
from __future__ import annotations

import asyncio
import json
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import (
    DEFAULT_RUNS_DIR,
    DEFAULT_SERVER_URL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SERVER_ENDPOINTS,
    TOGGLE_SPECS,
    RunConfig,
    discover_harness_root,
    load_available_games,
    load_interface_toggles,
    sync_runtime_toggles,
)
from .errors import GGAFailClosedError
from .llama_client import LlamaServerClient
from .runner import SessionRunner, extract_image_names_from_request, extract_llm_call_summary

STATIC_DIR = Path(__file__).resolve().parent / "static"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_IMAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.jpg$")


class StartSessionRequest(BaseModel):
    game: str
    server_url: str = Field(default=DEFAULT_SERVER_URL)
    provider: str = Field(default="llama_server")
    model_id: str | None = Field(default=None)
    n_ctx: int = Field(default=500000)
    play_seconds: float = Field(default=1800.0)
    max_image_dim: int = Field(default=768)
    max_tokens: int = Field(default=2048)
    synth_max_tokens: int = Field(default=16384)
    calib_max_tokens: int = Field(default=16384)
    coach_max_tokens: int = Field(default=16384)
    temperature: float = Field(default=DEFAULT_TEMPERATURE)
    top_p: float = Field(default=DEFAULT_TOP_P)
    max_history_images: int = Field(default=8)
    max_history_turns: int = Field(default=24)
    wrap_up_seconds: float = Field(default=120.0)
    thinking_level: str = Field(default="low")
    synthesis_thinking_level: str = Field(default="medium")
    synth_every_turns: int = Field(default=5)
    blind: bool = Field(default=True)
    auto_crop: bool = Field(default=True)
    settle_max_s: float = Field(default=2.5)
    reflex_window_s: float = Field(default=35.0)
    reflex_stagnation_s: float = Field(default=18.0)
    reflex_max_window_s: float = Field(default=180.0)
    motion_snippets: bool = Field(default=True)
    motion_snippet_s: float = Field(default=2.0)
    motion_snippet_fps: float = Field(default=6.0)
    motion_style: str = Field(default="trails")
    motion_direction: str = Field(default="forward")
    motion_trail_opacity: float = Field(default=0.65)
    motion_dual_calibration: bool = Field(default=False)
    turn_step_gap_ms: int | None = Field(default=None)
    max_batch_steps: int = Field(default=20)
    headless: bool = Field(default=True)
    human_mode: bool = Field(default=False)
    resume_from_run: str | None = Field(default=None)
    custom_policy_code: str | None = Field(default=None)
    custom_entity_updates: dict[str, Any] | None = Field(default=None)


class HumanInputRequest(BaseModel):
    tool: str
    params: dict[str, Any] = Field(default_factory=dict)


class HubState:
    # %% [method:HubState.__init__:start]
    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[WebSocket] = set()
        self.runner: SessionRunner | None = None
        self.recent_turns: list[dict[str, Any]] = []
        self.recent_syntheses: list[dict[str, Any]] = []
        self.latest_playbook: dict[str, Any] | None = None
        self.active_meta: dict[str, Any] | None = None
        self.fsm_state: str = "IDLE"
        self.calibration: dict[str, Any] | None = None
        self.active_strategy: dict[str, Any] | None = None
        self.active_batch: dict[str, Any] | None = None
        self.reflex_attempts: list[dict[str, Any]] = []
        self.recent_llm_calls: list[dict[str, Any]] = []
        self.recent_engine_events: list[dict[str, Any]] = []
        self.last_error: dict[str, Any] | None = None
        self.last_summary: dict[str, Any] | None = None
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
    # %% [method:HubState.__init__:end]

    # %% [method:HubState.update_live_frame:start]
    def update_live_frame(self, jpeg_bytes: bytes, elapsed_s: float, episode_frame: int) -> None:
        del elapsed_s, episode_frame
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()
    # %% [method:HubState.update_live_frame:end]

    # %% [method:HubState.wait_for_frame:start]
    def wait_for_frame(self, after_seq: int, timeout: float = 0.4) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq == after_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg
    # %% [method:HubState.wait_for_frame:end]

    # %% [method:HubState.broadcast_threadsafe:start]
    def broadcast_threadsafe(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "session_started":
            self.active_meta = event
            self.recent_turns = []
            self.recent_syntheses = []
            self.latest_playbook = event.get("playbook")
            self.fsm_state = "HUMAN" if (event.get("config") or {}).get("human_mode") else "BOOT"
            self.calibration = None
            self.active_strategy = None
            self.active_batch = None
            self.reflex_attempts = list((self.latest_playbook or {}).get("attempt_history") or [])
            self.recent_llm_calls = []
            self.recent_engine_events = []
            self.last_error = None
            self.last_summary = None
            with self._frame_cond:
                self._latest_jpeg = None
                self._frame_seq += 1
                self._frame_cond.notify_all()
        elif etype in ("llm_call_started", "llm_call_completed"):
            call_obj = {k: v for k, v in event.items() if k != "type"}
            call_obj["pending"] = etype == "llm_call_started"
            idx = call_obj.get("call_index")
            replaced = False
            for i, existing in enumerate(self.recent_llm_calls):
                if existing.get("call_index") == idx:
                    self.recent_llm_calls[i] = call_obj
                    replaced = True
                    break
            if not replaced:
                self.recent_llm_calls.append(call_obj)
            if len(self.recent_llm_calls) > 100:
                self.recent_llm_calls = self.recent_llm_calls[-100:]
        elif etype == "fsm_state":
            self.fsm_state = str(event.get("state") or self.fsm_state)
        elif etype == "calibration_ready":
            self.calibration = event.get("calibration")
        elif etype == "strategy_updated":
            self.active_strategy = event.get("strategy")
            if event.get("playbook") is not None:
                self.latest_playbook = event["playbook"]
        elif etype == "reflex_attempt_ended":
            if event.get("outcome") is not None:
                self.reflex_attempts.append(event["outcome"])
            if event.get("playbook") is not None:
                self.latest_playbook = event["playbook"]
        elif etype == "batch_progress":
            self.active_batch = {k: v for k, v in event.items() if k != "type"}
        elif etype == "batch_completed":
            self.active_batch = None
            be = event.get("batch_execution")
            if isinstance(be, dict):
                t_idx = be.get("turn_index")
                for t in self.recent_turns:
                    rec = t.get("record")
                    if isinstance(rec, dict) and rec.get("turn_index") == t_idx:
                        rec["batch_execution"] = be
                        break
        elif etype == "turn_completed":
            self.recent_turns.append(event)
            if len(self.recent_turns) > 100:
                self.recent_turns = self.recent_turns[-100:]
            if event.get("playbook") is not None:
                self.latest_playbook = event["playbook"]
        elif etype == "memory_updated":
            if event.get("synthesis") is not None:
                self.recent_syntheses.append(event["synthesis"])
            if event.get("playbook") is not None:
                self.latest_playbook = event["playbook"]
        elif etype == "engine_tick":
            ev_obj = {k: v for k, v in event.items() if k != "type"}
            self.recent_engine_events.append(ev_obj)
            if len(self.recent_engine_events) > 300:
                trans = [e for e in self.recent_engine_events if e.get("transitions")][-200:]
                tail = self.recent_engine_events[-100:]
                seen_ticks = {e.get("tick") for e in trans}
                merged = trans + [e for e in tail if e.get("tick") not in seen_ticks]
                merged.sort(key=lambda e: int(e.get("tick") or 0))
                self.recent_engine_events = merged
        elif etype == "session_error":
            self.last_error = event.get("error")
        elif etype == "session_ended":
            self.last_summary = event.get("summary")
            self.fsm_state = "IDLE"
            self.active_batch = None
            if self.active_meta is not None:
                self.active_meta = {**self.active_meta, "status": event.get("status")}

        if self.loop is not None:
            self.loop.call_soon_threadsafe(asyncio.create_task, self._broadcast(event))
    # %% [method:HubState.broadcast_threadsafe:end]

    # %% [method:HubState._broadcast:start]
    async def _broadcast(self, event: dict[str, Any]) -> None:
        if not self.clients:
            return
        payload = json.dumps(event, default=str)
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_text(payload), timeout=2.0)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)
    # %% [method:HubState._broadcast:end]


hub = HubState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    yield
    if hub.runner is not None and hub.runner.is_running():
        hub.runner.request_stop()
        hub.runner.join(timeout=5.0)


app = FastAPI(title="GGA Local Observability Console", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def get_index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail=f"Missing UI template at {index_path}")
    picker_path = STATIC_DIR / "model_picker.html"
    if not picker_path.is_file():
        raise HTTPException(status_code=500, detail=f"Missing model picker fragment at {picker_path}")
    html = index_path.read_text(encoding="utf-8")
    anchor = '<button id="checkServerBtn" title="Verify /props vision capability">Check</button>'
    if html.count(anchor) != 1:
        raise HTTPException(
            status_code=500,
            detail="Index template is missing the unique Server 'Check' anchor; cannot inject the model picker",
        )
    body_anchor = "</body>"
    if html.count(body_anchor) != 1:
        raise HTTPException(
            status_code=500,
            detail="Index template is missing the unique </body> anchor; cannot inject the persisted-toggles UI script",
        )
    html = html.replace(body_anchor, '<script src="/static/toggles.js"></script>\n</body>')
    picker = picker_path.read_text(encoding="utf-8")
    return HTMLResponse(html.replace(anchor, anchor + picker))

@app.get("/api/toggles")
def get_toggles() -> dict[str, Any]:
    """Persisted interface toggles: built-in defaults merged with interface_toggles.json."""
    return {**TOGGLE_SPECS, **load_interface_toggles()}


@app.get("/static/toggles.js")
def get_toggles_js() -> FileResponse:
    toggles_path = STATIC_DIR / "toggles.js"
    if not toggles_path.is_file():
        raise HTTPException(status_code=500, detail=f"Missing persisted-toggles UI script at {toggles_path}")
    return FileResponse(toggles_path, media_type="application/javascript")

@app.get("/api/models")
def list_models(server_url: str) -> JSONResponse:
    client = LlamaServerClient(server_url, provider="lmstudio")
    try:
        catalog = client.discover_lms_models()
    except GGAFailClosedError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": exc.to_dict()})
    except Exception as exc:
        client.close()
        raise HTTPException(status_code=400, detail=f"Model discovery failed: {exc}") from exc
    finally:
        client.close()
    return JSONResponse(status_code=200, content={"ok": True, **catalog})


@app.get("/api/status")
def get_status(
    server_url: str = DEFAULT_SERVER_URL,
    model_id: str | None = None,
    provider: str = "llama_server",
    tap: bool = False,
) -> dict[str, Any]:
    harness_root = discover_harness_root()
    games = load_available_games(harness_root)

    server_status: dict[str, Any]
    try:
        client = LlamaServerClient(server_url, provider=provider, model_id=model_id)
    except GGAFailClosedError as exc:
        server_status = {"ok": False, "error": exc.to_dict()}
    else:
        try:
            # tap=1 performs a 1-token completion probe after model resolution: it confirms
            # the selected model is servable and triggers LM Studio JIT loading on demand.
            # An explicit model_id bypasses the loaded-count gate (LM Studio does not report
            # GGUF runtime loads), so selection from the catalog is never fail-closed.
            props = client.verify_server(tap=tap)
            server_status = {"ok": True, "props": props.to_dict()}
        except GGAFailClosedError as exc:
            server_status = {"ok": False, "error": exc.to_dict()}
        finally:
            client.close()

    running = hub.runner is not None and hub.runner.is_running()
    return {
        "running": running,
        "run_id": hub.runner.run_id if hub.runner else None,
        "status": hub.runner.status if hub.runner else "idle",
        "games": games,
        "endpoints": [dict(ep) for ep in SERVER_ENDPOINTS],
        "server": server_status,
        "last_error": hub.last_error,
        "toggles": get_toggles(),
    }


@app.post("/api/session/start")
def start_session(req: StartSessionRequest) -> JSONResponse:
    if hub.runner is not None and hub.runner.is_running():
        raise HTTPException(status_code=409, detail="A session is already running; stop it first.")

    try:
        cfg = RunConfig(
            game=req.game,
            server_url=req.server_url,
            provider=req.provider,
            model_id=req.model_id,
            n_ctx=int(req.n_ctx),
            play_seconds=req.play_seconds,
            max_image_dim=req.max_image_dim,
            clip_max_image_dim=max(768, int(req.max_image_dim)),
            max_tokens=req.max_tokens,
            synth_max_tokens=req.synth_max_tokens,
            calib_max_tokens=req.calib_max_tokens,
            coach_max_tokens=req.coach_max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            max_history_images=req.max_history_images,
            max_history_turns=req.max_history_turns,
            wrap_up_seconds=req.wrap_up_seconds,
            thinking_level=req.thinking_level,
            synthesis_thinking_level=req.synthesis_thinking_level,
            synth_every_turns=req.synth_every_turns,
            blind=req.blind,
            auto_crop=req.auto_crop,
            settle_max_s=req.settle_max_s,
            reflex_window_s=req.reflex_window_s,
            reflex_stagnation_s=req.reflex_stagnation_s,
            reflex_max_window_s=req.reflex_max_window_s,
            motion_snippets=req.motion_snippets,
            motion_snippet_s=req.motion_snippet_s,
            motion_snippet_fps=req.motion_snippet_fps,
            motion_style=req.motion_style,
            motion_direction=req.motion_direction,
            motion_trail_opacity=req.motion_trail_opacity,
            motion_dual_calibration=req.motion_dual_calibration,
            turn_step_gap_ms=req.turn_step_gap_ms,
            max_batch_steps=req.max_batch_steps,
            headless=req.headless,
            human_mode=req.human_mode,
            resume_from_run=req.resume_from_run,
            custom_policy_code=req.custom_policy_code,
            custom_entity_updates=req.custom_entity_updates,
        ).validate()

        # Persist the resolved toggles (including temperature/top_p/motion/calib/coach budget
        # knobs + n_ctx) and sync the live motion-snippet runtime store so console-launched runs
        # behave exactly like gga-run.
        sync_runtime_toggles(cfg)

        if cfg.human_mode:
            props_dict = {
                "server_url": "human://local",
                "model_alias": "HUMAN_PLAYER",
                "model_path": "human",
                "vision_enabled": False,
                "n_ctx": None,
                "total_slots": None,
                "build_info": "human-telemetry",
            }
        elif cfg.custom_policy_code:
            props_dict = {
                "server_url": "reflex-lab://local",
                "model_alias": "REFLEX_LAB (No LLM)",
                "model_path": "custom_policy_code",
                "vision_enabled": False,
                "n_ctx": None,
                "total_slots": None,
                "build_info": "reflex-lab",
            }
        else:
            client = LlamaServerClient(cfg.server_url, provider=cfg.provider, model_id=cfg.model_id)
            try:
                props_dict = client.verify_server().to_dict()
            finally:
                client.close()
    except GGAFailClosedError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": exc.to_dict()})

    runner = SessionRunner(cfg, on_event=hub.broadcast_threadsafe, on_live_frame=hub.update_live_frame)
    hub.runner = runner
    runner.start_background()
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "game": cfg.game,
            "human_mode": cfg.human_mode,
            "server_props": props_dict,
        },
    )


@app.get("/api/live/stream")
async def stream_live_frames(request: Request) -> StreamingResponse:
    """Real-time MJPEG stream of live browser frames updated continuously at ~15 FPS."""
    # %% [func:stream_live_frames.generate:start]
    async def generate():
        last_seq = -1
        while True:
            if await request.is_disconnected():
                break
            seq, jpeg = await asyncio.to_thread(hub.wait_for_frame, last_seq, 0.4)
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"
            elif hub.runner is None or not hub.runner.is_running():
                break
    # %% [func:stream_live_frames.generate:end]

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/session/stop")
def stop_session() -> dict[str, Any]:
    if hub.runner is None or not hub.runner.is_running():
        return {"ok": True, "stopped": False, "message": "No active session"}
    hub.runner.request_stop()
    return {"ok": True, "stopped": True}


@app.post("/api/session/synthesize")
def synthesize_now() -> dict[str, Any]:
    if hub.runner is None or not hub.runner.is_running():
        raise HTTPException(status_code=409, detail="No active running session to synthesize.")
    hub.runner.request_synthesis()
    return {"ok": True, "queued": True}


@app.post("/api/session/human_input")
def send_human_input(req: HumanInputRequest) -> dict[str, Any]:
    if hub.runner is None or not hub.runner.is_running() or not hub.runner.config.human_mode:
        raise HTTPException(status_code=409, detail="No active Human Player session running.")
    try:
        hub.runner.enqueue_human_input(req.tool, req.params)
    except GGAFailClosedError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    return {"ok": True, "queued": True, "tool": req.tool}


@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    runs_dir = DEFAULT_RUNS_DIR
    if not runs_dir.exists():
        return {"runs": []}
    items: list[dict[str, Any]] = []
    for entry in sorted(runs_dir.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        meta_path = entry / "run_meta.json"
        if not meta_path.is_file():
            continue
        try:
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception as exc:
            items.append({"run_id": entry.name, "status": "corrupt_meta", "error": {"message": str(exc)}})
    return {"runs": items}


@app.get("/api/runs/{run_id}")
def get_run_detail(run_id: str) -> dict[str, Any]:
    if not _RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    run_dir = DEFAULT_RUNS_DIR / run_id
    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    turns_dir = run_dir / "turns"
    turns: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if turns_dir.is_dir():
        for p in sorted(turns_dir.glob("turn_*.json")):
            if p.name.endswith("_error.json"):
                errors.append(json.loads(p.read_text(encoding="utf-8")))
            else:
                turns.append(json.loads(p.read_text(encoding="utf-8")))
    memory_dir = run_dir / "memory"
    syntheses: list[dict[str, Any]] = []
    if memory_dir.is_dir():
        for p in sorted(memory_dir.glob("synthesis_*.json")):
            syntheses.append(json.loads(p.read_text(encoding="utf-8")))
    cal_path = run_dir / "calibration.json"
    calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else None
    ra_path = run_dir / "reflex_attempts.jsonl"
    reflex_attempts = (
        [json.loads(line) for line in ra_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ra_path.is_file()
        else []
    )
    io_path = run_dir / "llama_io.jsonl"
    llm_calls: list[dict[str, Any]] = []
    if io_path.is_file():
        for line in io_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            llm_calls.append(
                {
                    "run_id": run_id,
                    "call_index": entry.get("call_index"),
                    "call_kind": entry.get("call_kind"),
                    "timestamp": entry.get("timestamp"),
                    "latency_s": entry.get("latency_s"),
                    "status_code": entry.get("status_code"),
                    "transport_error": entry.get("transport_error"),
                    "request_body": entry.get("request_body"),
                    "image_names": entry.get("image_names")
                    or extract_image_names_from_request(entry.get("request_body")),
                    "pending": False,
                    **extract_llm_call_summary(entry),
                }
            )
    eng_path = run_dir / "engine_telemetry.jsonl"
    engine_events: list[dict[str, Any]] = []
    if eng_path.is_file():
        all_eng = [json.loads(line) for line in eng_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(all_eng) <= 600:
            engine_events = all_eng
        else:
            trans = [e for e in all_eng if e.get("transitions")][-400:]
            tail = all_eng[-200:]
            seen_ticks = {e.get("tick") for e in trans}
            engine_events = trans + [e for e in tail if e.get("tick") not in seen_ticks]
            engine_events.sort(key=lambda e: int(e.get("tick") or 0))
    return {
        "meta": meta,
        "turns": turns,
        "errors": errors,
        "syntheses": syntheses,
        "calibration": calibration,
        "reflex_attempts": reflex_attempts,
        "llm_calls": llm_calls,
        "engine_events": engine_events,
    }


@app.get("/api/runs/{run_id}/llama_io")
def get_run_llama_io(run_id: str) -> dict[str, Any]:
    if not _RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    run_dir = DEFAULT_RUNS_DIR / run_id
    if not (run_dir / "run_meta.json").is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    io_path = run_dir / "llama_io.jsonl"
    if not io_path.is_file():
        return {"run_id": run_id, "entries": []}
    entries = [
        json.loads(line)
        for line in io_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"run_id": run_id, "entries": entries}


@app.get("/api/runs/{run_id}/images/{filename}")
def get_run_image(run_id: str, filename: str) -> FileResponse:
    if not _RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    if not _IMAGE_NAME_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid image filename")
    img_path = DEFAULT_RUNS_DIR / run_id / "turns" / filename
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
    return FileResponse(img_path, media_type="image/jpeg")


@app.get("/api/runs/{run_id}/turns/{turn_idx}/image/{kind}")
def get_turn_image(run_id: str, turn_idx: int, kind: str) -> FileResponse:
    if not _RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    if kind not in ("raw", "sent"):
        raise HTTPException(status_code=400, detail="Image kind must be 'raw' or 'sent'")
    img_path = DEFAULT_RUNS_DIR / run_id / "turns" / f"turn_{turn_idx:04d}_{kind}.jpg"
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {img_path.name}")
    return FileResponse(img_path, media_type="image/jpeg")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    hub.clients.add(ws)
    try:
        # Send current snapshot so refreshes mid-run immediately restore context
        await ws.send_text(
            json.dumps(
                {
                    "type": "snapshot",
                    "running": hub.runner is not None and hub.runner.is_running(),
                    "active_meta": hub.active_meta,
                    "fsm_state": hub.fsm_state,
                    "calibration": hub.calibration,
                    "active_strategy": hub.active_strategy,
                    "active_batch": hub.active_batch,
                    "reflex_attempts": hub.reflex_attempts,
                    "recent_llm_calls": hub.recent_llm_calls,
                    "recent_engine_events": hub.recent_engine_events,
                    "recent_turns": hub.recent_turns,
                    "recent_syntheses": hub.recent_syntheses,
                    "latest_playbook": hub.latest_playbook,
                    "last_error": hub.last_error,
                    "last_summary": hub.last_summary,
                }
            )
        )
        while True:
            # Keep socket alive; client doesn't need to send commands over WS
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(ws)
