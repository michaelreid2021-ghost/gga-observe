"""Session runner driving a GGA Game + multi-turn LlamaServerAgent with fail-closed telemetry."""
from __future__ import annotations

import base64
import copy
import dataclasses
import json
import os
import queue
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable

from .agent import LlamaServerAgent
from .config import RunConfig, ensure_harness_on_path, load_available_games
from .errors import GGAFailClosedError, ToolExecutionError
from .llama_client import LLMResponse, LlamaServerClient, ServerProps, extract_reasoning_and_content
from .recorder import RunRecorder, load_resume_seed
from .image_utils import decode_rgb, frame_diff

EventListener = Callable[[dict[str, Any]], None]
_IMG_PLACEHOLDER_RE = re.compile(r"^<([A-Za-z0-9_.-]+\.jpg)>$")


def extract_image_names_from_request(req_body: dict[str, Any] | None) -> list[str]:
    """Collect distinct <*.jpg> image filenames referenced inside a sanitized request body."""
    if not isinstance(req_body, dict):
        return []
    seen: list[str] = []
    for msg in req_body.get("messages") or []:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            url = (part.get("image_url") or {}).get("url", "")
            if isinstance(url, str):
                m = _IMG_PLACEHOLDER_RE.match(url.strip())
                if m and m.group(1) not in seen:
                    seen.append(m.group(1))
    return seen


def extract_llm_call_summary(entry: dict[str, Any]) -> dict[str, Any]:
    """Safely extract displayable reasoning/content/tool_calls/usage/timings from a llama_io entry."""
    raw = entry.get("response_body_raw")
    out: dict[str, Any] = {
        "reasoning": None,
        "content": None,
        "tool_calls": [],
        "finish_reason": None,
        "usage": {},
        "timings": {},
    }
    if not isinstance(raw, str) or not raw.strip():
        return out
    try:
        data = json.loads(raw)
    except Exception:
        out["content"] = raw[:2000]
        return out
    if not isinstance(data, dict):
        return out
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        out["finish_reason"] = first.get("finish_reason")
        msg = first.get("message")
        if isinstance(msg, dict):
            reasoning, content = extract_reasoning_and_content(
                msg.get("content"),
                msg.get("reasoning_content"),
            )
            out["reasoning"] = reasoning
            out["content"] = content
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                out["tool_calls"] = tcs
    if isinstance(data.get("usage"), dict):
        out["usage"] = data["usage"]
    if isinstance(data.get("timings"), dict):
        out["timings"] = data["timings"]
    return out


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def strip_blind_info(obs: Any) -> Any:
    """Return an Observation copy with game_id, title, and genre stripped for blind generalist testing."""
    info = getattr(obs, "info", None)
    if not isinstance(info, dict):
        return obs
    filtered = {k: v for k, v in info.items() if k not in ("game_id", "title", "genre")}
    if dataclasses.is_dataclass(obs):
        return dataclasses.replace(obs, info=filtered)
    obs.info = filtered
    return obs


def detect_engine_transitions(cur: dict[str, Any], prev: dict[str, Any] | None) -> list[str]:
    """Identify noteworthy GGA engine state transitions between consecutive telemetry ticks."""
    transitions: list[str] = []
    if cur.get("dropped"):
        transitions.append("dropped_program")
    if cur.get("notice"):
        transitions.append("harness_notice")
    if cur.get("is_terminal"):
        transitions.append("terminal")

    last_action = cur.get("last_action")
    if isinstance(last_action, dict) and last_action.get("ok") is False:
        transitions.append("action_refused")

    fd = cur.get("frame_diff")
    if isinstance(fd, dict):
        mean_d = float(fd.get("mean_diff", 0.0) or 0.0)
        changed_f = float(fd.get("changed_frac", 0.0) or 0.0)
        if mean_d > 0.15 or changed_f > 0.35:
            transitions.append("large_frame_diff")

    if prev is not None:
        cur_el = cur.get("elapsed_s")
        prev_el = prev.get("elapsed_s")
        if isinstance(cur_el, (int, float)) and isinstance(prev_el, (int, float)):
            if float(cur_el) + 1e-6 < float(prev_el):
                transitions.append("elapsed_reset")
        cur_info = cur.get("info") if isinstance(cur.get("info"), dict) else {}
        prev_info = prev.get("info") if isinstance(prev.get("info"), dict) else {}
        if sorted(cur_info.keys()) != sorted(prev_info.keys()):
            transitions.append("info_keys_changed")
        if (cur.get("held") or {}) != (prev.get("held") or {}):
            transitions.append("held_changed")
        if (cur.get("program") is not None) != (prev.get("program") is not None):
            transitions.append("program_changed")

    return transitions


def _build_engine_telemetry_entry(
    tick: int,
    obs: Any,
    *,
    is_terminal: bool,
    frame_diff_info: dict[str, float] | None,
    dispatched_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info_raw = getattr(obs, "info", None)
    info = dict(info_raw) if isinstance(info_raw, dict) else {}
    last_action_raw = getattr(obs, "last_action", None)
    last_action = dict(last_action_raw) if isinstance(last_action_raw, dict) else {}
    held_raw = getattr(obs, "held", None)
    held = dict(held_raw) if isinstance(held_raw, dict) else {}
    return {
        "tick": tick,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "frame": getattr(obs, "frame", None),
        "elapsed_s": round(float(getattr(obs, "elapsed_s", 0.0) or 0.0), 3),
        "remaining_s": info.get("remaining_s"),
        "info": info,
        "last_action": last_action,
        "held": held,
        "program": getattr(obs, "program", None),
        "program_left_s": getattr(obs, "program_left_s", None),
        "is_terminal": bool(is_terminal),
        "dropped": last_action.get("dropped"),
        "notice": last_action.get("notice"),
        "frame_diff": frame_diff_info,
        "dispatched_input": dispatched_input,
    }

class _CustomReflexClient:
    """Deterministic zero-LLM Coach stub for Reflex Lab custom policy execution."""

    # %% [method:_CustomReflexClient.__init__:start]
    def __init__(self, policy_code: str, entity_updates: dict[str, Any] | None = None) -> None:
        self.policy_code = policy_code
        self.entity_updates = entity_updates
        self._calls = 0
    # %% [method:_CustomReflexClient.__init__:end]

    # %% [method:_CustomReflexClient.chat_completion:start]
    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._calls += 1
        args: dict[str, Any] = {
            "action_mode": "recover_and_play",
            "use_verified_boot_action": True,
            "strategy_name": "custom_reflex_lab",
            "hypothesis": "User-supplied drop-in reflex policy (Reflex Lab, no LLM).",
            "policy_code": self.policy_code,
        }
        if self.entity_updates is not None:
            args["entity_updates"] = self.entity_updates
        tc = {
            "id": f"custom_lab_{self._calls}",
            "type": "function",
            "function": {"name": "submit_reflex_strategy", "arguments": json.dumps(args)},
        }
        return LLMResponse(
            content=None,
            reasoning_content="Custom Reflex Lab injection (no LLM call).",
            tool_calls=[tc],
            finish_reason="tool_calls",
            assistant_message={"role": "assistant", "content": None, "tool_calls": [tc]},
            latency_s=0.0,
            usage={},
            timings={},
            raw_response={},
        )
    # %% [method:_CustomReflexClient.chat_completion:end]

    # %% [method:_CustomReflexClient.close:start]
    def close(self) -> None:
        return None
    # %% [method:_CustomReflexClient.close:end]


class SessionRunner:
    """Runs a single GGA episode synchronously or on a background thread with live event & frame streaming."""

    # %% [method:SessionRunner.__init__:start]
    def __init__(
        self,
        config: RunConfig,
        on_event: EventListener | None = None,
        on_live_frame: Callable[[bytes, float, int], None] | None = None,
    ) -> None:
        self.config = config.validate()
        self.on_event = on_event
        self.on_live_frame = on_live_frame
        self._stop_event = threading.Event()
        self._synth_requested = threading.Event()
        self._human_input_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self.run_id: str | None = None
        self.status: str = "idle"
        self.last_error: dict[str, Any] | None = None
    # %% [method:SessionRunner.__init__:end]

    # %% [method:SessionRunner._emit:start]
    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)
    # %% [method:SessionRunner._emit:end]

    # %% [method:SessionRunner.request_stop:start]
    def request_stop(self) -> None:
        self._stop_event.set()
    # %% [method:SessionRunner.request_stop:end]

    # %% [method:SessionRunner.request_synthesis:start]
    def request_synthesis(self) -> None:
        self._synth_requested.set()
    # %% [method:SessionRunner.request_synthesis:end]

    # %% [method:SessionRunner.enqueue_human_input:start]
    def enqueue_human_input(self, tool: str, params: dict[str, Any]) -> None:
        if not self.config.human_mode:
            raise ToolExecutionError("Human input is only accepted during human_mode sessions.")
        if not isinstance(tool, str) or not tool.strip():
            raise ToolExecutionError(f"Invalid human input tool name: {tool!r}")
        if not isinstance(params, dict):
            raise ToolExecutionError(f"Human input params must be an object, got {type(params).__name__}")
        self._human_input_queue.put((tool.strip(), dict(params)))
    # %% [method:SessionRunner.enqueue_human_input:end]

    # %% [method:SessionRunner.is_running:start]
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
    # %% [method:SessionRunner.is_running:end]

    # %% [method:SessionRunner.start_background:start]
    def start_background(self) -> None:
        if self.is_running():
            raise RuntimeError("A session is already running")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.run, name=f"gga-session-{self.config.game}", daemon=True)
        self._thread.start()
    # %% [method:SessionRunner.start_background:end]

    # %% [method:SessionRunner.join:start]
    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
    # %% [method:SessionRunner.join:end]

    # %% [method:SessionRunner.run:start]
    def run(self) -> dict[str, Any]:
        cfg = self.config
        assert cfg.harness_root is not None
        ensure_harness_on_path(cfg.harness_root)
        os.environ["GGA_HEADLESS"] = "1" if cfg.headless else "0"
        games_meta = load_available_games(cfg.harness_root)
        game_meta = games_meta[cfg.game]

        self.status = "starting"
        self.last_error = None
        is_custom_reflex = bool(cfg.custom_policy_code)
        client: Any = (
            None
            if cfg.human_mode
            else (
                _CustomReflexClient(cfg.custom_policy_code, cfg.custom_entity_updates)  # type: ignore[arg-type]
                if is_custom_reflex
                else LlamaServerClient(
                    cfg.server_url,
                    provider=cfg.provider,
                    model_id=cfg.model_id,
                    default_temperature=cfg.temperature,
                    default_top_p=cfg.top_p,
                    default_n_ctx=cfg.n_ctx,
                )
            )
        )
        recorder: RunRecorder | None = None
        game = None
        last_sent_req: dict[str, Any] | None = None
        turns_completed = 0
        reflex_attempts = 0
        last_live_elapsed = -1.0
        pump_stop = threading.Event()
        pump_thread: threading.Thread | None = None

        try:
            if cfg.human_mode:
                server_props = ServerProps(
                    server_url="human://local",
                    model_alias="HUMAN_PLAYER",
                    model_path="human",
                    vision_enabled=False,
                    n_ctx=None,
                    total_slots=None,
                    build_info="human-telemetry",
                    raw_props={"mode": "human"},
                )
            elif is_custom_reflex:
                server_props = ServerProps(
                    server_url="reflex-lab://local",
                    model_alias="REFLEX_LAB (No LLM)",
                    model_path="custom_policy_code",
                    vision_enabled=False,
                    n_ctx=None,
                    total_slots=None,
                    build_info="reflex-lab",
                    raw_props={"mode": "reflex_lab"},
                )
            else:
                assert client is not None
                server_props = client.verify_server()
            recorder = RunRecorder(cfg, server_props)

            if isinstance(client, LlamaServerClient):
                # %% [method:SessionRunner.run.on_io_start:start]
                def on_io_start(entry: dict[str, Any]) -> None:
                    self._emit(
                        {
                            "type": "llm_call_started",
                            "run_id": recorder.run_id,
                            "call_index": entry["call_index"],
                            "call_kind": entry["call_kind"],
                            "timestamp": entry["timestamp"],
                            "request_body": entry["request_body"],
                            "image_names": entry.get("image_names")
                            or extract_image_names_from_request(entry.get("request_body")),
                        }
                    )
                # %% [method:SessionRunner.run.on_io_start:end]

                # %% [method:SessionRunner.run.on_io_complete:start]
                def on_io_complete(entry: dict[str, Any]) -> None:
                    recorder.record_llama_io(entry)
                    self._emit(
                        {
                            "type": "llm_call_completed",
                            "run_id": recorder.run_id,
                            "call_index": entry["call_index"],
                            "call_kind": entry["call_kind"],
                            "timestamp": entry["timestamp"],
                            "latency_s": entry["latency_s"],
                            "status_code": entry["status_code"],
                            "transport_error": entry["transport_error"],
                            "request_body": entry["request_body"],
                            "image_names": entry.get("image_names")
                            or extract_image_names_from_request(entry.get("request_body")),
                            **extract_llm_call_summary(entry),
                        }
                    )
                # %% [method:SessionRunner.run.on_io_complete:end]

                client.set_io_start_logger(on_io_start)
                client.set_io_logger(on_io_complete)
            self.run_id = recorder.run_id

            from gga.game import Game

            game = Game(cfg.game)
            # Generous wall_s cap so local testing never terminates due to slow thinking/inference.
            wall_s = max(7200.0, cfg.play_seconds * 100.0)
            game.initialize({"minutes": cfg.play_seconds / 60.0, "wall_s": wall_s})
            tools = game.tools()

            # %% [method:SessionRunner.run._pump_live_frames:start]
            def _pump_live_frames() -> None:
                last_vframe = -1
                last_clock_emit = 0.0
                last_push = 0.0
                while not pump_stop.is_set() and not self._stop_event.is_set():
                    try:
                        b = getattr(game, "_browser", None)
                        if b is not None and getattr(b, "alive", False):
                            vf = int(getattr(b, "_vframes", -1))
                            ep_f = int(getattr(b, "episode_frame", 0))
                            el_s = float(b.elapsed())
                            jpeg: bytes | None = None
                            pics = getattr(b, "_pictures", None)
                            if isinstance(pics, dict) and vf in pics:
                                jpeg = pics.get(vf)
                            if not jpeg:
                                last = getattr(b, "_last", None)
                                if isinstance(last, tuple) and len(last) == 2 and isinstance(last[1], (bytes, bytearray)):
                                    jpeg = bytes(last[1])
                            now = time.monotonic()
                            if jpeg and (vf != last_vframe or (now - last_push) >= 0.6):
                                last_vframe = vf
                                last_push = now
                                if self.on_live_frame is not None:
                                    self.on_live_frame(jpeg, el_s, ep_f)
                            if (now - last_clock_emit) >= 0.25:
                                last_clock_emit = now
                                rem = max(0.0, cfg.play_seconds - el_s)
                                self._emit(
                                    {
                                        "type": "live_clock",
                                        "run_id": recorder.run_id,
                                        "elapsed_s": round(el_s, 2),
                                        "remaining_s": round(rem, 1),
                                        "episode_frame": ep_f,
                                    }
                                )
                    except Exception:
                        pass
                    pump_stop.wait(0.066)
            # %% [method:SessionRunner.run._pump_live_frames:end]

            if self.on_live_frame is not None:
                pump_thread = threading.Thread(target=_pump_live_frames, name=f"gga-live-{recorder.run_id}", daemon=True)
                pump_thread.start()

            config_payload = {
                "play_seconds": cfg.play_seconds,
                "n_ctx": cfg.n_ctx,
                "max_image_dim": cfg.max_image_dim,
                "clip_max_image_dim": cfg.clip_max_image_dim,
                "max_tokens": cfg.max_tokens,
                "synth_max_tokens": cfg.synth_max_tokens,
                "calib_max_tokens": cfg.calib_max_tokens,
                "coach_max_tokens": cfg.coach_max_tokens,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "max_history_images": cfg.max_history_images,
                "max_history_turns": cfg.max_history_turns,
                "wrap_up_seconds": cfg.wrap_up_seconds,
                "thinking_level": cfg.thinking_level,
                "synthesis_thinking_level": cfg.synthesis_thinking_level,
                "synth_every_turns": cfg.synth_every_turns,
                "blind": cfg.blind,
                "auto_crop": cfg.auto_crop,
                "settle_max_s": cfg.settle_max_s,
                "reflex_window_s": cfg.reflex_window_s,
                "reflex_stagnation_s": cfg.reflex_stagnation_s,
                "reflex_max_window_s": cfg.reflex_max_window_s,
                "turn_step_gap_ms": cfg.turn_step_gap_ms,
                "max_batch_steps": cfg.max_batch_steps,
                "human_mode": cfg.human_mode,
            }

            if cfg.human_mode:
                self.status = "running"
                self._emit(
                    {
                        "type": "session_started",
                        "run_id": recorder.run_id,
                        "game": cfg.game,
                        "game_meta": game_meta,
                        "server_props": server_props.to_dict(),
                        "playbook": None,
                        "config": config_payload,
                    }
                )
                self._emit(
                    {
                        "type": "fsm_state",
                        "run_id": recorder.run_id,
                        "state": "HUMAN",
                        "info": {"human_mode": True, "headless": cfg.headless},
                    }
                )

                tick = 0
                prev_rgb = None
                prev_entry: dict[str, Any] | None = None
                last_engine_emit = 0.0

                while not self._stop_event.is_set() and not game.is_terminal():
                    obs = game.get_observation()
                    is_term = bool(game.is_terminal())
                    tick += 1

                    fd_info: dict[str, Any] | None = None
                    if isinstance(getattr(obs, "image", None), (bytes, bytearray)) and obs.image:
                        cur_rgb = decode_rgb(obs.image)
                        if prev_rgb is not None:
                            md, cf = frame_diff(prev_rgb, cur_rgb)
                            fd_info = {"mean_diff": round(md, 6), "changed_frac": round(cf, 6)}
                        prev_rgb = cur_rgb

                    if self.on_live_frame is None and getattr(obs, "image", None):
                        el_s = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
                        if el_s > last_live_elapsed:
                            last_live_elapsed = el_s
                            self._emit(
                                {
                                    "type": "arcade_frame",
                                    "run_id": recorder.run_id,
                                    "elapsed_s": round(el_s, 2),
                                    "image_b64": _b64(bytes(obs.image)),
                                }
                            )

                    queued_tool = "skip"
                    queued_params: dict[str, Any] = {}
                    dispatched: dict[str, Any] | None = None
                    try:
                        queued_tool, queued_params = self._human_input_queue.get_nowait()
                        dispatched = {"tool": queued_tool, "params": queued_params}
                    except queue.Empty:
                        pass

                    entry = _build_engine_telemetry_entry(
                        tick,
                        obs,
                        is_terminal=is_term,
                        frame_diff_info=fd_info,
                        dispatched_input=dispatched,
                    )
                    transitions = detect_engine_transitions(entry, prev_entry)
                    entry["transitions"] = transitions
                    recorder.record_engine_telemetry(entry)
                    prev_entry = entry

                    now = time.monotonic()
                    if transitions or (now - last_engine_emit) >= 0.25 or tick == 1:
                        last_engine_emit = now
                        self._emit({"type": "engine_tick", "run_id": recorder.run_id, **entry})

                    if self._stop_event.is_set() or is_term:
                        break

                    tool_result = game.handle_tool(queued_tool, queued_params)
                    if queued_tool != "skip":
                        self._emit(
                            {
                                "type": "action_dispatched",
                                "run_id": recorder.run_id,
                                "tool": queued_tool,
                                "params": queued_params,
                                "mode": "human_ui",
                                "tool_result": tool_result,
                                "elapsed_s": float(getattr(obs, "elapsed_s", 0.0) or 0.0),
                                "episode_frame": getattr(obs, "frame", None),
                            }
                        )

                if game.is_terminal() and (prev_entry is None or not prev_entry.get("is_terminal")):
                    try:
                        final_obs = game.get_observation()
                        tick += 1
                        term_entry = _build_engine_telemetry_entry(
                            tick,
                            final_obs,
                            is_terminal=True,
                            frame_diff_info=None,
                        )
                        term_entry["transitions"] = detect_engine_transitions(term_entry, prev_entry)
                        recorder.record_engine_telemetry(term_entry)
                        self._emit({"type": "engine_tick", "run_id": recorder.run_id, **term_entry})
                    except Exception:
                        pass

                final_status = "completed" if (is_custom_reflex and reflex_attempts > 0) else ("stopped" if self._stop_event.is_set() else "completed")
                self.status = final_status
                recorder.finalize(status=final_status)
                self._emit(
                    {
                        "type": "session_ended",
                        "run_id": recorder.run_id,
                        "status": final_status,
                        "turns_completed": 0,
                        "engine_ticks_logged": tick,
                        "summary": None,
                    }
                )
                return {
                    "run_id": recorder.run_id,
                    "status": final_status,
                    "turns_completed": 0,
                    "engine_ticks_logged": tick,
                    "summary": None,
                }

            assert client is not None
            last_tick_emit_t = 0.0

            # %% [method:SessionRunner.run.on_reflex_tick:start]
            def on_reflex_tick(info: dict[str, Any]) -> None:
                nonlocal last_tick_emit_t
                now = time.monotonic()
                if (now - last_tick_emit_t) < 0.18:
                    return
                last_tick_emit_t = now
                self._emit({"type": "reflex_tick", "run_id": recorder.run_id, **info})
            # %% [method:SessionRunner.run.on_reflex_tick:end]

            # %% [method:SessionRunner.run.on_reflex_attempt:start]
            def on_reflex_attempt(outcome: dict[str, Any], pb: dict[str, Any]) -> None:
                nonlocal reflex_attempts
                reflex_attempts += 1
                recorder.record_reflex_attempt(outcome)
                self._emit(
                    {
                        "type": "reflex_attempt_ended",
                        "run_id": recorder.run_id,
                        "outcome": outcome,
                        "playbook": pb,
                    }
                )
                if is_custom_reflex:
                    self._stop_event.set()
            # %% [method:SessionRunner.run.on_reflex_attempt:end]

            # %% [method:SessionRunner.run.on_synthesis:start]
            def on_synthesis(synth_rec: Any, pb: dict[str, Any]) -> None:
                synth_payload = recorder.record_synthesis(synth_rec)
                self._emit(
                    {
                        "type": "memory_updated",
                        "run_id": recorder.run_id,
                        "synthesis": synth_payload,
                        "playbook": pb,
                    }
                )
            # %% [method:SessionRunner.run.on_synthesis:end]

            # %% [method:SessionRunner.run.on_batch_progress:start]
            def on_batch_progress(info: dict[str, Any]) -> None:
                self._emit({"type": "batch_progress", "run_id": recorder.run_id, **info})
            # %% [method:SessionRunner.run.on_batch_progress:end]

            # %% [method:SessionRunner.run.on_batch_complete:start]
            def on_batch_complete(summary_dict: dict[str, Any]) -> None:
                t_idx = int(summary_dict.get("turn_index") or 0)
                if t_idx > 0:
                    recorder.attach_batch_execution(t_idx, summary_dict)
                self._emit(
                    {
                        "type": "batch_completed",
                        "run_id": recorder.run_id,
                        "batch_execution": summary_dict,
                    }
                )
            # %% [method:SessionRunner.run.on_batch_complete:end]

            resume_seed = (
                load_resume_seed(cfg.runs_dir, cfg.resume_from_run, cfg.game)
                if cfg.resume_from_run
                else None
            )
            if resume_seed is not None and isinstance(resume_seed.get("playbook_dict"), dict):
                recorder.meta["latest_playbook"] = copy.deepcopy(resume_seed["playbook_dict"])
                recorder._write_meta()

            agent = LlamaServerAgent(
                client,
                resume_seed=resume_seed,
                skip_synthesis=is_custom_reflex,
                play_seconds=cfg.play_seconds,
                max_image_dim=cfg.max_image_dim,
                clip_max_image_dim=cfg.clip_max_image_dim,
                max_tokens=cfg.max_tokens,
                synth_max_tokens=cfg.synth_max_tokens,
                calib_max_tokens=cfg.calib_max_tokens,
                coach_max_tokens=cfg.coach_max_tokens,
                temperature=cfg.temperature,
                max_history_images=cfg.max_history_images,
                max_history_turns=cfg.max_history_turns,
                wrap_up_seconds=cfg.wrap_up_seconds,
                thinking_level=cfg.thinking_level,
                calib_thinking_level=cfg.calib_thinking_level,
                synthesis_thinking_level=cfg.synthesis_thinking_level,
                auto_crop=cfg.auto_crop,
                settle_max_s=cfg.settle_max_s,
                passive_sample_s=cfg.passive_sample_s,
                observe_realtime_s=cfg.observe_realtime_s,
                observe_sample_every_s=cfg.observe_sample_every_s,
                reflex_window_s=cfg.reflex_window_s,
                reflex_stagnation_s=cfg.reflex_stagnation_s,
                reflex_max_window_s=cfg.reflex_max_window_s,
                turn_step_gap_ms=cfg.turn_step_gap_ms,
                max_batch_steps=cfg.max_batch_steps,
                save_calib_image_cb=recorder.record_named_image,
                on_fsm_state_cb=lambda st, info: self._emit(
                    {
                        "type": "fsm_state",
                        "run_id": recorder.run_id,
                        "state": st,
                        "info": info,
                    }
                ),
                on_calibration_cb=lambda cal: (
                    recorder.record_calibration(cal.to_dict()),
                    self._emit(
                        {
                            "type": "calibration_ready",
                            "run_id": recorder.run_id,
                            "calibration": cal.to_dict(),
                        }
                    ),
                ),
                on_strategy_cb=lambda strat, pb: self._emit(
                    {
                        "type": "strategy_updated",
                        "run_id": recorder.run_id,
                        "strategy": strat,
                        "playbook": pb,
                    }
                ),
                on_reflex_attempt_cb=on_reflex_attempt,
                on_reflex_tick_cb=on_reflex_tick,
                on_synthesis_cb=on_synthesis,
                on_batch_progress_cb=on_batch_progress,
                on_batch_complete_cb=on_batch_complete,
            )

            self.status = "running"
            self._emit(
                {
                    "type": "session_started",
                    "run_id": recorder.run_id,
                    "game": cfg.game,
                    "game_meta": game_meta,
                    "server_props": server_props.to_dict(),
                    "resume_from_run": cfg.resume_from_run,
                    "playbook": agent.playbook.to_dict(),
                    "config": config_payload,
                }
            )

            ai_engine_tick = 0
            prev_ai_engine_entry: dict[str, Any] | None = None
            last_ai_engine_emit = 0.0
            deferred_synth_trigger: str | None = None

            # %% [method:SessionRunner.run._run_synthesis_now:start]
            def _run_synthesis_now(trigger: str) -> None:
                self._synth_requested.clear()
                self._emit(
                    {
                        "type": "synthesis_started",
                        "run_id": recorder.run_id,
                        "trigger": trigger,
                        "thinking_level": cfg.synthesis_thinking_level,
                        "after_turn": turns_completed,
                    }
                )
                synth_record = agent.run_synthesis(trigger=trigger)
                synth_payload = recorder.record_synthesis(synth_record)
                self._emit(
                    {
                        "type": "memory_updated",
                        "run_id": recorder.run_id,
                        "synthesis": synth_payload,
                        "playbook": agent.playbook.to_dict(),
                    }
                )
            # %% [method:SessionRunner.run._run_synthesis_now:end]

            while not self._stop_event.is_set() and not game.is_terminal():
                obs = game.get_observation()
                is_term = bool(game.is_terminal())
                ai_engine_tick += 1
                ai_entry = _build_engine_telemetry_entry(
                    ai_engine_tick,
                    obs,
                    is_terminal=is_term,
                    frame_diff_info=None,
                )
                ai_transitions = detect_engine_transitions(ai_entry, prev_ai_engine_entry)
                ai_entry["transitions"] = ai_transitions
                recorder.record_engine_telemetry(ai_entry)
                prev_ai_engine_entry = ai_entry
                now_eng = time.monotonic()
                if ai_transitions or (now_eng - last_ai_engine_emit) >= 0.5 or ai_engine_tick == 1:
                    self._emit({"type": "engine_tick", "run_id": recorder.run_id, **ai_entry})

                if self._stop_event.is_set() or is_term:
                    break
                if cfg.blind:
                    obs = strip_blind_info(obs)

                if self.on_live_frame is None:
                    batch = list(getattr(obs, "history", []) or []) + list(getattr(obs, "frames", []) or [])
                    if not batch and obs.image:
                        batch = [(obs.elapsed_s, obs.image)]
                    for f_elapsed, f_jpeg in batch:
                        if f_elapsed > last_live_elapsed and f_jpeg:
                            last_live_elapsed = f_elapsed
                            self._emit(
                                {
                                    "type": "arcade_frame",
                                    "run_id": recorder.run_id,
                                    "elapsed_s": round(f_elapsed, 2),
                                    "image_b64": _b64(f_jpeg),
                                }
                            )

                last_sent_req = None

                # %% [method:SessionRunner.run.on_req_ready:start]
                def on_req_ready(req: dict[str, Any]) -> None:
                    nonlocal last_sent_req
                    last_sent_req = req
                    recorder.record_named_image(f"turn_{req['turn_index']:04d}_sent.jpg", req["sent_jpeg_bytes"])
                    self._emit(
                        {
                            "type": "turn_started",
                            "run_id": recorder.run_id,
                            "turn_index": req["turn_index"],
                            "elapsed_s": req["elapsed_s"],
                            "episode_frame": req["episode_frame"],
                            "remaining_s": req["remaining_s"],
                            "viewport": req["viewport"],
                            "content_box": req["content_box"],
                            "raw_image_bytes": len(req["raw_jpeg_bytes"]),
                            "sent_image_bytes": len(req["sent_jpeg_bytes"]),
                            "sent_image_size": req["sent_image_size"],
                            "raw_image_b64": _b64(req["raw_jpeg_bytes"]),
                            "sent_image_b64": _b64(req["sent_jpeg_bytes"]),
                            "system_prompt": req["system_prompt"],
                            "latest_message_role": req["latest_message_role"],
                            "latest_message_text": req["latest_message_text"],
                            "history_turns_sent": req["history_turns_sent"],
                            "history_images_sent": req["history_images_sent"],
                            "wrap_up_active": req["wrap_up_active"],
                            "thinking_level": req["thinking_level"],
                            "playbook_version": req["playbook_version"],
                            "messages_redacted": req["messages_redacted"],
                            "obs_state": req["obs_state"],
                        }
                    )
                # %% [method:SessionRunner.run.on_req_ready:end]

                action, telemetry = agent.step_with_telemetry(obs, tools, on_request_ready=on_req_ready)
                if self._stop_event.is_set():
                    break

                if action.tool != "skip":
                    meta = getattr(action, "meta", None) or {}
                    self._emit(
                        {
                            "type": "action_dispatched",
                            "run_id": recorder.run_id,
                            "tool": action.tool,
                            "params": action.params,
                            "normalized_params": meta.get("normalized_params"),
                            "mode": meta.get("mode", "turn"),
                            "hal": meta.get("hal"),
                            "elapsed_s": float(getattr(obs, "elapsed_s", 0.0) or 0.0),
                            "episode_frame": obs.frame,
                        }
                    )

                tool_result = game.handle_tool(action.tool, action.params)
                if not isinstance(tool_result, dict):
                    raise ToolExecutionError(
                        f"game.handle_tool returned non-dict result: {tool_result!r}",
                        details={
                            "turn_index": telemetry.turn_index if telemetry else turns_completed,
                            "tool": action.tool,
                            "params": action.params,
                        },
                    )
                if not tool_result.get("ok") and not game.is_terminal():
                    raise ToolExecutionError(
                        f"Game refused tool '{action.tool}': {tool_result.get('error')}",
                        details={
                            "turn_index": telemetry.turn_index if telemetry else turns_completed,
                            "tool": action.tool,
                            "params": action.params,
                            "tool_result": tool_result,
                        },
                    )

                if telemetry is None:
                    # Deliberate protocol wait tick (e.g. SettleGate / Observe / Turn batch / Reflex hold)
                    if (
                        deferred_synth_trigger is not None
                        and not agent.turn_queue.active
                        and not self._stop_event.is_set()
                        and not game.is_terminal()
                    ):
                        trig = deferred_synth_trigger
                        deferred_synth_trigger = None
                        _run_synthesis_now(trig)
                    continue

                record = recorder.record_turn(telemetry, tool_result)
                turns_completed = telemetry.turn_index
                self._emit(
                    {
                        "type": "turn_completed",
                        "run_id": recorder.run_id,
                        "record": record,
                        "playbook": agent.playbook.to_dict(),
                        "raw_image_b64": _b64(telemetry.raw_jpeg_bytes),
                        "sent_image_b64": _b64(telemetry.sent_jpeg_bytes),
                    }
                )

                periodic_due = cfg.synth_every_turns > 0 and turns_completed % cfg.synth_every_turns == 0
                manual_due = self._synth_requested.is_set()
                if (periodic_due or manual_due) and not self._stop_event.is_set() and not game.is_terminal():
                    trigger = "manual" if manual_due else f"periodic_every_{cfg.synth_every_turns}"
                    if agent.turn_queue.active:
                        deferred_synth_trigger = trigger
                    else:
                        _run_synthesis_now(trigger)

            summary: dict[str, Any] | None = None
            if not self._stop_event.is_set() and not is_custom_reflex and (turns_completed > 0 or reflex_attempts > 0):
                final_obs = game.get_observation()
                summary = agent.summarize_episode(final_obs)
                final_jpeg = summary.pop("final_sent_jpeg", None)
                if isinstance(final_jpeg, (bytes, bytearray)) and final_jpeg:
                    summary["final_image"] = recorder.record_summary_image(bytes(final_jpeg))

            final_status = "completed" if (is_custom_reflex and reflex_attempts > 0) else ("stopped" if self._stop_event.is_set() else "completed")
            self.status = final_status
            recorder.finalize(status=final_status, summary=summary)
            self._emit(
                {
                    "type": "session_ended",
                    "run_id": recorder.run_id,
                    "status": final_status,
                    "turns_completed": turns_completed,
                    "summary": summary,
                }
            )
            return {
                "run_id": recorder.run_id,
                "status": final_status,
                "turns_completed": turns_completed,
                "summary": summary,
            }

        except GGAFailClosedError as exc:
            err_payload = {
                **exc.to_dict(),
                "traceback": traceback.format_exc(),
            }
            self.status = "failed"
            self.last_error = err_payload
            if recorder is not None:
                turn_idx = last_sent_req["turn_index"] if last_sent_req else turns_completed + 1
                recorder.record_failure(
                    turn_index=turn_idx,
                    error_payload=err_payload,
                    raw_jpeg_bytes=last_sent_req["raw_jpeg_bytes"] if last_sent_req else None,
                    sent_jpeg_bytes=last_sent_req["sent_jpeg_bytes"] if last_sent_req else None,
                )
                recorder.finalize(status="failed", error=err_payload)
            self._emit(
                {
                    "type": "session_error",
                    "run_id": recorder.run_id if recorder else None,
                    "error": err_payload,
                }
            )
            return {"run_id": recorder.run_id if recorder else None, "status": "failed", "error": err_payload}

        except Exception as exc:
            err_payload = {
                "error_type": type(exc).__name__,
                "stage": "unexpected",
                "message": str(exc),
                "details": {},
                "traceback": traceback.format_exc(),
            }
            self.status = "failed"
            self.last_error = err_payload
            if recorder is not None:
                turn_idx = last_sent_req["turn_index"] if last_sent_req else turns_completed + 1
                recorder.record_failure(
                    turn_index=turn_idx,
                    error_payload=err_payload,
                    raw_jpeg_bytes=last_sent_req["raw_jpeg_bytes"] if last_sent_req else None,
                    sent_jpeg_bytes=last_sent_req["sent_jpeg_bytes"] if last_sent_req else None,
                )
                recorder.finalize(status="failed", error=err_payload)
            self._emit(
                {
                    "type": "session_error",
                    "run_id": recorder.run_id if recorder else None,
                    "error": err_payload,
                }
            )
            return {"run_id": recorder.run_id if recorder else None, "status": "failed", "error": err_payload}

        finally:
            pump_stop.set()
            if pump_thread is not None:
                pump_thread.join(timeout=2.0)
            if game is not None:
                try:
                    game.stop()
                except Exception:
                    pass
            if client is not None:
                client.close()
    # %% [method:SessionRunner.run:end]
