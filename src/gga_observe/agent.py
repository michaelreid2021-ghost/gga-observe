"""Pluggable StarterAgent for gga-observe.

This minimal working agent sends the current frame + available GGA tool specs to
any OpenAI-compatible VLM server (llama-server, LM Studio, SGLang, vLLM) so all
observability UI tabs work out of the box.

Replace the `# PLACEHOLDER HOOK` methods below — or wrap your existing Kaggle
`Agent.step(obs, tools) -> Action` class — as described in PLUG_IN_YOUR_AGENT.md.
"""
from __future__ import annotations

import base64
import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .config import thinking_level_to_template_kwargs
from .errors import ActionParseError
from .image_utils import decode_rgb, encode_rgb_jpeg
from .llama_client import LlamaServerClient

RequestReadyCB = Callable[[dict[str, Any]], None]


@dataclass
class PlaybookState:
    """Generic container shown in the UI's Memory / Playbook tab."""

    version: int = 0
    notes: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "confirmed_mechanics": list(self.notes),
            "winning_tactics": [],
            "avoid_mistakes": [],
            "open_hypotheses": [],
            "retired_assumptions": [],
            "unmerged_notes": [],
            "attempt_history": [],
            "best_attempt": None,
            "active_strategy": None,
            "summary": dict(self.summary),
        }


@dataclass
class SynthesisRecord:
    """Generic memory-update record stored by RunRecorder and rendered in the UI."""

    trigger: str
    after_turn: int
    thinking_level: str
    latency_s: float
    usage: dict[str, Any]
    timings: dict[str, Any]
    playbook_after: dict[str, Any]
    reasoning_content: str | None = None
    raw_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    images_sent: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger": self.trigger,
            "after_turn": self.after_turn,
            "thinking_level": self.thinking_level,
            "latency_s": round(self.latency_s, 3),
            "usage": dict(self.usage),
            "timings": dict(self.timings),
            "playbook_after": copy.deepcopy(self.playbook_after),
            "reasoning_content": self.reasoning_content,
            "raw_content": self.raw_content,
            "tool_calls": copy.deepcopy(self.tool_calls),
            "images_sent": self.images_sent,
            "error": self.error,
        }


@dataclass
class TurnTelemetry:
    """Per-turn telemetry consumed by RunRecorder and broadcast to the live UI."""

    turn_index: int
    elapsed_s: float
    episode_frame: int | None
    remaining_s: float | None
    viewport_width: int
    viewport_height: int
    content_box: tuple[int, int, int, int]
    raw_jpeg_bytes: bytes
    sent_jpeg_bytes: bytes
    sent_image_size: tuple[int, int]
    system_prompt: str
    latest_message_text: str
    latest_message_role: str
    history_turns_sent: int
    history_images_sent: int
    wrap_up_active: bool
    thinking_level: str
    playbook_version: int
    note_taken: dict[str, Any] | None
    request_messages_redacted: list[dict[str, Any]]
    last_action_from_obs: dict[str, Any]
    tool_name: str
    tool_params: dict[str, Any]
    tool_call_id: str | None
    reasoning_content: str | None
    assistant_content: str | None
    raw_tool_calls: list[dict[str, Any]]
    latency_s: float
    usage: dict[str, Any]
    timings: dict[str, Any]
    finish_reason: str | None
    obs_state: dict[str, Any] = field(default_factory=dict)
    fsm_state: str = "STARTER"


class _IdleQueue:
    """Placeholder matching the runner's optional multi-step queue check."""

    active: bool = False


class StarterAgent:
    """Minimal reference GGA agent with explicit placeholder hooks.

    Keep all gameplay logic inside `step(obs, tools) -> Action` so your agent
    stays 100% portable to Kaggle's `GGAInferenceServer`.
    """

    def __init__(
        self,
        client: LlamaServerClient,
        *,
        max_image_dim: int = 768,
        max_tokens: int = 1024,
        temperature: float | None = None,
        thinking_level: str = "low",
        synthesis_thinking_level: str = "low",
        on_fsm_state_cb: Callable[[str, dict[str, Any]], None] | None = None,
        save_calib_image_cb: Callable[[str, bytes], Any] | None = None,
        on_calibration_cb: Callable[[Any], None] | None = None,
        on_strategy_cb: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        on_reflex_attempt_cb: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        on_reflex_tick_cb: Callable[[dict[str, Any]], None] | None = None,
        on_synthesis_cb: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        on_batch_progress_cb: Callable[[dict[str, Any]], None] | None = None,
        on_batch_complete_cb: Callable[[dict[str, Any]], None] | None = None,
        **_: Any,
    ) -> None:
        self.client = client
        self.max_image_dim = int(max_image_dim)
        self.max_tokens = int(max_tokens)
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.synthesis_thinking_level = synthesis_thinking_level
        self.chat_template_kwargs = thinking_level_to_template_kwargs(thinking_level)

        self.on_fsm_state_cb = on_fsm_state_cb
        self.save_calib_image_cb = save_calib_image_cb
        self.on_calibration_cb = on_calibration_cb
        self.on_strategy_cb = on_strategy_cb
        self.on_reflex_attempt_cb = on_reflex_attempt_cb
        self.on_reflex_tick_cb = on_reflex_tick_cb
        self.on_synthesis_cb = on_synthesis_cb
        self.on_batch_progress_cb = on_batch_progress_cb
        self.on_batch_complete_cb = on_batch_complete_cb

        self.playbook = PlaybookState()
        self.turn_queue = _IdleQueue()
        self.turn_index = 0
        self.last_elapsed = -1.0
        self.fsm_state = "STARTER"

    # ── PLACEHOLDER HOOKS (plug in your own techniques here) ────────────────

    def preprocess_frame(self, raw_rgb: np.ndarray, obs: Any) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """# PLACEHOLDER HOOK: crop, overlay grids, composite motion frames, etc."""
        del obs
        h, w = raw_rgb.shape[:2]
        return raw_rgb, (0, 0, w, h)

    def update_perception(self, processed_rgb: np.ndarray, obs: Any) -> dict[str, Any]:
        """# PLACEHOLDER HOOK: run object/HUD tracking, novelty detection, etc."""
        del processed_rgb, obs
        return {}

    def build_system_prompt(self, width: int, height: int) -> str:
        """# PLACEHOLDER HOOK: replace with your own system instructions."""
        return (
            "You are playing a browser game through tool calls. "
            f"Viewport size is {width}x{height} pixels. "
            "Observe the current screenshot and call exactly one tool to act."
        )

    def build_openai_tools(self, gga_tools: list[Any]) -> list[dict[str, Any]]:
        """Convert GGA ToolSpec objects into OpenAI function-calling schemas."""
        out: list[dict[str, Any]] = []
        for t in gga_tools:
            if isinstance(t, dict):
                name = t.get("name", "")
                desc = t.get("description", "")
                params = t.get("parameters") or {"type": "object", "properties": {}}
            else:
                name = getattr(t, "name", "")
                desc = getattr(t, "description", "")
                params = getattr(t, "parameters", None) or {"type": "object", "properties": {}}
            if name:
                out.append(
                    {
                        "type": "function",
                        "function": {"name": name, "description": desc, "parameters": params},
                    }
                )
        return out

    def run_synthesis(self, trigger: str = "manual") -> SynthesisRecord:
        """# PLACEHOLDER HOOK: summarize history/playbook when triggered by the UI."""
        self.playbook.version += 1
        self.playbook.summary = {"last_trigger": trigger, "after_turn": self.turn_index}
        return SynthesisRecord(
            trigger=trigger,
            after_turn=self.turn_index,
            thinking_level=self.synthesis_thinking_level,
            latency_s=0.0,
            usage={},
            timings={},
            playbook_after=self.playbook.to_dict(),
            reasoning_content="Placeholder synthesis hook — implement your own memory updater here.",
        )

    def summarize_episode(self, final_obs: Any) -> dict[str, Any]:
        """# PLACEHOLDER HOOK: build an end-of-episode summary."""
        raw_jpeg = bytes(getattr(final_obs, "image", b"") or b"")
        return {
            "turns_completed": self.turn_index,
            "playbook_version": self.playbook.version,
            "final_sent_jpeg": raw_jpeg if raw_jpeg else None,
            "note": "Episode finished (StarterAgent placeholder summary).",
        }

    # ── CANONICAL KAGGLE & HARNESS ENTRY POINTS ─────────────────────────────

    def step(self, obs: Any, tools: list[Any]) -> Any:
        """Kaggle-compatible `Agent.step(obs, tools) -> Action` entry point."""
        action, _ = self.step_with_telemetry(obs, tools)
        return action

    def step_with_telemetry(
        self,
        obs: Any,
        tools: list[Any],
        *,
        on_request_ready: RequestReadyCB | None = None,
    ) -> tuple[Any, TurnTelemetry | None]:
        from gga.protocol import Action, validate as gga_validate

        info = getattr(obs, "info", {}) or {}
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
        description = str(info.get("description") or "")
        controls = str(info.get("controls") or "")
        remaining_s = info.get("remaining_s")
        elapsed_s = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        obs_frame = getattr(obs, "frame", None)
        raw_jpeg = bytes(obs.image)

        raw_rgb = decode_rgb(raw_jpeg)
        if width <= 0 or height <= 0:
            height, width = raw_rgb.shape[:2]
        processed_rgb, content_box = self.preprocess_frame(raw_rgb, obs)
        perception_state = self.update_perception(processed_rgb, obs)
        sent_jpeg, sent_size = encode_rgb_jpeg(processed_rgb, max_image_dim=self.max_image_dim)

        self.turn_index += 1
        if self.on_fsm_state_cb is not None and self.turn_index == 1:
            self.on_fsm_state_cb(self.fsm_state, {"agent": "StarterAgent"})

        sys_prompt = self.build_system_prompt(width, height)
        user_text = (
            f"Game: {description}\n"
            f"Controls: {controls}\n"
            f"t={elapsed_s:.1f}s | remaining={remaining_s}s\n"
            "Choose one tool call to play the next step."
        )
        b64 = base64.b64encode(sent_jpeg).decode("ascii")
        img_url = f"data:image/jpeg;base64,{b64}"
        img_name = f"turn_{self.turn_index:04d}_sent.jpg"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            },
        ]
        openai_tools = self.build_openai_tools(tools)
        obs_state = {
            "elapsed_s": elapsed_s,
            "frame": obs_frame,
            "perception": perception_state,
        }

        if on_request_ready is not None:
            on_request_ready(
                {
                    "turn_index": self.turn_index,
                    "elapsed_s": elapsed_s,
                    "episode_frame": obs_frame,
                    "remaining_s": remaining_s,
                    "viewport": {"width": width, "height": height},
                    "content_box": list(content_box),
                    "raw_jpeg_bytes": raw_jpeg,
                    "sent_jpeg_bytes": sent_jpeg,
                    "sent_image_size": list(sent_size),
                    "system_prompt": sys_prompt,
                    "latest_message_role": "user",
                    "latest_message_text": user_text,
                    "history_turns_sent": 0,
                    "history_images_sent": 1,
                    "wrap_up_active": False,
                    "thinking_level": self.thinking_level,
                    "playbook_version": self.playbook.version,
                    "messages_redacted": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image_ref", "name": img_name}]},
                    ],
                    "obs_state": obs_state,
                }
            )

        llm_resp = self.client.chat_completion(
            messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            tools=openai_tools or None,
            tool_choice="required" if openai_tools else None,
            chat_template_kwargs=self.chat_template_kwargs,
            call_kind="starter_turn",
            image_url_to_name={img_url: img_name},
        )

        if not llm_resp.tool_calls:
            tool_name = "skip"
            tool_params: dict[str, Any] = {}
            tc_id = None
        else:
            tc = llm_resp.tool_calls[0]
            tc_id = tc.get("id")
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "skip")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                tool_params = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    tool_params = json.loads(raw_args)
                except Exception as exc:
                    raise ActionParseError(f"Invalid JSON arguments for {tool_name}: {exc}") from exc
            else:
                tool_params = {}
            tool_params = gga_validate(tool_name, tool_params, width, height)

        action = Action(tool_name, tool_params, meta={"mode": "starter_turn", "latency_s": llm_resp.latency_s})
        telemetry = TurnTelemetry(
            turn_index=self.turn_index,
            elapsed_s=elapsed_s,
            episode_frame=obs_frame,
            remaining_s=remaining_s,
            viewport_width=width,
            viewport_height=height,
            content_box=content_box,
            raw_jpeg_bytes=raw_jpeg,
            sent_jpeg_bytes=sent_jpeg,
            sent_image_size=sent_size,
            system_prompt=sys_prompt,
            latest_message_text=user_text,
            latest_message_role="user",
            history_turns_sent=0,
            history_images_sent=1,
            wrap_up_active=False,
            thinking_level=self.thinking_level,
            playbook_version=self.playbook.version,
            note_taken=None,
            request_messages_redacted=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image_ref", "name": img_name}]},
            ],
            last_action_from_obs=dict(getattr(obs, "last_action", {}) or {}),
            tool_name=tool_name,
            tool_params=tool_params,
            tool_call_id=tc_id,
            reasoning_content=llm_resp.reasoning_content,
            assistant_content=llm_resp.content,
            raw_tool_calls=list(llm_resp.tool_calls or []),
            latency_s=llm_resp.latency_s,
            usage=dict(llm_resp.usage or {}),
            timings=dict(llm_resp.timings or {}),
            finish_reason=llm_resp.finish_reason,
            obs_state=obs_state,
            fsm_state=self.fsm_state,
        )
        self.last_elapsed = elapsed_s
        return action, telemetry


# Backwards-compatible alias for the runner/server modules.
LlamaServerAgent = StarterAgent
