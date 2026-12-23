"""Fail-closed configuration and GGA harness discovery."""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigValidationError
from .llama_client import DEFAULT_TEMPERATURE, DEFAULT_TOP_P, PROVIDERS

SERVER_ENDPOINTS: tuple[dict[str, str], ...] = (
    {
        "id": "llama_server",
        "label": "llama-server (:8080)",
        "url": "http://127.0.0.1:8080",
    },
    {
        "id": "sglang_vllm",
        "label": "SGLang / vLLM (:8782)",
        "url": "http://127.0.0.1:8782",
    },
    {
        "id": "lmstudio",
        "label": "LM Studio (:1234)",
        "url": "http://127.0.0.1:1234",
    },
)
DEFAULT_SERVER_URL = SERVER_ENDPOINTS[0]["url"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
THINKING_LEVELS = ("off", "low", "medium", "high", "xhigh")


def thinking_level_to_template_kwargs(level: str) -> dict[str, Any]:
    """Convert a validated thinking level into Qwen3.8 chat_template_kwargs."""
    if level == "off":
        return {"enable_thinking": False}
    if level in ("low", "medium", "high", "xhigh"):
        return {"enable_thinking": True, "reasoning_effort": level}
    raise ConfigValidationError(
        f"Invalid thinking_level {level!r}; expected one of {THINKING_LEVELS}",
        details={"thinking_level": level, "allowed": list(THINKING_LEVELS)},
    )

MOTION_SNIPPET_SPEC: dict[str, Any] = {
    "motion_snippets": False,
    "motion_snippet_s": 2.0,
    "motion_snippet_fps": 6.0,
}
_motion_snippet_state: dict[str, Any] = dict(MOTION_SNIPPET_SPEC)


def set_motion_toggles(**values: Any) -> dict[str, Any]:
    """Validate and store motion-snippet interface toggles; returns the active state."""
    for key in values:
        if key not in MOTION_SNIPPET_SPEC:
            raise ConfigValidationError(
                f"Unknown motion toggle {key!r}; expected one of {sorted(MOTION_SNIPPET_SPEC)}",
                details={"key": key, "allowed": sorted(MOTION_SNIPPET_SPEC)},
            )
    if "motion_snippets" in values:
        _motion_snippet_state["motion_snippets"] = bool(values["motion_snippets"])
    if "motion_snippet_s" in values:
        s_val = float(values["motion_snippet_s"])
        if not math.isfinite(s_val) or s_val <= 0:
            raise ConfigValidationError(
                f"motion_snippet_s must be a positive finite number, got {values['motion_snippet_s']!r}",
                details={"motion_snippet_s": values["motion_snippet_s"]},
            )
        _motion_snippet_state["motion_snippet_s"] = s_val
    if "motion_snippet_fps" in values:
        fps_val = float(values["motion_snippet_fps"])
        if not math.isfinite(fps_val) or not (0.25 <= fps_val <= 30.0):
            raise ConfigValidationError(
                f"motion_snippet_fps must be a finite number in [0.25, 30], got {values['motion_snippet_fps']!r}",
                details={"motion_snippet_fps": values["motion_snippet_fps"]},
            )
        _motion_snippet_state["motion_snippet_fps"] = fps_val
    if "motion_style" in values:
        style_val = str(values["motion_style"])
        if style_val not in ("trails", "tint", "both"):
            raise ConfigValidationError(
                f"motion_style must be one of ('trails', 'tint', 'both'), got {values['motion_style']!r}",
                details={"motion_style": values["motion_style"]},
            )
        _motion_snippet_state["motion_style"] = style_val
    if "motion_direction" in values:
        dir_val = str(values["motion_direction"])
        if dir_val not in ("forward", "reverse"):
            raise ConfigValidationError(
                f"motion_direction must be one of ('forward', 'reverse'), got {values['motion_direction']!r}",
                details={"motion_direction": values["motion_direction"]},
            )
        _motion_snippet_state["motion_direction"] = dir_val
    if "motion_trail_opacity" in values:
        op_val = float(values["motion_trail_opacity"])
        if not math.isfinite(op_val) or not (0.1 <= op_val <= 1.0):
            raise ConfigValidationError(
                f"motion_trail_opacity must be a finite number in [0.1, 1.0], got {values['motion_trail_opacity']!r}",
                details={"motion_trail_opacity": values["motion_trail_opacity"]},
            )
        _motion_snippet_state["motion_trail_opacity"] = op_val
    if "motion_dual_calibration" in values:
        _motion_snippet_state["motion_dual_calibration"] = bool(values["motion_dual_calibration"])
    return get_motion_toggles()


def get_motion_toggles() -> dict[str, Any]:
    """Return a copy of the currently active motion-snippet interface toggles."""
    return dict(_motion_snippet_state)


def discover_harness_root(search_dir: Path | None = None) -> Path:
    """Locate the directory containing gga/protocol.py and games.json, or fail closed."""
    if search_dir is not None:
        base = search_dir
    elif os.environ.get("GGA_ROOT"):
        base = Path(os.environ["GGA_ROOT"]).expanduser().resolve()
    else:
        base = DEFAULT_DATA_DIR
    if not base.exists():
        raise ConfigValidationError(
            f"GGA data directory does not exist: {base}",
            details={"search_dir": str(base)},
        )
    matches = sorted(base.rglob("gga/protocol.py"))
    if not matches:
        raise ConfigValidationError(
            f"Could not find gga/protocol.py under {base}",
            details={"search_dir": str(base)},
        )
    root = matches[0].parents[1]
    if not (root / "games.json").is_file():
        raise ConfigValidationError(
            f"Found gga/protocol.py at {matches[0]}, but games.json is missing in {root}",
            details={"harness_root": str(root)},
        )
    return root

def load_available_games(harness_root: Path) -> dict[str, dict[str, Any]]:
    games_path = harness_root / "games.json"
    if not games_path.is_file():
        raise ConfigValidationError(
            f"games.json not found at {games_path}",
            details={"games_path": str(games_path)},
        )
    try:
        raw = json.loads(games_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigValidationError(
            f"Failed to parse games.json at {games_path}: {exc}",
            details={"games_path": str(games_path)},
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("games"), dict) or not raw["games"]:
        raise ConfigValidationError(
            f"games.json at {games_path} is missing a non-empty 'games' mapping",
            details={"games_path": str(games_path)},
        )
    return raw["games"]


# placeholder-guard


def ensure_harness_on_path(harness_root: Path) -> None:
    """Add harness_root to sys.path and set GGA_ROOT/GGA_HEADLESS."""
    root_str = str(harness_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    os.environ["GGA_ROOT"] = root_str


@dataclass(frozen=True, slots=True)
class RunConfig:
    game: str
    server_url: str = DEFAULT_SERVER_URL
    provider: str = "llama_server"
    model_id: str | None = None
    n_ctx: int = 500000
    play_seconds: float = 1800.0
    max_image_dim: int = 768
    clip_max_image_dim: int = 768
    max_tokens: int = 2048
    synth_max_tokens: int = 16384
    calib_max_tokens: int = 16384
    coach_max_tokens: int = 16384
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_history_images: int = 8
    max_history_turns: int = 24
    wrap_up_seconds: float = 120.0
    thinking_level: str = "low"
    calib_thinking_level: str = "medium"
    synthesis_thinking_level: str = "medium"
    synth_every_turns: int = 5
    blind: bool = True
    auto_crop: bool = True
    settle_max_s: float = 2.5
    passive_sample_s: tuple[float, float] = (1.0, 3.0)
    observe_realtime_s: float = 30.0
    observe_sample_every_s: float = 0.4
    reflex_window_s: float = 35.0
    reflex_stagnation_s: float = 18.0
    reflex_max_window_s: float = 180.0
    motion_snippets: bool = True
    motion_snippet_s: float = 2.0
    motion_snippet_fps: float = 6.0
    motion_style: str = "trails"
    motion_direction: str = "forward"
    motion_trail_opacity: float = 0.65
    motion_dual_calibration: bool = False
    turn_step_gap_ms: int | None = None
    max_batch_steps: int = 20
    human_mode: bool = False
    headless: bool = True
    harness_root: Path | None = None
    resume_from_run: str | None = None
    custom_policy_code: str | None = None
    custom_entity_updates: dict[str, Any] | None = None
    runs_dir: Path = DEFAULT_RUNS_DIR
    # %% [method:RunConfig.validate:start]
    def validate(self) -> "RunConfig":
        if not isinstance(self.server_url, str) or not self.server_url.strip().startswith(("http://", "https://")):
            raise ConfigValidationError(
                f"server_url must be an http(s):// URL, got {self.server_url!r}",
                details={"server_url": self.server_url},
            )
        server_url = self.server_url.strip().rstrip("/")

        if not isinstance(self.provider, str) or self.provider not in PROVIDERS:
            raise ConfigValidationError(
                f"provider must be one of {list(PROVIDERS)}, got {self.provider!r}",
                details={"provider": self.provider, "allowed": list(PROVIDERS)},
            )

        model_id: str | None = None
        if self.model_id is not None:
            if not isinstance(self.model_id, str) or not self.model_id.strip():
                raise ConfigValidationError(
                    f"model_id must be None or a non-empty string, got {self.model_id!r}",
                    details={"model_id": self.model_id},
                )
            if self.provider != "lmstudio":
                raise ConfigValidationError(
                    "model_id is only valid with provider='lmstudio'",
                    details={"provider": self.provider, "model_id": self.model_id},
                )
            model_id = self.model_id.strip()

        if not isinstance(self.play_seconds, (int, float)) or isinstance(self.play_seconds, bool) or not math.isfinite(self.play_seconds) or self.play_seconds <= 0:
            raise ConfigValidationError(
                f"play_seconds must be a positive finite number, got {self.play_seconds!r}",
                details={"play_seconds": self.play_seconds},
            )

        if isinstance(self.n_ctx, bool) or not isinstance(self.n_ctx, int) or self.n_ctx < 1024:
            raise ConfigValidationError(
                f"n_ctx must be an integer >= 1024, got {self.n_ctx!r}",
                details={"n_ctx": self.n_ctx},
            )

        if not isinstance(self.max_image_dim, int) or isinstance(self.max_image_dim, bool) or self.max_image_dim < 64:
            raise ConfigValidationError(
                f"max_image_dim must be an integer >= 64, got {self.max_image_dim!r}",
                details={"max_image_dim": self.max_image_dim},
            )

        if not isinstance(self.clip_max_image_dim, int) or isinstance(self.clip_max_image_dim, bool) or self.clip_max_image_dim < 64:
            raise ConfigValidationError(
                f"clip_max_image_dim must be an integer >= 64, got {self.clip_max_image_dim!r}",
                details={"clip_max_image_dim": self.clip_max_image_dim},
            )

        if not isinstance(self.max_tokens, int) or isinstance(self.max_tokens, bool) or self.max_tokens < 16:
            raise ConfigValidationError(
                f"max_tokens must be an integer >= 16, got {self.max_tokens!r}",
                details={"max_tokens": self.max_tokens},
            )

        if not isinstance(self.synth_max_tokens, int) or isinstance(self.synth_max_tokens, bool) or self.synth_max_tokens < 128:
            raise ConfigValidationError(
                f"synth_max_tokens must be an integer >= 128, got {self.synth_max_tokens!r}",
                details={"synth_max_tokens": self.synth_max_tokens},
            )

        if not isinstance(self.calib_max_tokens, int) or isinstance(self.calib_max_tokens, bool) or self.calib_max_tokens < 128:
            raise ConfigValidationError(
                f"calib_max_tokens must be an integer >= 128, got {self.calib_max_tokens!r}",
                details={"calib_max_tokens": self.calib_max_tokens},
            )

        if not isinstance(self.coach_max_tokens, int) or isinstance(self.coach_max_tokens, bool) or self.coach_max_tokens < 128:
            raise ConfigValidationError(
                f"coach_max_tokens must be an integer >= 128, got {self.coach_max_tokens!r}",
                details={"coach_max_tokens": self.coach_max_tokens},
            )

        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool) or not math.isfinite(self.temperature) or self.temperature < 0:
            raise ConfigValidationError(
                f"temperature must be >= 0, got {self.temperature!r}",
                details={"temperature": self.temperature},
            )

        if not isinstance(self.top_p, (int, float)) or isinstance(self.top_p, bool) or not (0.0 <= float(self.top_p) <= 1.0):
            raise ConfigValidationError(
                f"top_p must be in [0, 1] (0.0 disables nucleus sampling), got {self.top_p!r}",
                details={"top_p": self.top_p},
            )

        if not isinstance(self.max_history_images, int) or isinstance(self.max_history_images, bool) or self.max_history_images < 1:
            raise ConfigValidationError(
                f"max_history_images must be an integer >= 1, got {self.max_history_images!r}",
                details={"max_history_images": self.max_history_images},
            )

        if not isinstance(self.max_history_turns, int) or isinstance(self.max_history_turns, bool) or self.max_history_turns < 1:
            raise ConfigValidationError(
                f"max_history_turns must be an integer >= 1, got {self.max_history_turns!r}",
                details={"max_history_turns": self.max_history_turns},
            )

        if not isinstance(self.wrap_up_seconds, (int, float)) or isinstance(self.wrap_up_seconds, bool) or not math.isfinite(self.wrap_up_seconds) or self.wrap_up_seconds < 0:
            raise ConfigValidationError(
                f"wrap_up_seconds must be a finite number >= 0, got {self.wrap_up_seconds!r}",
                details={"wrap_up_seconds": self.wrap_up_seconds},
            )

        if not isinstance(self.thinking_level, str) or self.thinking_level not in THINKING_LEVELS:
            raise ConfigValidationError(
                f"thinking_level must be one of {THINKING_LEVELS}, got {self.thinking_level!r}",
                details={"thinking_level": self.thinking_level, "allowed": list(THINKING_LEVELS)},
            )

        if not isinstance(self.calib_thinking_level, str) or self.calib_thinking_level not in THINKING_LEVELS:
            raise ConfigValidationError(
                f"calib_thinking_level must be one of {THINKING_LEVELS}, got {self.calib_thinking_level!r}",
                details={"calib_thinking_level": self.calib_thinking_level, "allowed": list(THINKING_LEVELS)},
            )

        if not isinstance(self.synthesis_thinking_level, str) or self.synthesis_thinking_level not in THINKING_LEVELS:
            raise ConfigValidationError(
                f"synthesis_thinking_level must be one of {THINKING_LEVELS}, got {self.synthesis_thinking_level!r}",
                details={"synthesis_thinking_level": self.synthesis_thinking_level, "allowed": list(THINKING_LEVELS)},
            )

        if not isinstance(self.synth_every_turns, int) or isinstance(self.synth_every_turns, bool) or self.synth_every_turns < 0:
            raise ConfigValidationError(
                f"synth_every_turns must be an integer >= 0, got {self.synth_every_turns!r}",
                details={"synth_every_turns": self.synth_every_turns},
            )

        if not isinstance(self.blind, bool):
            raise ConfigValidationError(
                f"blind must be a bool, got {self.blind!r}",
                details={"blind": self.blind},
            )

        if not isinstance(self.auto_crop, bool):
            raise ConfigValidationError(
                f"auto_crop must be a bool, got {self.auto_crop!r}",
                details={"auto_crop": self.auto_crop},
            )

        if not isinstance(self.settle_max_s, (int, float)) or isinstance(self.settle_max_s, bool) or not math.isfinite(self.settle_max_s) or self.settle_max_s <= 0:
            raise ConfigValidationError(
                f"settle_max_s must be a positive finite number, got {self.settle_max_s!r}",
                details={"settle_max_s": self.settle_max_s},
            )

        if (
            not isinstance(self.passive_sample_s, (tuple, list))
            or len(self.passive_sample_s) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in self.passive_sample_s)
            or not (0.0 < float(self.passive_sample_s[0]) < float(self.passive_sample_s[1]))
        ):
            raise ConfigValidationError(
                f"passive_sample_s must be (t_a, t_b) with 0 < t_a < t_b, got {self.passive_sample_s!r}",
                details={"passive_sample_s": self.passive_sample_s},
            )

        if (
            not isinstance(self.observe_realtime_s, (int, float))
            or isinstance(self.observe_realtime_s, bool)
            or not math.isfinite(self.observe_realtime_s)
            or float(self.observe_realtime_s) < float(self.passive_sample_s[1])
        ):
            raise ConfigValidationError(
                f"observe_realtime_s must be a positive finite number >= passive_sample_s[1] ({self.passive_sample_s[1]}), got {self.observe_realtime_s!r}",
                details={"observe_realtime_s": self.observe_realtime_s},
            )

        if (
            not isinstance(self.observe_sample_every_s, (int, float))
            or isinstance(self.observe_sample_every_s, bool)
            or not math.isfinite(self.observe_sample_every_s)
            or float(self.observe_sample_every_s) <= 0
        ):
            raise ConfigValidationError(
                f"observe_sample_every_s must be a positive finite number, got {self.observe_sample_every_s!r}",
                details={"observe_sample_every_s": self.observe_sample_every_s},
            )

        if not isinstance(self.reflex_window_s, (int, float)) or isinstance(self.reflex_window_s, bool) or not math.isfinite(self.reflex_window_s) or self.reflex_window_s <= 0:
            raise ConfigValidationError(
                f"reflex_window_s must be a positive finite number, got {self.reflex_window_s!r}",
                details={"reflex_window_s": self.reflex_window_s},
            )

        if not isinstance(self.reflex_stagnation_s, (int, float)) or isinstance(self.reflex_stagnation_s, bool) or not math.isfinite(self.reflex_stagnation_s) or self.reflex_stagnation_s <= 0:
            raise ConfigValidationError(
                f"reflex_stagnation_s must be a positive finite number, got {self.reflex_stagnation_s!r}",
                details={"reflex_stagnation_s": self.reflex_stagnation_s},
            )

        if not isinstance(self.reflex_max_window_s, (int, float)) or isinstance(self.reflex_max_window_s, bool) or not math.isfinite(self.reflex_max_window_s) or self.reflex_max_window_s < self.reflex_window_s:
            raise ConfigValidationError(
                f"reflex_max_window_s must be a finite number >= reflex_window_s ({self.reflex_window_s}), got {self.reflex_max_window_s!r}",
                details={"reflex_max_window_s": self.reflex_max_window_s, "reflex_window_s": self.reflex_window_s},
            )

        if not isinstance(self.motion_snippets, bool):
            raise ConfigValidationError(
                f"motion_snippets must be a bool, got {self.motion_snippets!r}",
                details={"motion_snippets": self.motion_snippets},
            )

        if not isinstance(self.motion_snippet_s, (int, float)) or isinstance(self.motion_snippet_s, bool) or not math.isfinite(self.motion_snippet_s) or self.motion_snippet_s <= 0:
            raise ConfigValidationError(
                f"motion_snippet_s must be a positive finite number, got {self.motion_snippet_s!r}",
                details={"motion_snippet_s": self.motion_snippet_s},
            )

        if not isinstance(self.motion_snippet_fps, (int, float)) or isinstance(self.motion_snippet_fps, bool) or not math.isfinite(self.motion_snippet_fps) or not (0.25 <= float(self.motion_snippet_fps) <= 30.0):
            raise ConfigValidationError(
                f"motion_snippet_fps must be a finite number in [0.25, 30], got {self.motion_snippet_fps!r}",
                details={"motion_snippet_fps": self.motion_snippet_fps},
            )

        if not isinstance(self.motion_style, str) or self.motion_style not in ("trails", "tint", "both"):
            raise ConfigValidationError(
                f"motion_style must be one of ('trails', 'tint', 'both'), got {self.motion_style!r}",
                details={"motion_style": self.motion_style, "allowed": ["trails", "tint", "both"]},
            )

        if not isinstance(self.motion_direction, str) or self.motion_direction not in ("forward", "reverse"):
            raise ConfigValidationError(
                f"motion_direction must be one of ('forward', 'reverse'), got {self.motion_direction!r}",
                details={"motion_direction": self.motion_direction, "allowed": ["forward", "reverse"]},
            )

        if not isinstance(self.motion_trail_opacity, (int, float)) or isinstance(self.motion_trail_opacity, bool) or not math.isfinite(self.motion_trail_opacity) or not (0.1 <= float(self.motion_trail_opacity) <= 1.0):
            raise ConfigValidationError(
                f"motion_trail_opacity must be a finite number in [0.1, 1.0], got {self.motion_trail_opacity!r}",
                details={"motion_trail_opacity": self.motion_trail_opacity},
            )

        if not isinstance(self.motion_dual_calibration, bool):
            raise ConfigValidationError(
                f"motion_dual_calibration must be a bool, got {self.motion_dual_calibration!r}",
                details={"motion_dual_calibration": self.motion_dual_calibration},
            )

        if self.turn_step_gap_ms is not None and (
            isinstance(self.turn_step_gap_ms, bool)
            or not isinstance(self.turn_step_gap_ms, int)
            or not (50 <= self.turn_step_gap_ms <= 2000)
        ):
            raise ConfigValidationError(
                f"turn_step_gap_ms must be None or an integer in [50, 2000], got {self.turn_step_gap_ms!r}",
                details={"turn_step_gap_ms": self.turn_step_gap_ms},
            )

        if isinstance(self.max_batch_steps, bool) or not isinstance(self.max_batch_steps, int) or not (1 <= self.max_batch_steps <= 100):
            raise ConfigValidationError(
                f"max_batch_steps must be an integer in [1, 100], got {self.max_batch_steps!r}",
                details={"max_batch_steps": self.max_batch_steps},
            )

        if not isinstance(self.human_mode, bool):
            raise ConfigValidationError(
                f"human_mode must be a bool, got {self.human_mode!r}",
                details={"human_mode": self.human_mode},
            )

        resume_id: str | None = None
        if self.resume_from_run is not None:
            if not isinstance(self.resume_from_run, str) or not self.resume_from_run.strip():
                raise ConfigValidationError(
                    f"resume_from_run must be None or a non-empty run_id string, got {self.resume_from_run!r}",
                    details={"resume_from_run": self.resume_from_run},
                )
            resume_id = self.resume_from_run.strip()
            if "/" in resume_id or "\\" in resume_id or ".." in resume_id:
                raise ConfigValidationError(
                    f"Invalid resume_from_run identifier {resume_id!r}",
                    details={"resume_from_run": resume_id},
                )
            resume_dir = Path(self.runs_dir) / resume_id
            if not resume_dir.is_dir():
                raise ConfigValidationError(
                    f"resume_from_run directory does not exist: {resume_dir}",
                    details={"resume_from_run": resume_id, "resume_dir": str(resume_dir)},
                )

        custom_code: str | None = None
        if self.custom_policy_code is not None:
            if not isinstance(self.custom_policy_code, str) or not self.custom_policy_code.strip():
                raise ConfigValidationError(
                    "custom_policy_code must be a non-empty Python string when provided",
                    details={"custom_policy_code": self.custom_policy_code},
                )
            if resume_id is None:
                raise ConfigValidationError(
                    "custom_policy_code requires resume_from_run to supply saved calibration & sprite templates",
                    details={"resume_from_run": None},
                )
            custom_code = self.custom_policy_code
        custom_ent_upd: dict[str, Any] | None = None
        if self.custom_entity_updates is not None:
            if not isinstance(self.custom_entity_updates, dict):
                raise ConfigValidationError(
                    f"custom_entity_updates must be a JSON object or None, got {type(self.custom_entity_updates).__name__}",
                    details={"custom_entity_updates": self.custom_entity_updates},
                )
            custom_ent_upd = dict(self.custom_entity_updates)

        root = self.harness_root if self.harness_root is not None else discover_harness_root()
        games = load_available_games(root)
        if not isinstance(self.game, str) or self.game not in games:
            raise ConfigValidationError(
                f"Unknown game {self.game!r}; available games: {', '.join(sorted(games))}",
                details={"game": self.game, "available_games": sorted(games)},
            )

        return RunConfig(
            game=self.game,
            server_url=server_url,
            provider=self.provider,
            model_id=model_id,
            play_seconds=float(self.play_seconds),
            n_ctx=int(self.n_ctx),
            max_image_dim=self.max_image_dim,
            clip_max_image_dim=min(self.max_image_dim, self.clip_max_image_dim),
            max_tokens=self.max_tokens,
            synth_max_tokens=self.synth_max_tokens,
            calib_max_tokens=self.calib_max_tokens,
            coach_max_tokens=self.coach_max_tokens,
            temperature=float(self.temperature),
            top_p=float(self.top_p),
            max_history_images=self.max_history_images,
            max_history_turns=self.max_history_turns,
            wrap_up_seconds=float(self.wrap_up_seconds),
            thinking_level=self.thinking_level,
            calib_thinking_level=self.calib_thinking_level,
            synthesis_thinking_level=self.synthesis_thinking_level,
            synth_every_turns=self.synth_every_turns,
            blind=self.blind,
            auto_crop=self.auto_crop,
            settle_max_s=float(self.settle_max_s),
            passive_sample_s=(float(self.passive_sample_s[0]), float(self.passive_sample_s[1])),
            observe_realtime_s=float(self.observe_realtime_s),
            observe_sample_every_s=float(self.observe_sample_every_s),
            reflex_window_s=float(self.reflex_window_s),
            reflex_stagnation_s=float(self.reflex_stagnation_s),
            reflex_max_window_s=float(self.reflex_max_window_s),
            motion_snippets=bool(self.motion_snippets),
            motion_snippet_s=float(self.motion_snippet_s),
            motion_snippet_fps=float(self.motion_snippet_fps),
            motion_style=str(self.motion_style),
            motion_direction=str(self.motion_direction),
            motion_trail_opacity=float(self.motion_trail_opacity),
            motion_dual_calibration=bool(self.motion_dual_calibration),
            turn_step_gap_ms=self.turn_step_gap_ms,
            max_batch_steps=self.max_batch_steps,
            human_mode=bool(self.human_mode),
            headless=bool(self.headless),
            harness_root=root,
            resume_from_run=resume_id,
            custom_policy_code=custom_code,
            custom_entity_updates=custom_ent_upd,
            runs_dir=Path(self.runs_dir),
        )
    # %% [method:RunConfig.validate:end]

INTERFACE_TOGGLES_FILE = PROJECT_ROOT / "interface_toggles.json"

# Persisted interface toggles: flag name -> built-in default (used only when neither an explicit
# CLI flag / request field nor a saved value exists). save_interface_toggles() keeps this exact
# key set on disk.
TOGGLE_SPECS: dict[str, Any] = {
    "max-image-dim": 768,
    "max-tokens": 2048,
    "synth-max-tokens": 16384,
    "temperature": DEFAULT_TEMPERATURE,
    "top-p": DEFAULT_TOP_P,
    "max-history-images": 8,
    "max-history-turns": 24,
    "wrap-up-seconds": 120.0,
    "thinking": "low",
    "synth-thinking": "medium",
    "synth-every": 5,
    "blind": True,
    "auto-crop": True,
    "settle-max-s": 2.5,
    "reflex-window-s": 35.0,
    "reflex-stagnation-s": 18.0,
    "reflex-max-window-s": 180.0,
    "turn-step-gap-ms": None,
    "max-batch-steps": 20,
    "motion-snippets": False,
    "motion-snippet-s": 2.0,
    "motion-snippet-fps": 6.0,
}

# Persisted flag name -> RunConfig attribute name, used to capture the full resolved knob set
# from any validated RunConfig (CLI or Observability Console session start).
TOGGLE_CFG_FIELDS: dict[str, str] = {
    "max-image-dim": "max_image_dim",
    "max-tokens": "max_tokens",
    "synth-max-tokens": "synth_max_tokens",
    "temperature": "temperature",
    "top-p": "top_p",
    "max-history-images": "max_history_images",
    "max-history-turns": "max_history_turns",
    "wrap-up-seconds": "wrap_up_seconds",
    "thinking": "thinking_level",
    "synth-thinking": "synthesis_thinking_level",
    "synth-every": "synth_every_turns",
    "blind": "blind",
    "auto-crop": "auto_crop",
    "settle-max-s": "settle_max_s",
    "reflex-window-s": "reflex_window_s",
    "reflex-stagnation-s": "reflex_stagnation_s",
    "reflex-max-window-s": "reflex_max_window_s",
    "turn-step-gap-ms": "turn_step_gap_ms",
    "max-batch-steps": "max_batch_steps",
    "motion-snippets": "motion_snippets",
    "motion-snippet-s": "motion_snippet_s",
    "motion-snippet-fps": "motion_snippet_fps",
}


def load_interface_toggles() -> dict[str, Any]:
    """Read previously saved interface toggles; a missing or corrupt file degrades to no saved state."""
    try:
        data = json.loads(INTERFACE_TOGGLES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_interface_toggles(values: dict[str, Any]) -> None:
    """Persist the full resolved interface-toggle set so the next run inherits it (best-effort)."""
    try:
        INTERFACE_TOGGLES_FILE.parent.mkdir(parents=True, exist_ok=True)
        INTERFACE_TOGGLES_FILE.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass


def resolve_cfg_toggles(cfg: "RunConfig") -> dict[str, Any]:
    """Return the full persisted-flag -> value mapping captured from a validated RunConfig."""
    return {flag: getattr(cfg, attr) for flag, attr in TOGGLE_CFG_FIELDS.items()}


def sync_runtime_toggles(cfg: "RunConfig") -> dict[str, Any]:
    """Persist a session's resolved toggles and sync the live motion-snippet runtime store.

    Called by both gga-run (post CLI resolution) and the Observability Console start_session so
    run_meta.json and interface_toggles.json always record the exact settings a run used.
    """
    resolved = resolve_cfg_toggles(cfg)
    save_interface_toggles(resolved)
    set_motion_toggles(
        motion_snippets=bool(resolved["motion-snippets"]),
        motion_snippet_s=float(resolved["motion-snippet-s"]),
        motion_snippet_fps=float(resolved["motion-snippet-fps"]),
        motion_style=str(resolved["motion-style"]),
        motion_direction=str(resolved["motion-direction"]),
        motion_trail_opacity=float(resolved["motion-trail-opacity"]),
        motion_dual_calibration=bool(resolved["motion-dual-calibration"]),
    )
    return resolved

TOGGLE_SPECS.update({"n-ctx": 500000})
TOGGLE_CFG_FIELDS.update({"n-ctx": "n_ctx"})

# The calibrate and coach completions were the last prompt kinds whose budget was not covered
# by the persisted toggle set; RunConfig already carried/flaild-closed both fields, so exposing
# them here wires them into interface_toggles.json, CLI resolution, and the Observability
# Console UI alongside max-tokens (gameplay) and synth-max-tokens (synthesis).
TOGGLE_SPECS.update({"calib-max-tokens": 16384, "coach-max-tokens": 16384})
TOGGLE_CFG_FIELDS.update(
    {"calib-max-tokens": "calib_max_tokens", "coach-max-tokens": "coach_max_tokens"}
)

# Extended motion-rendering knobs merged into the persisted toggle contract and the live
# runtime store: trails/tint/both rendering style, chronological direction, trail opacity
# ceiling, and calibration dual-view.
TOGGLE_SPECS.update(
    {
        "motion-style": "trails",
        "motion-direction": "forward",
        "motion-trail-opacity": 0.65,
        "motion-dual-calibration": False,
    }
)
TOGGLE_CFG_FIELDS.update(
    {
        "motion-style": "motion_style",
        "motion-direction": "motion_direction",
        "motion-trail-opacity": "motion_trail_opacity",
        "motion-dual-calibration": "motion_dual_calibration",
    }
)
MOTION_SNIPPET_SPEC.update(
    {
        "motion_style": "trails",
        "motion_direction": "forward",
        "motion_trail_opacity": 0.65,
        "motion_dual_calibration": False,
    }
)
_motion_snippet_state.update(
    {
        "motion_style": "trails",
        "motion_direction": "forward",
        "motion_trail_opacity": 0.65,
        "motion_dual_calibration": False,
    }
)

# Motion snippets are ON by default everywhere (RunConfig field default, persisted interface
# toggles, and the live runtime store all start enabled; explicit False still disables).
MOTION_SNIPPET_SPEC["motion_snippets"] = True
TOGGLE_SPECS["motion-snippets"] = True
_motion_snippet_state["motion_snippets"] = True
