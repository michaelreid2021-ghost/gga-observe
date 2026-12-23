"""Persistent run recorder for full turn-by-turn observability."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent import TurnTelemetry
from .config import RunConfig
from .errors import ConfigValidationError
from .llama_client import ServerProps
from .agent import SynthesisRecord
from .image_utils import decode_rgb


class RunRecorder:
    """Writes run metadata, per-turn JSON records, and raw/AI-sent JPEGs to disk."""

    # %% [method:RunRecorder.__init__:start]
    def __init__(self, config: RunConfig, server_props: ServerProps) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{config.game}"
        self.run_dir = config.runs_dir / self.run_id
        self.turns_dir = self.run_dir / "turns"
        self.memory_dir = self.run_dir / "memory"
        self.llama_io_path = self.run_dir / "llama_io.jsonl"
        self.reflex_attempts_path = self.run_dir / "reflex_attempts.jsonl"
        self.engine_telemetry_path = self.run_dir / "engine_telemetry.jsonl"
        self._io_lock = threading.Lock()
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.meta: dict[str, Any] = {
            "run_id": self.run_id,
            "game": config.game,
            "server_url": config.server_url,
            "server_props": server_props.to_dict(),
            "play_seconds": config.play_seconds,
            "n_ctx": config.n_ctx,
            "max_image_dim": config.max_image_dim,
            "max_tokens": config.max_tokens,
            "synth_max_tokens": config.synth_max_tokens,
            "calib_max_tokens": config.calib_max_tokens,
            "coach_max_tokens": config.coach_max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_history_images": config.max_history_images,
            "max_history_turns": config.max_history_turns,
            "wrap_up_seconds": config.wrap_up_seconds,
            "thinking_level": config.thinking_level,
            "synthesis_thinking_level": config.synthesis_thinking_level,
            "synth_every_turns": config.synth_every_turns,
            "blind": config.blind,
            "auto_crop": config.auto_crop,
            "settle_max_s": config.settle_max_s,
            "reflex_window_s": config.reflex_window_s,
            "reflex_stagnation_s": config.reflex_stagnation_s,
            "reflex_max_window_s": config.reflex_max_window_s,
            "motion_snippets": config.motion_snippets,
            "motion_snippet_s": config.motion_snippet_s,
            "motion_snippet_fps": config.motion_snippet_fps,
            "motion_style": config.motion_style,
            "motion_direction": config.motion_direction,
            "motion_trail_opacity": config.motion_trail_opacity,
            "motion_dual_calibration": config.motion_dual_calibration,
            "turn_step_gap_ms": config.turn_step_gap_ms,
            "max_batch_steps": config.max_batch_steps,
            "human_mode": config.human_mode,
            "resume_from_run": config.resume_from_run,
            "started_at": self.started_at,
            "finished_at": None,
            "status": "running",
            "turns_completed": 0,
            "syntheses_completed": 0,
            "reflex_attempts_count": 0,
            "engine_ticks_logged": 0,
            "latest_playbook": None,
            "llama_io_file": "llama_io.jsonl",
            "engine_telemetry_file": None,
            "summary": None,
            "error": None,
        }
        self._write_meta()
    # %% [method:RunRecorder.__init__:end]

    # %% [method:RunRecorder._write_meta:start]
    def _write_meta(self) -> None:
        (self.run_dir / "run_meta.json").write_text(
            json.dumps(self.meta, indent=2),
            encoding="utf-8",
        )
    # %% [method:RunRecorder._write_meta:end]

    # %% [method:RunRecorder.record_turn:start]
    def record_turn(self, telemetry: TurnTelemetry, tool_result: dict[str, Any]) -> dict[str, Any]:
        idx = telemetry.turn_index
        raw_name = f"turn_{idx:04d}_raw.jpg"
        sent_name = f"turn_{idx:04d}_sent.jpg"
        (self.turns_dir / raw_name).write_bytes(telemetry.raw_jpeg_bytes)
        (self.turns_dir / sent_name).write_bytes(telemetry.sent_jpeg_bytes)

        record = telemetry.to_json_record()
        record["tool_result"] = tool_result
        record["images"] = {"raw": raw_name, "sent": sent_name}
        (self.turns_dir / f"turn_{idx:04d}.json").write_text(
            json.dumps(record, indent=2),
            encoding="utf-8",
        )
        self.meta["turns_completed"] = idx
        self._write_meta()
        return record
    # %% [method:RunRecorder.record_turn:end]

    # %% [method:RunRecorder.attach_batch_execution:start]
    def attach_batch_execution(self, turn_index: int, batch_execution: dict[str, Any]) -> dict[str, Any] | None:
        """Attach nested batch_execution telemetry onto the owning turn_NNNN.json record."""
        turn_path = self.turns_dir / f"turn_{turn_index:04d}.json"
        if not turn_path.is_file():
            return None
        with self._io_lock:
            record = json.loads(turn_path.read_text(encoding="utf-8"))
            record["batch_execution"] = batch_execution
            turn_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record
    # %% [method:RunRecorder.attach_batch_execution:end]

    # %% [method:RunRecorder.record_synthesis:start]
    def record_synthesis(self, record: SynthesisRecord) -> dict[str, Any]:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        payload = record.to_dict()
        (self.memory_dir / f"synthesis_{record.synthesis_index:04d}.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        self.meta["syntheses_completed"] = record.synthesis_index
        self.meta["latest_playbook"] = record.playbook_after
        self._write_meta()
        return payload
    # %% [method:RunRecorder.record_synthesis:end]

    # %% [method:RunRecorder.record_llama_io:start]
    def record_llama_io(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._io_lock:
            with self.llama_io_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
    # %% [method:RunRecorder.record_llama_io:end]

    # %% [method:RunRecorder.record_summary_image:start]
    def record_summary_image(self, jpeg_bytes: bytes) -> str:
        name = "summary_final_sent.jpg"
        (self.turns_dir / name).write_bytes(jpeg_bytes)
        return name
    # %% [method:RunRecorder.record_summary_image:end]

    # %% [method:RunRecorder.record_named_image:start]
    def record_named_image(self, filename: str, jpeg_bytes: bytes) -> str:
        (self.turns_dir / filename).write_bytes(jpeg_bytes)
        return filename
    # %% [method:RunRecorder.record_named_image:end]

    # %% [method:RunRecorder.record_calibration:start]
    def record_calibration(self, cal_dict: dict[str, Any]) -> None:
        (self.run_dir / "calibration.json").write_text(
            json.dumps(cal_dict, indent=2),
            encoding="utf-8",
        )
        self.meta["calibration_file"] = "calibration.json"
        self.meta["game_type"] = cal_dict.get("game_type")
        self._write_meta()
    # %% [method:RunRecorder.record_calibration:end]

    # %% [method:RunRecorder.record_reflex_attempt:start]
    def record_reflex_attempt(self, outcome_dict: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps(outcome_dict, ensure_ascii=False) + "\n"
        with self._io_lock:
            with self.reflex_attempts_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        self.meta["reflex_attempts_count"] = int(self.meta.get("reflex_attempts_count", 0)) + 1
        self.meta["reflex_attempts_file"] = "reflex_attempts.jsonl"
        self._write_meta()
        return outcome_dict
    # %% [method:RunRecorder.record_reflex_attempt:end]

    # %% [method:RunRecorder.record_engine_telemetry:start]
    def record_engine_telemetry(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with self._io_lock:
            with self.engine_telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            count = int(self.meta.get("engine_ticks_logged", 0)) + 1
            self.meta["engine_ticks_logged"] = count
            self.meta["engine_telemetry_file"] = "engine_telemetry.jsonl"
            if count == 1 or count % 25 == 0:
                self._write_meta()
    # %% [method:RunRecorder.record_engine_telemetry:end]

    # %% [method:RunRecorder.record_failure:start]
    def record_failure(
        self,
        *,
        turn_index: int,
        error_payload: dict[str, Any],
        raw_jpeg_bytes: bytes | None = None,
        sent_jpeg_bytes: bytes | None = None,
    ) -> None:
        if raw_jpeg_bytes:
            (self.turns_dir / f"turn_{turn_index:04d}_raw.jpg").write_bytes(raw_jpeg_bytes)
        if sent_jpeg_bytes:
            (self.turns_dir / f"turn_{turn_index:04d}_sent.jpg").write_bytes(sent_jpeg_bytes)
        (self.turns_dir / f"turn_{turn_index:04d}_error.json").write_text(
            json.dumps(error_payload, indent=2),
            encoding="utf-8",
        )
    # %% [method:RunRecorder.record_failure:end]

    # %% [method:RunRecorder.finalize:start]
    def finalize(
        self,
        *,
        status: str,
        summary: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        self.meta["status"] = status
        self.meta["finished_at"] = datetime.now(timezone.utc).isoformat()
        if summary is not None:
            self.meta["summary"] = summary
        self.meta["error"] = error
        self._write_meta()
    # %% [method:RunRecorder.finalize:end]

def load_resume_seed(runs_dir: Path, run_id: str, expected_game: str) -> dict[str, Any]:
    """Load saved Playbook, attempt history, and Calibration artifacts from a prior run fail-closed."""
    base = Path(runs_dir).resolve()
    run_dir = (base / run_id).resolve()
    if run_dir.parent != base or not run_dir.is_dir():
        raise ConfigValidationError(
            f"Resume run directory not found: {run_id!r}",
            details={"run_id": run_id, "runs_dir": str(base)},
        )

    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        raise ConfigValidationError(
            f"Resume run {run_id!r} is missing run_meta.json",
            details={"run_id": run_id, "meta_path": str(meta_path)},
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigValidationError(
            f"Failed to parse run_meta.json for resume run {run_id!r}: {exc}",
            details={"run_id": run_id},
        ) from exc

    saved_game = meta.get("game")
    if saved_game != expected_game:
        raise ConfigValidationError(
            f"Resume run {run_id!r} is for game {saved_game!r}, cannot resume into {expected_game!r}",
            details={"run_id": run_id, "saved_game": saved_game, "expected_game": expected_game},
        )

    playbook_dict: dict[str, Any] | None = None
    if isinstance(meta.get("latest_playbook"), dict):
        playbook_dict = dict(meta["latest_playbook"])

    mem_dir = run_dir / "memory"
    synth_files = sorted(mem_dir.glob("synthesis_*.json")) if mem_dir.is_dir() else []
    if playbook_dict is None and synth_files:
        try:
            last_synth = json.loads(synth_files[-1].read_text(encoding="utf-8"))
            if isinstance(last_synth.get("playbook_after"), dict):
                playbook_dict = dict(last_synth["playbook_after"])
        except Exception as exc:
            raise ConfigValidationError(
                f"Failed to parse {synth_files[-1].name} in resume run {run_id!r}: {exc}",
                details={"run_id": run_id},
            ) from exc

    # Merge any recorded reflex attempts (e.g. if the prior run crashed mid-synthesis after an attempt finished)
    attempts_path = run_dir / "reflex_attempts.jsonl"
    recorded_attempts: list[dict[str, Any]] = []
    if attempts_path.is_file():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                recorded_attempts.append(json.loads(line))

    if recorded_attempts:
        if playbook_dict is None:
            playbook_dict = {
                "version": 0,
                "confirmed_mechanics": [],
                "winning_tactics": [],
                "avoid_mistakes": [],
                "open_hypotheses": [],
                "retired_assumptions": [],
                "pending_notes": [],
                "attempt_history": [],
                "active_strategy": None,
            }
        existing_hist = list(playbook_dict.get("attempt_history") or [])
        seen_indices = {int(a.get("attempt_index", -1)) for a in existing_hist if isinstance(a, dict)}
        for att in recorded_attempts:
            idx = int(att.get("attempt_index", -1))
            if idx not in seen_indices:
                existing_hist.append(att)
                seen_indices.add(idx)
        playbook_dict["attempt_history"] = existing_hist[-12:]
        playbook_dict["active_strategy"] = None
        if "best_attempt" not in playbook_dict:
            playbook_dict["best_attempt"] = None

    synthesis_count = max(int(meta.get("syntheses_completed") or 0), len(synth_files))

    calibration_seed: dict[str, Any] | None = None
    cal_path = run_dir / "calibration.json"
    if cal_path.is_file():
        try:
            cal_dict = json.loads(cal_path.read_text(encoding="utf-8"))
            ControllerConfig.from_dict(cal_dict.get("controller_config"))
            WorldSpec.from_dict(cal_dict.get("world_spec"))
        except (HALError, Exception) as exc:
            raise ConfigValidationError(
                f"Invalid calibration.json in resume run {run_id!r}: {exc}",
                details={"run_id": run_id, "calibration_path": str(cal_path)},
            ) from exc

        # Search this run's turns/ and walk resume_from_run ancestors so chained resumes always find calib images
        search_dirs: list[Path] = []
        visited: set[str] = set()
        cur_id: str | None = run_id
        cur_meta: dict[str, Any] | None = meta
        while cur_id and cur_id not in visited and len(visited) < 16:
            visited.add(cur_id)
            cdir = (base / cur_id).resolve()
            if cdir.parent != base or not cdir.is_dir():
                break
            search_dirs.append(cdir / "turns")
            nxt = cur_meta.get("resume_from_run") if isinstance(cur_meta, dict) else None
            if not isinstance(nxt, str) or not nxt.strip():
                break
            cur_id = nxt.strip()
            nxt_meta_path = (base / cur_id / "run_meta.json").resolve()
            if nxt_meta_path.parent.parent == base and nxt_meta_path.is_file():
                try:
                    cur_meta = json.loads(nxt_meta_path.read_text(encoding="utf-8"))
                except Exception:
                    cur_meta = None
            else:
                cur_meta = None

        calib_rgb = None
        for tdir in search_dirs:
            for cand_name in ("calib_latest.jpg", "calib_burst_opening_01.jpg", "calib_clip_01.jpg", "calib_snap_d.jpg", "calib_snap_b.jpg", "calib_boot.jpg"):
                cand_path = tdir / cand_name
                if cand_path.is_file():
                    calib_rgb = decode_rgb(cand_path.read_bytes())
                    break
            if calib_rgb is not None:
                break

        boot_rgb = None
        for tdir in search_dirs:
            boot_path = tdir / "calib_boot.jpg"
            if boot_path.is_file():
                boot_rgb = decode_rgb(boot_path.read_bytes())
                break

        if calib_rgb is not None:
            calibration_seed = {
                "cal_dict": cal_dict,
                "calibration_frame_rgb": calib_rgb,
                "boot_frame_rgb": boot_rgb,
            }

    return {
        "source_run_id": run_id,
        "playbook_dict": playbook_dict,
        "synthesis_count": synthesis_count,
        "calibration_seed": calibration_seed,
    }
