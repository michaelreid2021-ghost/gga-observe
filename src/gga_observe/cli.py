from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import uvicorn

from .config import (
    DEFAULT_SERVER_URL,
    THINKING_LEVELS,
    TOGGLE_SPECS,
    RunConfig,
    discover_harness_root,
    load_available_games,
    load_interface_toggles,
    save_interface_toggles,
    sync_runtime_toggles,
)
from .errors import GGAFailClosedError
from .llama_client import PROVIDERS
from .runner import SessionRunner


def _disable_windows_quick_edit() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        std_input_handle = -10
        enable_quick_edit = 0x0040
        enable_extended_flags = 0x0080
        handle = kernel32.GetStdHandle(std_input_handle)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
            kernel32.SetConsoleMode(handle, new_mode)
    except Exception:
        pass


def apply_persisted_toggles(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve every toggle as explicit-CLI > saved-file > built-in-default, then persist the set.

    Persistable arguments are declared with default=None so argparse never masks a saved value.
    Returns the fully resolved flag -> value mapping that was written back to disk.
    """
    saved = load_interface_toggles()
    resolved: dict[str, Any] = {}
    for flag, builtin_default in TOGGLE_SPECS.items():
        dest = flag.replace("-", "_")
        value = getattr(args, dest, None)
        if value is None:
            value = saved.get(flag, builtin_default)
            setattr(args, dest, value)
        resolved[flag] = getattr(args, dest)
    save_interface_toggles(resolved)
    return resolved


def main_observe() -> None:
    parser = argparse.ArgumentParser(description="Start the GGA Arcade + Dev Console observability server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()

    _disable_windows_quick_edit()
    print(f"Starting GGA Observability Console at http://{args.host}:{args.port}")
    uvicorn.run("gga_observe.server:app", host=args.host, port=args.port, log_level="info")


def main_run() -> None:
    harness_root = discover_harness_root()
    available = sorted(load_available_games(harness_root))

    parser = argparse.ArgumentParser(description="Run a fail-closed GGA episode against llama-server or an LM Studio (OpenAI-compatible) server.")
    parser.add_argument("--game", required=True, choices=available, help="Game ID to run")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL, help=f"llama-server base URL (default: {DEFAULT_SERVER_URL})")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="llama_server", help="Chat backend wire protocol: llama_server (native llama-server) or lmstudio (LM Studio OpenAI-compatible API) (default: llama_server)")
    parser.add_argument("--model-id", default=None, help="LM Studio model identifier to call (e.g. 'qwen/qwen4-35b-a3b'); auto-selected when LM Studio serves exactly one model")
    parser.add_argument("--n-ctx", type=int, default=None, help=f"Server context budget (n_ctx) sent on every chat completion so context is never the limiting factor; a server that rejects the field is auto-detected and the hint permanently disabled (default: {TOGGLE_SPECS['n-ctx']}; persisted in interface_toggles.json)")
    parser.add_argument("--seconds", type=float, default=1800.0, help="Episode duration in game seconds (default: 1800)")
    parser.add_argument("--max-image-dim", type=int, default=None, help=f"Max image dimension sent to AI (default: {TOGGLE_SPECS['max-image-dim']}; persisted in interface_toggles.json)")
    parser.add_argument("--max-tokens", type=int, default=None, help=f"Max completion tokens for gameplay (default: {TOGGLE_SPECS['max-tokens']}; persisted in interface_toggles.json)")
    parser.add_argument("--synth-max-tokens", type=int, default=None, help=f"Max completion tokens for memory synthesis (default: {TOGGLE_SPECS['synth-max-tokens']}; persisted in interface_toggles.json)")
    parser.add_argument("--calib-max-tokens", type=int, default=None, help=f"Max completion tokens for calibration calls (boot/nudge/classify/calibrate/verify) (default: {TOGGLE_SPECS['calib-max-tokens']}; persisted in interface_toggles.json)")
    parser.add_argument("--coach-max-tokens", type=int, default=None, help=f"Max completion tokens for reflex coach strategy calls (auto-doubles up to 4x when a response truncates at finish_reason='length') (default: {TOGGLE_SPECS['coach-max-tokens']}; persisted in interface_toggles.json)")
    parser.add_argument("--temperature", type=float, default=None, help=f"Sampling temperature (default: {TOGGLE_SPECS['temperature']}; persisted in interface_toggles.json)")
    parser.add_argument("--top-p", type=float, default=None, help=f"Nucleus sampling top_p (default: {TOGGLE_SPECS['top-p']}; persisted in interface_toggles.json)")
    parser.add_argument("--max-history-images", type=int, default=None, help=f"Max recent screenshots kept in context (default: {TOGGLE_SPECS['max-history-images']}; 8-12 recommended for turn-based games; persisted in interface_toggles.json)")
    parser.add_argument("--max-history-turns", type=int, default=None, help=f"Max recent tool exchanges kept in context (default: {TOGGLE_SPECS['max-history-turns']}; persisted in interface_toggles.json)")
    parser.add_argument("--wrap-up-seconds", type=float, default=None, help=f"Remaining-seconds threshold for wrap-up warning (default: {TOGGLE_SPECS['wrap-up-seconds']}; persisted in interface_toggles.json)")
    parser.add_argument("--thinking", choices=THINKING_LEVELS, default=None, help=f"Qwen3 thinking level for gameplay: off, low (default), medium, xhigh (persisted in interface_toggles.json)")
    parser.add_argument("--synth-thinking", choices=THINKING_LEVELS, default=None, help=f"Qwen3 thinking level for memory synthesis: off, low, medium (default), xhigh (persisted in interface_toggles.json)")
    parser.add_argument("--synth-every", type=int, default=None, help=f"Synthesize journey memory every N turns (default: {TOGGLE_SPECS['synth-every']}, 0 disables; persisted in interface_toggles.json)")
    parser.add_argument("--blind", action=argparse.BooleanOptionalAction, default=None, help=f"Strip game_id/title/genre from obs.info (default: {TOGGLE_SPECS['blind']}; persisted in interface_toggles.json)")
    parser.add_argument("--auto-crop", action=argparse.BooleanOptionalAction, default=None, help=f"Auto-crop uniform outer page margins (default: {TOGGLE_SPECS['auto-crop']}; persisted in interface_toggles.json)")
    parser.add_argument("--settle-max-s", type=float, default=None, help=f"Max seconds for post-action settle gate (default: {TOGGLE_SPECS['settle-max-s']}; persisted in interface_toggles.json)")
    parser.add_argument("--reflex-window-s", type=float, default=None, help=f"Minimum real-time reflex evaluation window before stagnation checks (default: {TOGGLE_SPECS['reflex-window-s']}; persisted in interface_toggles.json)")
    parser.add_argument("--reflex-stagnation-s", type=float, default=None, help=f"Seconds without progress-observable updates before interrupting active reflex play (default: {TOGGLE_SPECS['reflex-stagnation-s']}; persisted in interface_toggles.json)")
    parser.add_argument("--reflex-max-window-s", type=float, default=None, help=f"Safety ceiling in seconds for a single reflex attempt (default: {TOGGLE_SPECS['reflex-max-window-s']}; persisted in interface_toggles.json)")
    parser.add_argument("--turn-step-gap-ms", type=int, default=None, help="Override auto-calibrated turn-based batch step cooldown in ms (default: auto; omitted stays auto unless a number is saved)")
    parser.add_argument("--max-batch-steps", type=int, default=None, help=f"Maximum expanded steps allowed per execute_path call (default: {TOGGLE_SPECS['max-batch-steps']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-snippets", action=argparse.BooleanOptionalAction, default=None, help=f"Pack evidence/coach clips as a single time-tinted motion composite with automatic 2x2 contact-sheet fallback instead of frame sequences (default: {TOGGLE_SPECS['motion-snippets']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-snippet-s", type=float, default=None, help=f"Duration window in seconds captured by each motion snippet (default: {TOGGLE_SPECS['motion-snippet-s']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-snippet-fps", type=float, default=None, help=f"Sampling frames-per-second inside motion snippets; composite frame count = window seconds x fps, clamped to 2-16 (default: {TOGGLE_SPECS['motion-snippet-fps']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-style", choices=("trails", "tint", "both"), default=None, help=f"Motion composite rendering style: trails (native-color mouse-trail opacity fade), tint (cyan->magenta->amber), both (dual-view trails+tint pair) (default: {TOGGLE_SPECS['motion-style']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-direction", choices=("forward", "reverse"), default=None, help=f"Motion composite chronological direction: forward anchors the newest frame full-color, reverse anchors the oldest (default: {TOGGLE_SPECS['motion-direction']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-trail-opacity", type=float, default=None, help=f"Peak trail opacity ceiling in [0.1, 1.0] applied to every ghost layer (default: {TOGGLE_SPECS['motion-trail-opacity']}; persisted in interface_toggles.json)")
    parser.add_argument("--motion-dual-calibration", action=argparse.BooleanOptionalAction, default=None, help=f"Let calibration CLASSIFY see both trails + tint composites of each burst window (dual-view) (default: {TOGGLE_SPECS['motion-dual-calibration']}; persisted in interface_toggles.json)")
    parser.add_argument("--headed", action="store_true", help="Show the Playwright Chromium window instead of headless")
    parser.add_argument("--human", action="store_true", help="Run in Human Player + Engine Telemetry mode (headed Chromium, no llama-server)")
    parser.add_argument("--resume", default=None, help="Continue from a saved run_id (loads Playbook, attempt history, and Calibration)")
    args = parser.parse_args()

    apply_persisted_toggles(args)

    # %% [func:main_run.on_event:start]
    def on_event(ev: dict) -> None:
        etype = ev.get("type")
        if etype == "session_started":
            props = ev["server_props"]
            print(
                f"[START] run_id={ev['run_id']} game={ev['game']} model={props['model_alias']} "
                f"vision={props['vision_enabled']} n_ctx={props['n_ctx']} "
                f"thinking={ev['config']['thinking_level']} synth={ev['config']['synthesis_thinking_level']}@{ev['config']['synth_every_turns']}t",
                flush=True,
            )
        elif etype == "fsm_state":
            info_str = f" {json.dumps(ev['info'])}" if ev.get("info") else ""
            print(f"[FSM] state={ev['state']}{info_str}", flush=True)
        elif etype == "calibration_ready":
            cal = ev["calibration"]
            cc = cal["controller_config"]
            ws = cal["world_spec"]
            print(
                f"[CALIBRATED] type={cal['game_type']} scheme={cc['movement_scheme']} "
                f"cadence={cc.get('press_ms', 65)}/{cc.get('step_gap_ms', 200)}ms "
                f"obs={len(ws['observables'])} entities={len(ws['entities'])} box={cal['content_box']}",
                flush=True,
            )
        elif etype == "batch_progress":
            print(
                f"[BATCH T{ev.get('turn_index')}] step {ev.get('step')}/{ev.get('total')} · {ev.get('action')}",
                flush=True,
            )
        elif etype == "batch_completed":
            be = ev.get("batch_execution") or {}
            status = f"ABORTED({be.get('abort_reason')})" if be.get("aborted") else "COMPLETED"
            print(
                f"[BATCH T{be.get('turn_index')} {status}] {len(be.get('executed_steps', []))}/{len(be.get('expanded_steps', []))} "
                f"steps in {be.get('duration_s')}s (gap={be.get('step_gap_ms')}ms) hud={json.dumps(be.get('hud_tick_counts', {}))}",
                flush=True,
            )
        elif etype == "strategy_updated":
            st = ev["strategy"]
            print(
                f"[COACH STRATEGY #{st['attempt_index']}] name={st['strategy_name']!r} "
                f"hypothesis={st['hypothesis']!r}",
                flush=True,
            )
        elif etype == "reflex_attempt_ended":
            out = ev["outcome"]
            print(
                f"[REFLEX END #{out['attempt_index']}] name={out['strategy_name']!r} "
                f"dur={out['duration_s']}s ticks={out['ticks']} mean={out['mean_tick_ms']}ms "
                f"trigger={out['end_trigger']} hud={json.dumps(out['hud_summary'].get('change_counts', {}))}",
                flush=True,
            )
        elif etype == "turn_started":
            print(
                f"[TURN {ev['turn_index']:04d} -> AI] t={ev['elapsed_s']:.2f}s frame={ev['episode_frame']} "
                f"sent={ev['sent_image_size'][0]}x{ev['sent_image_size'][1]} ({ev['sent_image_bytes']} B) "
                f"hist={ev['history_turns_sent']}t/{ev['history_images_sent']}img"
                + (" [WRAP-UP]" if ev.get("wrap_up_active") else ""),
                flush=True,
            )
        elif etype == "turn_completed":
            rec = ev["record"]
            pa = rec["parsed_action"]
            ai = rec["ai_response"]
            note = rec["sent_to_ai"].get("note_taken")
            note_str = f" note=[{note['category']}] {note['note']!r}" if note else ""
            print(
                f"[TURN {rec['turn_index']:04d} <- OK] latency={ai['latency_s']:.2f}s "
                f"tool={pa['tool']} norm={json.dumps(pa['normalized_params'])} "
                f"px={json.dumps(pa['pixel_params'])}{note_str}",
                flush=True,
            )
        elif etype == "synthesis_started":
            print(
                f"[SYNTHESIS -> AI] trigger={ev['trigger']} thinking={ev['thinking_level']} after_turn={ev['after_turn']}",
                flush=True,
            )
        elif etype == "memory_updated":
            s = ev["synthesis"]
            pb = ev["playbook"]
            print(
                f"[SYNTHESIS <- v{pb['version']}] latency={s['latency_s']:.2f}s "
                f"digested={s['turns_digested']} notes_merged={s['notes_merged']} "
                f"counts=M:{len(pb['confirmed_mechanics'])}/T:{len(pb['winning_tactics'])}/A:{len(pb['avoid_mistakes'])}/R:{len(pb['open_hypotheses'])}/R:{len(pb['retired_assumptions'])}",
                flush=True,
            )
        elif etype == "engine_tick":
            transitions = ev.get("transitions") or []
            if transitions:
                fd_s = ""
                if isinstance(ev.get("frame_diff"), dict):
                    fd_s = f" diff={ev['frame_diff'].get('mean_diff', 0):.3f}/{ev['frame_diff'].get('changed_frac', 0):.1%}"
                print(
                    f"[ENGINE t={ev.get('elapsed_s')}s f={ev.get('frame')} tick={ev.get('tick')}] "
                    f"transitions={transitions} dropped={ev.get('dropped')} notice={ev.get('notice')!r}{fd_s}",
                    flush=True,
                )
        elif etype == "session_error":
            err = ev["error"]
            print(f"\n[FAIL-CLOSED] stage={err.get('stage')} type={err.get('error_type')}", file=sys.stderr, flush=True)
            print(f"Message: {err.get('message')}", file=sys.stderr, flush=True)
            if err.get("details"):
                print(f"Details: {json.dumps(err['details'], indent=2)}", file=sys.stderr, flush=True)
        elif etype == "session_ended":
            print(f"[END] run_id={ev['run_id']} status={ev['status']} turns={ev['turns_completed']}", flush=True)
            if ev.get("summary"):
                print("\n[WRAP-UP SUMMARY]", flush=True)
                print(ev["summary"].get("summary") or "", flush=True)
    # %% [func:main_run.on_event:end]

    try:
        cfg = RunConfig(
            game=args.game,
            server_url=args.server_url,
            provider=args.provider,
            model_id=args.model_id,
            n_ctx=int(args.n_ctx),
            play_seconds=args.seconds,
            max_image_dim=args.max_image_dim,
            clip_max_image_dim=max(768, int(args.max_image_dim)),
            max_tokens=args.max_tokens,
            synth_max_tokens=args.synth_max_tokens,
            calib_max_tokens=args.calib_max_tokens,
            coach_max_tokens=args.coach_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            max_history_images=args.max_history_images,
            max_history_turns=args.max_history_turns,
            wrap_up_seconds=args.wrap_up_seconds,
            thinking_level=args.thinking,
            synthesis_thinking_level=args.synth_thinking,
            synth_every_turns=args.synth_every,
            blind=args.blind,
            auto_crop=args.auto_crop,
            settle_max_s=args.settle_max_s,
            reflex_window_s=args.reflex_window_s,
            reflex_stagnation_s=args.reflex_stagnation_s,
            reflex_max_window_s=args.reflex_max_window_s,
            motion_snippets=bool(args.motion_snippets),
            motion_snippet_s=float(args.motion_snippet_s),
            motion_snippet_fps=float(args.motion_snippet_fps),
            motion_style=str(args.motion_style),
            motion_direction=str(args.motion_direction),
            motion_trail_opacity=float(args.motion_trail_opacity),
            motion_dual_calibration=bool(args.motion_dual_calibration),
            turn_step_gap_ms=args.turn_step_gap_ms,
            max_batch_steps=args.max_batch_steps,
            headless=False if args.human else (not args.headed),
            human_mode=args.human,
            resume_from_run=args.resume,
        ).validate()
        sync_runtime_toggles(cfg)
    except GGAFailClosedError as exc:
        print(f"[FAIL-CLOSED CONFIG] {exc.message}", file=sys.stderr)
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        sys.exit(2)

    runner = SessionRunner(cfg, on_event=on_event)
    result = runner.run()
    if result.get("status") == "failed":
        sys.exit(1)
