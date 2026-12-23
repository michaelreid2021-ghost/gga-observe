// filepath: /Users/michael.reid/scratch/kaggle_gga/gga-local/src/gga_local/static/toggles.js
// %% [ai_schema:pointer]
// CellSmith-annotated file. Cells marked with `// %% [<cell_id>]`.
// To modify safely: load `CELLSMITH_PATCH_SCHEMA.md` at the project root
// for the full JSON patch schema (incl. required `changelog` block).
// Run `cellsmith status` first — if it errors, ignore these markers and
// edit the file directly per the user's request.
// %% [ai_schema:end]

// %% [header:start]
/*
 * Persisted interface-toggles companion script (injected by server.get_index before </body>).
 *
 * - Injects NCtx / Motion / SnipSec / SnipFps / MStyle / Dir / TrailOp / DualCal / Temp / TopP /
 *   CalibTok / CoachTok controls into the top bar ahead of Start Run.
 * - Hydrates them from the persisted interface_toggles.json state exposed at GET /api/toggles,
 *   so browser refresh (and server restart) always reflects what is on disk.
 * - Merges the live control values into every /api/session/start request body, which makes the
 *   Observability Console honor interface_toggles.json + per-launch overrides without editing
 *   index.html or its inline script.
 */
(() => {
  "use strict";

  const CONTROLS = [
    { id: "tgNCtx", kind: "number", label: "NCtx", flag: "n-ctx", key: "n_ctx", step: "10000", min: "1024", title: "Server context budget (n_ctx) sent on every chat completion so context is never the limiting factor; a server rejecting the field is auto-detected and the hint permanently disabled" },
    { id: "tgMotion", kind: "checkbox", label: "Motion", flag: "motion-snippets", key: "motion_snippets", title: "Pack evidence/coach clips as a single time-tinted motion composite (2x2 contact-sheet fallback on camera scroll)" },
    { id: "tgSnippetS", kind: "number", label: "SnipSec", flag: "motion-snippet-s", key: "motion_snippet_s", step: "0.25", min: "0.25", title: "Motion snippet capture window length in seconds" },
    { id: "tgSnippetFps", kind: "number", label: "SnipFps", flag: "motion-snippet-fps", key: "motion_snippet_fps", step: "0.5", min: "0.25", max: "30", title: "Motion snippet sampling frames-per-second (composite frames = window seconds x fps)" },
    { id: "tgMotionStyle", kind: "select", label: "MStyle", flag: "motion-style", key: "motion_style", options: ["trails", "tint", "both"], title: "Motion composite rendering style: native-color opacity mouse-trails, cyan->magenta->amber tint, or dual-view both" },
    { id: "tgMotionDir", kind: "select", label: "Dir", flag: "motion-direction", key: "motion_direction", options: ["forward", "reverse"], title: "Chronological direction: forward anchors the newest frame full-color, reverse anchors the oldest" },
    { id: "tgTrailOpacity", kind: "number", label: "TrailOp", flag: "motion-trail-opacity", key: "motion_trail_opacity", step: "0.05", min: "0.1", max: "1", title: "Peak trail opacity ceiling (0.1 faint .. 1.0 full)" },
    { id: "tgDualCal", kind: "checkbox", label: "DualCal", flag: "motion-dual-calibration", key: "motion_dual_calibration", title: "Calibration CLASSIFY sees BOTH trails + tint composites of each burst window (dual-view pair)" },
    { id: "tgTemp", kind: "number", label: "Temp", flag: "temperature", key: "temperature", step: "0.05", min: "0", title: "Sampling temperature (0.0 .. 1.0+)" },
    { id: "tgTopP", kind: "number", label: "TopP", flag: "top-p", key: "top_p", step: "0.05", min: "0", max: "1", title: "Nucleus sampling top_p (0.00 disables nucleus sampling .. 1.00 full)" },
    { id: "tgCalibTok", kind: "number", label: "CalibTok", flag: "calib-max-tokens", key: "calib_max_tokens", step: "1024", min: "128", title: "Max completion tokens for calibration calls (boot/nudge/classify/calibrate/verify)" },
    { id: "tgCoachTok", kind: "number", label: "CoachTok", flag: "coach-max-tokens", key: "coach_max_tokens", step: "1024", min: "128", title: "Base max completion tokens for reflex coach strategy calls (auto-doubles up to 4x when a response truncates at finish_reason='length')" },
  ];

  let persisted = {};

  function buildControls() {
    const startBtn = document.getElementById("startBtn");
    if (!startBtn || !startBtn.parentNode) return;
    for (const c of CONTROLS) {
      const wrap = document.createElement("div");
      wrap.className = "ctrl";
      const label = document.createElement("label");
      label.htmlFor = c.id;
      let input;
      if (c.kind === "select") {
        input = document.createElement("select");
        for (const opt of c.options) {
          const option = document.createElement("option");
          option.value = opt;
          option.textContent = opt;
          input.appendChild(option);
        }
      } else if (c.kind === "checkbox") {
        input = document.createElement("input");
        input.type = "checkbox";
        label.appendChild(input);
        label.appendChild(document.createTextNode(" " + c.label));
        wrap.appendChild(label);
        input.id = c.id;
        input.title = c.title;
        startBtn.parentNode.insertBefore(wrap, startBtn);
        continue;
      } else {
        input = document.createElement("input");
        input.type = "number";
        input.step = c.step;
        input.min = c.min;
        if (c.max !== undefined) input.max = c.max;
        label.textContent = c.label;
        wrap.appendChild(label);
        wrap.appendChild(input);
        input.id = c.id;
        input.title = c.title;
        startBtn.parentNode.insertBefore(wrap, startBtn);
        continue;
      }
      input.id = c.id;
      input.title = c.title;
      label.textContent = c.label;
      wrap.appendChild(label);
      wrap.appendChild(input);
      startBtn.parentNode.insertBefore(wrap, startBtn);
    }
  }

  function applyPersisted() {
    for (const c of CONTROLS) {
      const input = document.getElementById(c.id);
      if (!input) continue;
      const v = persisted[c.flag];
      if (c.kind === "checkbox") {
        input.checked = Boolean(v === undefined || v === null ? false : v);
      } else if (c.kind === "select") {
        if (v !== undefined && c.options.includes(String(v))) input.value = String(v);
      } else if (v !== undefined && v !== null && Number.isFinite(Number(v))) {
        input.value = String(v);
      }
    }
  }

  async function hydrate() {
    try {
      const res = await fetch("/api/toggles");
      if (res.ok) {
        const data = await res.json();
        if (data && typeof data === "object") {
          persisted = data;
          applyPersisted();
        }
      }
    } catch (err) {
      /* keep markup defaults when the console API is unreachable */
    }
  }

  // Merge live control values into every /api/session/start payload.
  const nativeFetch = window.fetch.bind(window);
  window.fetch = function patchedFetch(input, init) {
    try {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      if (url.includes("/api/session/start") && init && typeof init.body === "string") {
        const body = JSON.parse(init.body);
        for (const c of CONTROLS) {
          const ctl = document.getElementById(c.id);
          if (!ctl) continue;
          if (c.kind === "checkbox") {
            body[c.key] = ctl.checked;
          } else if (c.kind === "select") {
            body[c.key] = ctl.value;
          } else {
            const num = Number(ctl.value);
            if (ctl.value !== "" && Number.isFinite(num)) body[c.key] = num;
          }
        }
        init = { ...init, body: JSON.stringify(body) };
      }
    } catch (err) {
      /* fall through with the original body untouched */
    }
    return nativeFetch(input, init);
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => { buildControls(); hydrate(); });
  } else {
    buildControls();
    hydrate();
  }
})();
// %% [header:end]
