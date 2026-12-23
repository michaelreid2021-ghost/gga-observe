"""Fail-closed HTTP client for llama-server (OpenAI-compatible vision + tool-calling API)."""
from __future__ import annotations

import copy
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import httpx

from .errors import LLMRequestError, ServerValidationError

_THINK_TAG_OPEN = chr(60) + "think" + chr(62)
_THINK_TAG_CLOSE = chr(60) + chr(47) + "think" + chr(62)
_THINK_RE = re.compile(
    r"^\s*" + re.escape(_THINK_TAG_OPEN) + r"(.*?)" + r"\s*" + re.escape(_THINK_TAG_CLOSE) + r"\s*(.*)$",
    re.DOTALL,
)
_EFFORTS_TUPLE_RE = re.compile(r"reasoning_effort\s+(?:not\s+in|in)\s+[\(\[]([^)\]]+)[\)\]]")

DEFAULT_TEMPERATURE: float = 1.0
DEFAULT_TOP_P: float = 0.95

# Wire-protocol profiles. "llama_server" is the native llama-server /props + OpenAI-style chat
# API; "lmstudio" is an LM Studio OpenAI-compatible server (/v1/chat/completions), which routes
# by model identifier (taken from /v1/models) and has no /props endpoint.
PROVIDERS: tuple[str, ...] = ("llama_server", "lmstudio")

IOLogger = Callable[[dict[str, Any]], None]

def resolve_default_sampling(
    temperature: float | None = None,
    top_p: float | None = None,
) -> tuple[float, float]:
    raw_t = os.environ.get("GGA_TEMPERATURE") if temperature is None else temperature
    raw_p = os.environ.get("GGA_TOP_P") if top_p is None else top_p
    try:
        eff_t = DEFAULT_TEMPERATURE if raw_t is None or str(raw_t).strip() == "" else float(raw_t)
    except Exception as exc:
        raise LLMRequestError(f"Invalid GGA_TEMPERATURE value: {raw_t!r}") from exc
    try:
        eff_p = DEFAULT_TOP_P if raw_p is None or str(raw_p).strip() == "" else float(raw_p)
    except Exception as exc:
        raise LLMRequestError(f"Invalid GGA_TOP_P value: {raw_p!r}") from exc
    if not math.isfinite(eff_t) or eff_t < 0.0:
        raise LLMRequestError(f"Sampling temperature must be finite and >= 0, got {eff_t!r}")
    if not math.isfinite(eff_p) or not (0.0 <= eff_p <= 1.0):
        raise LLMRequestError(f"Sampling top_p must be finite and in [0, 1] (0.0 disables nucleus sampling), got {eff_p!r}")
    return eff_t, eff_p


@dataclass(frozen=True, slots=True)
class ServerProps:
    server_url: str
    model_alias: str
    model_path: str
    vision_enabled: bool
    n_ctx: int | None
    total_slots: int | None
    build_info: str | None
    raw_props: dict[str, Any]
    supported_reasoning_efforts: tuple[str, ...] | None = None

    # %% [method:ServerProps.to_dict:start]
    def to_dict(self) -> dict[str, Any]:
        return {
            "server_url": self.server_url,
            "model_alias": self.model_alias,
            "model_path": self.model_path,
            "vision_enabled": self.vision_enabled,
            "n_ctx": self.n_ctx,
            "total_slots": self.total_slots,
            "build_info": self.build_info,
            "supported_reasoning_efforts": (
                list(self.supported_reasoning_efforts)
                if self.supported_reasoning_efforts is not None
                else None
            ),
        }
    # %% [method:ServerProps.to_dict:end]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: str | None
    tool_calls: list[dict[str, Any]]
    assistant_message: dict[str, Any]
    reasoning_content: str | None
    finish_reason: str | None
    usage: dict[str, Any]
    timings: dict[str, Any]
    latency_s: float
    raw_response: dict[str, Any]


def sanitize_request_body_for_log(
    payload: dict[str, Any],
    image_url_to_name: dict[str, str] | None,
) -> dict[str, Any]:
    """Deep-copy raw llama request payload, replacing only image data URIs with <image_name>."""
    sanitized = copy.deepcopy(payload)
    messages = sanitized.get("messages")
    if not isinstance(messages, list):
        return sanitized

    mapping = image_url_to_name if image_url_to_name is not None else {}
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            img_obj = part.get("image_url")
            if not isinstance(img_obj, dict) or not isinstance(img_obj.get("url"), str):
                raise LLMRequestError(
                    f"Malformed image_url part at messages[{msg_idx}].content[{part_idx}]",
                    details={"msg_index": msg_idx, "part_index": part_idx, "part": part},
                )
            url = img_obj["url"]
            if url.startswith("data:image/"):
                image_name = mapping.get(url)
                if not isinstance(image_name, str) or not image_name.strip():
                    raise LLMRequestError(
                        f"Unmapped data:image/ attachment at messages[{msg_idx}].content[{part_idx}]",
                        details={"msg_index": msg_idx, "part_index": part_idx, "url_prefix": url[:64]},
                    )
                img_obj["url"] = f"<{image_name.strip()}>"

    return sanitized


def _extract_ordered_image_names(sanitized_payload: dict[str, Any]) -> list[str]:
    """Return image names in exact wire appearance order (deduplicated, never alphabetically sorted)."""
    ordered: list[str] = []
    seen: set[str] = set()
    messages = sanitized_payload.get("messages")
    if not isinstance(messages, list):
        return ordered
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            img_obj = part.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, dict) else None
            if isinstance(url, str) and url.startswith("<") and url.endswith(">") and len(url) > 2:
                name = url[1:-1]
                if name not in seen:
                    seen.add(name)
                    ordered.append(name)
    return ordered

def parse_supported_reasoning_efforts(chat_template: Any) -> tuple[str, ...] | None:
    """Extract allowed reasoning_effort strings declared by a server's Jinja chat_template, if any."""
    if not isinstance(chat_template, str) or not chat_template:
        return None
    m = _EFFORTS_TUPLE_RE.search(chat_template)
    if not m:
        return None
    vals = tuple(dict.fromkeys(re.findall(r"['\"]([A-Za-z0-9_-]+)['\"]", m.group(1))))
    return vals if vals else None


def validate_props_payload(server_url: str, data: Any) -> ServerProps:
    """Validate /props response strictly; fail closed if vision or model metadata is missing."""
    if not isinstance(data, dict):
        raise ServerValidationError(
            f"Expected JSON object from {server_url}/props, got {type(data).__name__}",
            details={"server_url": server_url, "payload": data},
        )

    modalities = data.get("modalities")
    if not isinstance(modalities, dict):
        raise ServerValidationError(
            f"Server /props at {server_url} is missing 'modalities' object",
            details={"server_url": server_url, "props": data},
        )

    vision = modalities.get("vision")
    if vision is not True:
        raise ServerValidationError(
            f"llama-server at {server_url} does not have vision enabled (modalities.vision={vision!r}). "
            "Start llama-server with --mmproj <mmproj.gguf>.",
            details={"server_url": server_url, "modalities": modalities, "model_path": data.get("model_path")},
        )

    model_path = data.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ServerValidationError(
            f"llama-server at {server_url} returned empty or invalid 'model_path': {model_path!r}",
            details={"server_url": server_url, "props": data},
        )

    model_alias = data.get("model_alias")
    if not isinstance(model_alias, str) or not model_alias.strip():
        model_alias = model_path

    n_ctx = None
    default_gen = data.get("default_generation_settings")
    if isinstance(default_gen, dict) and isinstance(default_gen.get("n_ctx"), int):
        n_ctx = default_gen["n_ctx"]

    total_slots = data.get("total_slots") if isinstance(data.get("total_slots"), int) else None
    build_info = data.get("build_info") if isinstance(data.get("build_info"), str) else None
    supported_efforts = parse_supported_reasoning_efforts(data.get("chat_template"))

    return ServerProps(
        server_url=server_url,
        model_alias=model_alias,
        model_path=model_path,
        vision_enabled=True,
        n_ctx=n_ctx,
        total_slots=total_slots,
        build_info=build_info,
        raw_props=data,
        supported_reasoning_efforts=supported_efforts,
    )


def extract_reasoning_and_content(
    raw_content: str | None, explicit_reasoning: str | None
) -> tuple[str | None, str | None]:
    """Separate optional <think>...</think> reasoning from assistant content."""
    reasoning = (
        explicit_reasoning.strip()
        if isinstance(explicit_reasoning, str) and explicit_reasoning.strip()
        else None
    )
    if raw_content is None:
        return reasoning, None
    match = _THINK_RE.match(raw_content)
    if match:
        think_body = match.group(1).strip()
        remainder = match.group(2).strip()
        if reasoning is None and think_body:
            reasoning = think_body
        return reasoning, remainder
    return reasoning, raw_content


class LlamaServerClient:
    """Synchronous fail-closed client for llama-server and LM Studio (OpenAI-compatible) chat APIs."""
    # %% [method:LlamaServerClient.__init__:start]
    def __init__(
        self,
        server_url: str,
        *,
        provider: str = "llama_server",
        model_id: str | None = None,
        on_io: IOLogger | None = None,
        on_io_start: IOLogger | None = None,
        transport: httpx.BaseTransport | None = None,
        default_temperature: float | None = None,
        default_top_p: float | None = None,
        default_n_ctx: int | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise ServerValidationError(
                f"Unknown provider {provider!r}; expected one of {list(PROVIDERS)}",
                details={"provider": provider, "allowed": list(PROVIDERS)},
            )
        self.provider = provider
        if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
            raise ServerValidationError(
                f"model_id must be None or a non-empty string, got {model_id!r}",
                details={"model_id": model_id},
            )
        self.model_id = model_id.strip() if isinstance(model_id, str) else None
        self._resolved_model_id: str | None = None
        url = server_url.strip().rstrip("/")
        if provider == "lmstudio" and url.endswith("/v1"):
            # Accept both "http://127.0.0.1:1234" and OpenAI-style ".../v1" base URLs.
            url = url[: -len("/v1")]
        self.server_url = url
        self.default_temperature, self.default_top_p = resolve_default_sampling(default_temperature, default_top_p)
        if default_n_ctx is None:
            self.default_n_ctx = 0
        else:
            n_ctx_val = int(default_n_ctx)
            if n_ctx_val < 1024:
                raise ServerValidationError(
                    f"default_n_ctx must be an integer >= 1024 or None, got {default_n_ctx!r}",
                    details={"default_n_ctx": default_n_ctx},
                )
            self.default_n_ctx = n_ctx_val
        # One-way auto-disable: if the server 400s specifically on the extra n_ctx field,
        # the stripped retry succeeds and every later call omits the hint.
        self._n_ctx_rejected = False
        self._on_io = on_io
        self._on_io_start = on_io_start
        self._call_index = 0
        self.supported_reasoning_efforts: tuple[str, ...] | None = None
        # User requirement: no per-turn timeouts during local testing.
        self._client = httpx.Client(timeout=None, transport=transport)
    # %% [method:LlamaServerClient.__init__:end]

    # %% [method:LlamaServerClient.set_io_logger:start]
    def set_io_logger(self, on_io: IOLogger | None) -> None:
        self._on_io = on_io
    # %% [method:LlamaServerClient.set_io_logger:end]

    # %% [method:LlamaServerClient.set_io_start_logger:start]
    def set_io_start_logger(self, on_io_start: IOLogger | None) -> None:
        self._on_io_start = on_io_start
    # %% [method:LlamaServerClient.set_io_start_logger:end]

    # %% [method:LlamaServerClient.close:start]
    def close(self) -> None:
        self._client.close()
    # %% [method:LlamaServerClient.close:end]

    # %% [method:LlamaServerClient._emit_io:start]
    def _emit_io(self, entry: dict[str, Any]) -> None:
        if self._on_io is not None:
            self._on_io(entry)
    # %% [method:LlamaServerClient._emit_io:end]

    # %% [method:LlamaServerClient._emit_io_start:start]
    def _emit_io_start(self, entry: dict[str, Any]) -> None:
        if self._on_io_start is not None:
            self._on_io_start(entry)
    # %% [method:LlamaServerClient._emit_io_start:end]

    # %% [method:LlamaServerClient.verify_server:start]
    def verify_server(self, *, tap: bool = False) -> ServerProps:
        if self.provider == "lmstudio":
            props = self._verify_lmstudio_server()
            if tap:
                self.probe_model(self._resolved_model_id or self.model_id or "")
            return props
        url = f"{self.server_url}/props"
        try:
            resp = self._client.get(url, timeout=10.0)
        except Exception as exc:
            raise ServerValidationError(
                f"Failed to reach llama-server at {url}: {exc}",
                details={"url": url, "exception": repr(exc)},
            ) from exc

        props_error: ServerValidationError | None = None
        if resp.status_code == 200:
            data: Any = None
            try:
                data = resp.json()
            except Exception as exc:
                props_error = ServerValidationError(
                    f"GET {url} returned invalid JSON: {exc}",
                    details={"url": url, "body": resp.text[:2000]},
                )
            if data is not None and isinstance(data, dict) and isinstance(data.get("modalities"), dict):
                props = validate_props_payload(self.server_url, data)
                self.supported_reasoning_efforts = props.supported_reasoning_efforts
                return props
            if props_error is None:
                props_error = ServerValidationError(
                    f"Server /props at {url} is missing 'modalities' object",
                    details={"server_url": url, "props": data},
                )
        else:
            hint = (
                " OpenAI-compatible servers (e.g. LM Studio) are adopted automatically via /v1/models;"
                " they must have exactly one model loaded or an explicit model_id."
                if resp.status_code == 404
                else ""
            )
            props_error = ServerValidationError(
                f"GET {url} returned HTTP {resp.status_code}{hint}: {resp.text[:500]}",
                details={"url": url, "status_code": resp.status_code, "body": resp.text[:2000]},
            )

        # Dev-harness convenience: /props carries no llama-server identity, so adopt the URL as an
        # OpenAI-compatible server (e.g. LM Studio) when it lists models there.
        try:
            catalog = self.discover_lms_models()
        except ServerValidationError:
            raise props_error from None
        self.provider = "lmstudio"
        model_id, catalog = self._resolve_lmstudio_model_id(catalog)
        self.model_id = model_id
        props = self._lmstudio_props(catalog, model_id, auto_detected=True)
        if tap:
            self.probe_model(model_id)
        return props
    # %% [method:LlamaServerClient.verify_server:end]

    # %% [method:LlamaServerClient._fetch_lmstudio_native_models:start]
    def _fetch_lmstudio_native_models(self) -> list[dict[str, Any]] | None:
        # GET /api/v1/models is LM Studio's native listing: it separates downloaded models
        # (available) from running instances (loaded). Returns None when the endpoint is
        # unsupported (404 or a non-native body shape) so callers can fall back to the plain
        # OpenAI /v1/models listing.
        # NOTE: LM Studio only populates loaded_instances for MLX-runtime loads; GGUF runtime
        # loads are served but reported as empty, so load state cannot be trusted as the sole
        # selection signal (hence explicit model_id matching against variant strings).
        url = f"{self.server_url}/api/v1/models"
        try:
            resp = self._client.get(url, timeout=10.0)
        except Exception as exc:
            raise ServerValidationError(
                f"Failed to reach LM Studio at {url}: {exc}",
                details={"url": url, "exception": repr(exc)},
            ) from exc

        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise ServerValidationError(
                f"GET {url} returned HTTP {resp.status_code}: {resp.text[:500]}",
                details={"url": url, "status_code": resp.status_code, "body": resp.text[:2000]},
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise ServerValidationError(
                f"GET {url} returned invalid JSON: {exc}",
                details={"url": url, "body": resp.text[:2000]},
            ) from exc

        entries = data.get("models") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            # Not the native shape (e.g. an OpenAI-style body at the same path): fall back.
            return None

        models: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") != "llm":
                continue  # skip embedding, decision, and malformed entries
            key = entry.get("key")
            if not isinstance(key, str) or not key.strip():
                continue
            instance_ids: list[str] = []
            raw_instances = entry.get("loaded_instances")
            if isinstance(raw_instances, list):
                for inst in raw_instances:
                    inst_id = inst.get("id") if isinstance(inst, dict) else None
                    if not isinstance(inst_id, str) or not inst_id.strip():
                        inst_id = inst.get("key") if isinstance(inst, dict) else None
                    if isinstance(inst_id, str) and inst_id.strip() and inst_id not in instance_ids:
                        instance_ids.append(inst_id)
            variants: list[str] = []
            raw_variants = entry.get("variants")
            if isinstance(raw_variants, list):
                for variant in raw_variants:
                    if isinstance(variant, str) and variant.strip() and variant not in variants:
                        variants.append(variant.strip())
            display_name = entry.get("display_name")
            capabilities = entry.get("capabilities")
            models.append(
                {
                    "key": key,
                    "display_name": display_name if isinstance(display_name, str) and display_name.strip() else None,
                    "loaded": bool(instance_ids),
                    "instance_ids": instance_ids,
                    "variants": variants,
                    "capabilities": capabilities if isinstance(capabilities, dict) else None,
                }
            )
        return models
    # %% [method:LlamaServerClient._fetch_lmstudio_native_models:end]

    # %% [method:LlamaServerClient._fetch_lmstudio_model_ids:start]
    def _fetch_lmstudio_model_ids(self) -> list[str]:
        # OpenAI-compatible fallback: /v1/models cannot report loaded-vs-available, so every
        # listed id is treated as a load-state-unknown candidate (legacy pre-native behavior).
        url = f"{self.server_url}/v1/models"
        try:
            resp = self._client.get(url, timeout=10.0)
        except Exception as exc:
            raise ServerValidationError(
                f"Failed to reach model listing at {url}: {exc}",
                details={"url": url, "exception": repr(exc)},
            ) from exc

        if resp.status_code != 200:
            raise ServerValidationError(
                f"GET {url} returned HTTP {resp.status_code}: {resp.text[:500]}",
                details={"url": url, "status_code": resp.status_code, "body": resp.text[:2000]},
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise ServerValidationError(
                f"GET {url} returned invalid JSON: {exc}",
                details={"url": url, "body": resp.text[:2000]},
            ) from exc

        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise ServerValidationError(
                f"GET {url} is missing the OpenAI 'data' model list",
                details={"url": url, "body": data},
            )
        return [
            e["id"]
            for e in entries
            if isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"].strip()
        ]
    # %% [method:LlamaServerClient._fetch_lmstudio_model_ids:end]

    # %% [method:LlamaServerClient._resolve_lmstudio_model_id:start]
    def _resolve_lmstudio_model_id(
        self, catalog: dict[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        result = self.discover_lms_models() if catalog is None else catalog
        models: list[dict[str, Any]] = result["models"]
        loaded = [m for m in models if m["loaded"]]

        if self.model_id is not None:
            for model in models:
                if (
                    self.model_id == model["key"]
                    or self.model_id in model["instance_ids"]
                    or self.model_id in model.get("variants", ())
                ):
                    return self.model_id, result
            raise LLMRequestError(
                f"LM Studio at {self.server_url} has no selectable LLM model {self.model_id!r}",
                details={
                    "model_id": self.model_id,
                    "available_model_keys": [m["key"] for m in models],
                    "available_model_variants": sorted({v for m in models for v in m.get("variants", ())}),
                    "loaded_instance_ids": [i for m in loaded for i in m["instance_ids"]],
                },
            )

        if len(loaded) == 1:
            return loaded[0]["instance_ids"][0], result
        if not loaded:
            raise LLMRequestError(
                f"LM Studio at {self.server_url} has 0 LLM models loaded ({len(models)} available); "
                "load a model in LM Studio or select a model_id (JIT-loading will load it on demand)",
                details={"available_model_keys": [m["key"] for m in models]},
            )
        raise LLMRequestError(
            f"LM Studio at {self.server_url} has {len(loaded)} LLM models loaded; select one",
            details={
                "loaded_instance_ids": [i for m in loaded for i in m["instance_ids"]],
                "loaded_model_keys": [m["key"] for m in loaded],
            },
        )
    # %% [method:LlamaServerClient._resolve_lmstudio_model_id:end]

    # %% [method:LlamaServerClient._verify_lmstudio_server:start]
    def _verify_lmstudio_server(self) -> ServerProps:
        # Loaded-state comes from /api/v1/models; vision/tool capability flags are surfaced
        # from the selected model's metadata when the native endpoint provides them.
        catalog = self.discover_lms_models()
        model_id, catalog = self._resolve_lmstudio_model_id(catalog)
        return self._lmstudio_props(catalog, model_id, auto_detected=False)
    # %% [method:LlamaServerClient._verify_lmstudio_server:end]

    # %% [method:LlamaServerClient._lmstudio_props:start]
    def _lmstudio_props(
        self, catalog: dict[str, Any], model_id: str, *, auto_detected: bool
    ) -> ServerProps:
        self._resolved_model_id = model_id
        models: list[dict[str, Any]] = catalog["models"]
        selected = next(
            m
            for m in models
            if model_id == m["key"] or model_id in m["instance_ids"] or model_id in m.get("variants", ())
        )
        loaded = [m for m in models if m["loaded"]]
        return ServerProps(
            server_url=self.server_url,
            model_alias=f"LM Studio: {selected['display_name'] or selected['key']}",
            model_path=selected["key"],
            vision_enabled=True,
            n_ctx=None,
            total_slots=None,
            build_info=(
                "auto-detected:lmstudio-openai-compatible" if auto_detected else "lmstudio-openai-compatible"
            ),
            raw_props={
                "provider": "lmstudio",
                "auto_detected": auto_detected,
                "native_model_api": catalog["native"],
                "available_model_keys": [m["key"] for m in models],
                "loaded_instance_ids": [i for m in loaded for i in m["instance_ids"]],
                "capabilities": selected["capabilities"],
                "modality_check": "declared" if selected["capabilities"] is None else "metadata",
            },
            supported_reasoning_efforts=None,
        )
    # %% [method:LlamaServerClient._lmstudio_props:end]

    # %% [method:LlamaServerClient.discover_lms_models:start]
    def discover_lms_models(self) -> dict[str, Any]:
        """Catalog for the UI model picker and id resolution.

        Returns {"native": bool, "models": [{key, display_name, loaded, instance_ids, capabilities}]}.
        native=False means the OpenAI /v1/models fallback was used (loaded state unavailable).
        """
        if not self.server_url.startswith(("http://", "https://")):
            raise ServerValidationError(
                f"server_url must be an http(s):// URL, got {self.server_url!r}",
                details={"server_url": self.server_url},
            )
        native = self._fetch_lmstudio_native_models()
        if native is not None:
            return {"native": True, "models": [dict(m) for m in native]}
        return {
            "native": False,
            "models": [
                {
                    "key": key,
                    "display_name": None,
                    "loaded": True,
                    "instance_ids": [key],
                    "capabilities": None,
                }
                for key in self._fetch_lmstudio_model_ids()
            ],
        }
    # %% [method:LlamaServerClient.discover_lms_models:end]

    # %% [method:LlamaServerClient.probe_model:start]
    def probe_model(
        self,
        model_id: str,
        *,
        max_tokens: int = 1,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        """Tap /v1/chat/completions with a minimal ping for `model_id`.

        Confirms the selected model is actually servable and — because LM Studio
        JIT-loads on first request — triggers loading when it is not yet resident.
        Fail-closed on transport errors, non-200 responses, or malformed bodies.
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise LLMRequestError(
                "probe_model requires a non-empty model_id",
                details={"model_id": model_id},
            )
        url = f"{self.server_url}/v1/chat/completions"
        payload = {
            "model": model_id.strip(),
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": max_tokens,
            "stream": False,
        }
        started = time.monotonic()
        try:
            resp = self._client.post(url, json=payload, timeout=timeout_s)
        except Exception as exc:
            raise LLMRequestError(
                f"Model probe against {url} failed for {model_id!r}: {exc}",
                details={"model_id": model_id, "url": url, "exception": repr(exc)},
            ) from exc
        if resp.status_code != 200:
            raise LLMRequestError(
                f"Model probe for {model_id!r} returned HTTP {resp.status_code}: {resp.text[:500]}",
                details={"model_id": model_id, "url": url, "status_code": resp.status_code, "body": resp.text[:2000]},
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise LLMRequestError(
                f"Model probe for {model_id!r} returned invalid JSON: {exc}",
                details={"model_id": model_id, "url": url, "body": resp.text[:2000]},
            ) from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        return {
            "model": data.get("model") if isinstance(data, dict) else None,
            "latency_s": round(time.monotonic() - started, 3),
            "finish_reason": choices[0].get("finish_reason")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else None,
        }
    # %% [method:LlamaServerClient.probe_model:end]

    # %% [method:LlamaServerClient._normalize_template_kwargs:start]
    def _normalize_template_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        out = dict(kwargs)
        efforts = self.supported_reasoning_efforts
        if not efforts:
            return out
        req = out.get("reasoning_effort")
        if isinstance(req, str) and req not in efforts:
            if req == "medium" and "high" in efforts:
                out["reasoning_effort"] = "high"
            elif req == "high" and "medium" in efforts:
                out["reasoning_effort"] = "medium"
            else:
                raise LLMRequestError(
                    f"Requested reasoning_effort {req!r} is unsupported by server template {list(efforts)}",
                    details={"requested": req, "supported_reasoning_efforts": list(efforts)},
                )
        return out
    # %% [method:LlamaServerClient._normalize_template_kwargs:end]

    # %% [method:LlamaServerClient.chat_completion:start]
    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float | None = None,
        top_p: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        call_kind: str = "chat",
        image_url_to_name: dict[str, str] | None = None,
    ) -> LLMResponse:
        url = f"{self.server_url}/v1/chat/completions"
        eff_temp = self.default_temperature if temperature is None else float(temperature)
        eff_top_p = self.default_top_p if top_p is None else float(top_p)
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "stream": False,
        }
        # Default server context budget (default_n_ctx >= 1024): sent so n_ctx is never the
        # limiting factor; servers that reject the unknown field self-heal via the 400 retry below.
        if self.default_n_ctx > 0 and not self._n_ctx_rejected:
            payload["n_ctx"] = self.default_n_ctx
        if self.provider == "lmstudio":
            # LM Studio routes by model identifier; llama-server rejects an unexpected field here.
            if self._resolved_model_id is None:
                self._resolved_model_id, _ = self._resolve_lmstudio_model_id()
            payload["model"] = self._resolved_model_id
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = self._normalize_template_kwargs(chat_template_kwargs)

        sanitized_payload = sanitize_request_body_for_log(payload, image_url_to_name)
        image_names = _extract_ordered_image_names(sanitized_payload) or list(
            dict.fromkeys((image_url_to_name or {}).values())
        )
        self._call_index += 1
        call_index = self._call_index
        timestamp = datetime.now(timezone.utc).isoformat()
        self._emit_io_start(
            {
                "timestamp": timestamp,
                "call_index": call_index,
                "call_kind": call_kind,
                "url": url,
                "request_body": sanitized_payload,
                "image_names": image_names,
            }
        )

        t0 = time.monotonic()
        try:
            resp = self._client.post(url, json=payload)
        except Exception as exc:
            latency_s = time.monotonic() - t0
            self._emit_io(
                {
                    "timestamp": timestamp,
                    "call_index": call_index,
                    "call_kind": call_kind,
                    "url": url,
                    "latency_s": round(latency_s, 3),
                    "status_code": None,
                    "transport_error": repr(exc),
                    "request_body": sanitized_payload,
                    "image_names": image_names,
                    "response_body_raw": None,
                }
            )
            raise LLMRequestError(
                f"HTTP request to {url} failed: {exc}",
                details={"url": url, "exception": repr(exc)},
            ) from exc

        if resp.status_code == 400 and "n_ctx" in payload:
            # Field-rejection resilience: one stripped retry; if it no longer 400s about n_ctx,
            # the server does not accept the hint and we disable it permanently for this client.
            stripped_payload = {k: v for k, v in payload.items() if k != "n_ctx"}
            retry_resp = self._client.post(url, json=stripped_payload)
            if retry_resp.status_code != 400 or "n_ctx" not in retry_resp.text:
                self._n_ctx_rejected = True
                payload = stripped_payload
                sanitized_payload = sanitize_request_body_for_log(payload, image_url_to_name)
                resp = retry_resp

        latency_s = time.monotonic() - t0

        raw_response_text = resp.text
        self._emit_io(
            {
                "timestamp": timestamp,
                "call_index": call_index,
                "call_kind": call_kind,
                "url": url,
                "latency_s": round(latency_s, 3),
                "status_code": resp.status_code,
                "transport_error": None,
                "request_body": sanitized_payload,
                "image_names": image_names,
                "response_body_raw": raw_response_text,
            }
        )

        if resp.status_code != 200:
            raise LLMRequestError(
                f"POST {url} returned HTTP {resp.status_code}: {raw_response_text[:1000]}",
                details={
                    "url": url,
                    "status_code": resp.status_code,
                    "body": raw_response_text[:4000],
                    "latency_s": round(latency_s, 3),
                },
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise LLMRequestError(
                f"POST {url} returned non-JSON body: {raw_response_text[:1000]}",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            ) from exc

        if not isinstance(data, dict):
            raise LLMRequestError(
                f"Response from {url} is not a JSON object: {str(data)[:500]}",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMRequestError(
                f"Response from {url} is missing non-empty 'choices' list",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            )

        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise LLMRequestError(
                f"Response from {url} is missing 'message' object",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            )

        message = first["message"]
        raw_content = message.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise LLMRequestError(
                f"Response from {url} has non-string 'message.content': {type(raw_content).__name__}",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            )

        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls is None:
            tool_calls: list[dict[str, Any]] = []
        elif isinstance(raw_tool_calls, list):
            tool_calls = raw_tool_calls
        else:
            raise LLMRequestError(
                f"Response from {url} has non-list 'message.tool_calls': {type(raw_tool_calls).__name__}",
                details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
            )

        finish_reason = first.get("finish_reason")

        if tools is not None and tool_choice == "required":
            if not tool_calls and finish_reason != "length":
                raise LLMRequestError(
                    f"tool_choice='required' but llama-server returned no tool_calls (finish_reason={finish_reason!r})",
                    details={"url": url, "status_code": resp.status_code},
                )
            # finish_reason='length' with no tool_calls is budget exhaustion, not a
            # technical fault: the partial response is returned so the caller can
            # double its completion budget and resubmit (fail-closed stays the
            # caller's responsibility once its retry ladder is exhausted).
        else:
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise LLMRequestError(
                    f"Response from {url} is missing or empty 'message.content'",
                    details={"url": url, "status_code": resp.status_code, "latency_s": round(latency_s, 3)},
                )

        reasoning_content, clean_content = extract_reasoning_and_content(
            raw_content, message.get("reasoning_content")
        )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}

        return LLMResponse(
            content=clean_content,
            tool_calls=tool_calls,
            assistant_message=dict(message),
            reasoning_content=reasoning_content,
            finish_reason=finish_reason,
            usage=usage,
            timings=timings,
            latency_s=round(latency_s, 3),
            raw_response=data,
        )
    # %% [method:LlamaServerClient.chat_completion:end]

# placeholder

def chat_completion_with_repair(
    client: LlamaServerClient,
    messages: list[dict[str, Any]],
    *,
    parse_fn: Callable[[LLMResponse], Any],
    max_retries: int = 2,
    error_types: tuple[type[BaseException], ...] = (Exception,),
    **chat_kwargs: Any,
) -> Any:
    """Tool-calling completion whose malformed/unparseable AI responses are repaired in-conversation.

    Resilience-phase contract: when ``parse_fn`` rejects the response (any exception in
    ``error_types``), the rejected assistant message is appended to the conversation together
    with a user turn carrying the concrete error and a directive to resubmit a corrected tool
    call -- the same shape as a multi-turn conversation with a human partner -- and the
    completion retries, up to ``max_retries`` times. The final parse error re-raises fail-closed
    (unchanged message/details) once the retries are exhausted.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    conversation = [dict(m) for m in messages]
    last_error: Exception | None = None
    for _attempt in range(int(max_retries) + 1):
        resp = client.chat_completion(conversation, **chat_kwargs)
        try:
            return parse_fn(resp)
        except error_types as exc:
            last_error = exc
            assistant_msg = resp.assistant_message
            if not isinstance(assistant_msg, dict) or assistant_msg.get("role") != "assistant":
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": resp.tool_calls,
                }
            err_text = str(exc)
            if len(err_text) > 4000:
                err_text = err_text[:4000] + " ...[truncated]"
            conversation = [
                *conversation,
                copy.deepcopy(assistant_msg),
                {
                    "role": "user",
                    "content": (
                        f"Your previous response was rejected as malformed/invalid: {err_text}\n\n"
                        "Resubmit the corrected tool call now, referencing the same attached "
                        "images; emit ONLY the corrected tool call, no prose."
                    ),
                },
            ]
    assert last_error is not None
    raise last_error


def normalize_tool_arg_keys(obj: Any) -> Any:
    """Recursively strip leading/trailing whitespace from JSON dict keys without overwriting collisions."""
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            nk = k.strip() if isinstance(k, str) else k
            if isinstance(nk, str) and not nk:
                nk = k
            elif nk != k and (nk in obj or nk in cleaned):
                nk = k
            cleaned[nk] = normalize_tool_arg_keys(v)
        return cleaned
    if isinstance(obj, list):
        return [normalize_tool_arg_keys(item) for item in obj]
    return obj
