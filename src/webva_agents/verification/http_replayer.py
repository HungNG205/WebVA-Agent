"""Differential HTTP Replayer strictly locked to 127.0.0.1 / localhost."""

from __future__ import annotations

import hashlib
import html
import json
import re
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from ..config import ReplayConfig, TargetConfig
from ..ingestion.normalizer import PASSIVE_CONFIG_CLASSES
from ..redaction import redact_canary_copy, redact_replay_diff_copy
from ..schemas import HttpSnapshot, ReplayDiff, TargetCanary, VerificationCase
from .response_cleaner import _is_binary_payload, clean_http_body, extract_contrastive_windows

ALLOWED_LOCAL_HOSTNAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_REQ_LINE_RE = re.compile(r"^[A-Z]+\s+\S+\s+HTTP/\d", re.IGNORECASE)
_RESP_STATUS_RE = re.compile(r"^HTTP/\d(?:\.\d)?\s+(\d{3})\b", re.IGNORECASE)
_AUTH_GATE_PATH_RE = re.compile(
    r"/(?:login|signin|sign-in|auth|oauth|sso)(?:/|$|\?)",
    re.IGNORECASE,
)

_HOP_BY_HOP_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "keep-alive",
        "proxy-connection",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "accept-encoding",
        "user-agent",
    }
)
_AUTH_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "cookie",
        "x-api-key",
        "x-auth-token",
        "x-access-token",
        "proxy-authorization",
    }
)

# Pure passive HTTP control classes (headers, Set-Cookie flags, static CORS, Cache-Control, banners)
# eligible for Selective Replay skip when ZAP traditional-json-plus already includes raw HTTP messages.
# Explicitly excludes Active Class I, Class II (file/JS/error/timestamp), user_agent_fuzzer_info, and directory_listing_info.
SELECTIVE_SKIP_REPLAY_CLASSES: frozenset[str] = frozenset(
    {
        "missing_security_header",
        "missing_csp_header",
        "missing_x_frame_options",
        "missing_x_content_type_options",
        "missing_hsts_header",
        "missing_referrer_policy",
        "missing_coop_coep_header",
        "missing_permissions_policy",
        "server_banner_leak",
        "x_powered_by_leak",
        "permissive_cors_global",
        "cookie_missing_flags",
        "cache_control_info",
    }
)

SENSITIVE_HEADER_KEYS: tuple[str, ...] = (
    "location",
    "set-cookie",
    "access-control-allow-origin",
    "access-control-allow-credentials",
    "content-security-policy",
    "x-frame-options",
    "x-content-type-options",
    "strict-transport-security",
    "cross-origin-opener-policy",
    "cross-origin-embedder-policy",
    "permissions-policy",
    "cache-control",
    "server",
    "x-powered-by",
    "content-type",
)


def extract_origin(url: str) -> str:
    """Extract normalized scheme://netloc origin from a URL."""
    parts = urlsplit((url or "").strip())
    if not parts.scheme or not parts.netloc:
        return ""
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def assert_local_replay_url(url: str) -> str:
    """Hard safety lock: allow HTTP replay ONLY to 127.0.0.1, localhost, or ::1."""
    parts = urlsplit((url or "").strip())
    if parts.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported replay URL scheme (expected http/https): {url!r}")
    hostname = (parts.hostname or "").lower()
    if hostname not in ALLOWED_LOCAL_HOSTNAMES:
        raise ValueError(
            f"Refused non-local HTTP replay target '{hostname}' in URL {url!r}. "
            "WebVA-Agents strictly restricts HTTP replay to 127.0.0.1 / localhost."
        )
    return url


def _set_header_ci(headers: dict[str, str], name: str, value: str) -> None:
    """Set an HTTP header replacing any existing entry with the same case-insensitive name."""
    target = name.strip().lower()
    for existing in list(headers.keys()):
        if existing.lower() == target:
            del headers[existing]
    headers[name.strip()] = value


def _merge_headers_ci(*dicts: dict[str, str]) -> dict[str, str]:
    """Merge HTTP header dictionaries left-to-right with case-insensitive override."""
    merged: dict[str, str] = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if k and k.strip():
                _set_header_ci(merged, k, v)
    return merged


def _extract_raw_request_headers_preserve_case(raw_request: str) -> tuple[dict[str, str], str]:
    """Split a raw HTTP request into headers (preserving case) and body (handles header-only requests too)."""
    if not raw_request:
        return {}, ""
    sep = "\r\n\r\n" if "\r\n\r\n" in raw_request else ("\n\n" if "\n\n" in raw_request else None)
    if sep is not None:
        head_part, body_part = raw_request.split(sep, 1)
    else:
        head_part, body_part = raw_request, ""
    lines = [ln for ln in head_part.splitlines() if ln.strip()]
    if not lines:
        return {}, body_part
    start_idx = 1 if _REQ_LINE_RE.match(lines[0].strip()) else 0
    headers: dict[str, str] = {}
    for line in lines[start_idx:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not key:
            continue
        if key.lower() == "cookie":
            existing_key = next((ek for ek in headers if ek.lower() == "cookie"), None)
            if existing_key is not None:
                headers[existing_key] = f"{headers[existing_key]}; {val}" if val else headers[existing_key]
                continue
        _set_header_ci(headers, key, val)
    return headers, body_part


def _parse_raw_response_message(raw_response: str) -> tuple[int, dict[str, str], str]:
    """Extract HTTP status code, case-preserved response headers, and body from ZAP raw_response."""
    if not raw_response:
        return 0, {}, ""
    sep = "\r\n\r\n" if "\r\n\r\n" in raw_response else ("\n\n" if "\n\n" in raw_response else None)
    if sep is not None:
        head_part, body_part = raw_response.split(sep, 1)
    else:
        head_part, body_part = raw_response, ""
    lines = [ln for ln in head_part.splitlines() if ln.strip()]
    if not lines:
        return 0, {}, body_part
    m = _RESP_STATUS_RE.match(lines[0].strip())
    if not m:
        return 0, {}, body_part
    status = int(m.group(1))
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not key:
            continue
        existing = next((ek for ek in headers if ek.lower() == key.lower()), None)
        if existing is not None:
            joiner = "\n" if key.lower() == "set-cookie" else ", "
            headers[existing] = f"{headers[existing]}{joiner}{val}" if val else headers[existing]
        else:
            headers[key] = val
    return status, headers, body_part


def _parse_raw_response_status_and_headers(raw_response: str) -> tuple[int, dict[str, str]]:
    """Extract HTTP status code and lowercase response headers from ZAP raw_response."""
    status, headers, _ = _parse_raw_response_message(raw_response)
    return status, {k.lower(): v for k, v in headers.items()}


def _is_auth_gate_response(status_code: int, headers: dict[str, str]) -> bool:
    """Return True if an HTTP response indicates an authentication wall (401 or redirect to login)."""
    if status_code == 401:
        return True
    if status_code in {301, 302, 303, 307, 308}:
        loc = ""
        for k, v in headers.items():
            if k.lower() == "location":
                loc = v
                break
        if loc:
            loc_path = urlsplit(loc).path or loc
            if _AUTH_GATE_PATH_RE.search(loc_path):
                return True
    return False


def _build_attack_and_baseline_requests(
    case: VerificationCase,
    *,
    baseline_value: str,
) -> tuple[tuple[str, str, dict[str, str], str], tuple[str, str, dict[str, str], str]]:
    """Construct (R_atk, R_base) tuples: (method, url, extra_headers, body_str)."""
    url = assert_local_replay_url(case.uri)
    method = (case.method or "GET").upper()
    parts = urlsplit(url)
    q_pairs = parse_qsl(parts.query, keep_blank_values=True)

    raw_hdrs_cased, raw_body = _extract_raw_request_headers_preserve_case(case.raw_request)
    raw_hdrs = {k.lower(): v for k, v in raw_hdrs_cased.items()}
    forwarded_hdrs = {
        k: v
        for k, v in raw_hdrs_cased.items()
        if k.lower() not in _HOP_BY_HOP_REQUEST_HEADERS and k.lower() not in _AUTH_REQUEST_HEADERS
    }

    atk_headers: dict[str, str] = dict(forwarded_hdrs)
    base_headers: dict[str, str] = dict(forwarded_hdrs)
    atk_body = ""
    base_body = ""

    param = (case.param_name or "").strip()
    payload = case.attack_payload or ""

    # Explicit HTTP header parameter (e.g., ZAP "Header User-Agent" / "Header X-Forwarded-For")
    if param.lower().startswith("header "):
        target_header = param[7:].strip()
        if target_header:
            orig_val = raw_hdrs.get(target_header.lower(), "")
            _set_header_ci(atk_headers, target_header, payload or orig_val or "test")
            _set_header_ci(base_headers, target_header, baseline_value)
            body_out = raw_body if method in {"POST", "PUT", "PATCH"} else ""
            return (method, url, atk_headers, body_out), (method, url, base_headers, body_out)

    if method in {"POST", "PUT", "PATCH"}:
        # Passive header/cookie/CORS findings report a response header name in `param`, not a request body field.
        if case.normalized_vuln_class in PASSIVE_CONFIG_CLASSES:
            return (method, url, atk_headers, raw_body), (method, url, base_headers, raw_body)

        raw_ct = raw_hdrs.get("content-type", "").lower()

        parsed_json: dict[str, Any] | None = None
        if raw_body.strip():
            try:
                loaded = json.loads(raw_body)
                if isinstance(loaded, dict):
                    parsed_json = loaded
            except ValueError:
                parsed_json = None

        param_in_query = bool(param and q_pairs and any(k.lower() == param.lower() for k, _ in q_pairs))
        param_in_json = bool(
            param and parsed_json is not None and any(k.lower() == param.lower() for k in parsed_json.keys())
        )

        # If parameter lives in URL query string and not in JSON body, perturb query string while preserving raw_body.
        if param_in_query and not param_in_json and (not raw_body.strip() or parsed_json is not None):
            base_pairs = [
                (k, baseline_value if k.lower() == param.lower() else v)
                for k, v in q_pairs
            ]
            atk_pairs = list(q_pairs)
            if payload and not any(k.lower() == param.lower() and payload in v for k, v in atk_pairs):
                atk_pairs = [
                    (k, payload if k.lower() == param.lower() else v)
                    for k, v in q_pairs
                ]
            atk_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(atk_pairs), ""))
            base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(base_pairs), ""))
            return (method, atk_url, atk_headers, raw_body), (method, base_url, base_headers, raw_body)

        if parsed_json is not None:
            atk_obj = dict(parsed_json)
            base_obj = dict(parsed_json)
            if param:
                matched_key = next((k for k in parsed_json.keys() if k.lower() == param.lower()), param)
                atk_obj[matched_key] = payload if payload else atk_obj.get(matched_key, "test")
                base_obj[matched_key] = baseline_value
            _set_header_ci(atk_headers, "Content-Type", "application/json")
            _set_header_ci(base_headers, "Content-Type", "application/json")
            atk_body = json.dumps(atk_obj, ensure_ascii=False)
            base_body = json.dumps(base_obj, ensure_ascii=False)
        elif "application/json" in raw_ct and param:
            _set_header_ci(atk_headers, "Content-Type", "application/json")
            _set_header_ci(base_headers, "Content-Type", "application/json")
            atk_body = json.dumps({param: payload or "test"}, ensure_ascii=False)
            base_body = json.dumps({param: baseline_value}, ensure_ascii=False)
        elif raw_body.strip() and "=" in raw_body and ("application/x-www-form-urlencoded" in raw_ct or not raw_ct):
            orig_pairs = parse_qsl(raw_body.strip(), keep_blank_values=True)
            if param:
                found_param = any(k.lower() == param.lower() for k, _ in orig_pairs)
                if found_param:
                    atk_pairs = [
                        (k, (payload or v or "test") if k.lower() == param.lower() else v)
                        for k, v in orig_pairs
                    ]
                    base_pairs = [
                        (k, baseline_value if k.lower() == param.lower() else v)
                        for k, v in orig_pairs
                    ]
                else:
                    atk_pairs = [*orig_pairs, (param, payload or "test")]
                    base_pairs = [*orig_pairs, (param, baseline_value)]
                atk_body = urlencode(atk_pairs)
                base_body = urlencode(base_pairs)
            else:
                atk_body = raw_body
                base_body = raw_body
            _set_header_ci(atk_headers, "Content-Type", "application/x-www-form-urlencoded")
            _set_header_ci(base_headers, "Content-Type", "application/x-www-form-urlencoded")
        elif raw_body:
            if raw_ct:
                _set_header_ci(atk_headers, "Content-Type", raw_hdrs["content-type"])
                _set_header_ci(base_headers, "Content-Type", raw_hdrs["content-type"])
            atk_body = raw_body
            base_body = raw_body.replace(payload, baseline_value) if (payload and payload in raw_body) else raw_body
        elif param:
            _set_header_ci(atk_headers, "Content-Type", "application/x-www-form-urlencoded")
            _set_header_ci(base_headers, "Content-Type", "application/x-www-form-urlencoded")
            atk_body = urlencode({param: payload or "test"})
            base_body = urlencode({param: baseline_value})
        return (method, url, atk_headers, atk_body), (method, url, base_headers, base_body)

    if param and q_pairs and not (case.normalized_vuln_class in PASSIVE_CONFIG_CLASSES and not payload):
        base_pairs = [
            (k, baseline_value if k.lower() == param.lower() else v)
            for k, v in q_pairs
        ]
        atk_pairs = list(q_pairs)
        if payload and not any(k.lower() == param.lower() and payload in v for k, v in atk_pairs):
            atk_pairs = [
                (k, payload if k.lower() == param.lower() else v)
                for k, v in q_pairs
            ]
        atk_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(atk_pairs), ""))
        base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(base_pairs), ""))
        return (method, atk_url, atk_headers, ""), (method, base_url, base_headers, "")

    if param and payload and not param.lower().startswith("header "):
        atk_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode([(param, payload)]), ""))
        base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode([(param, baseline_value)]), ""))
        return (method, atk_url, atk_headers, ""), (method, base_url, base_headers, "")

    if case.normalized_vuln_class in {
        "backup_file_disclosure",
        "exposed_env_file",
        "exposed_metrics_endpoint",
        "exposed_api_docs",
        "source_code_disclosure",
        "directory_listing",
        "directory_listing_info",
    }:
        base_path = f"{parts.path.rstrip('/')}_{baseline_value}.nonexistent"
        base_url = urlunsplit((parts.scheme, parts.netloc, base_path, "", ""))
        return (method, url, atk_headers, ""), (method, base_url, base_headers, "")

    base_url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode([("_webva_probe", baseline_value)]), ""))
    return (method, url, atk_headers, ""), (method, base_url, base_headers, "")


def _extract_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() in SENSITIVE_HEADER_KEYS}


def _detect_raw_reflection(
    *,
    payload: str,
    atk_snapshot: HttpSnapshot,
    base_snapshot: HttpSnapshot,
    atk_full_raw: str | None = None,
    base_full_raw: str | None = None,
) -> bool:
    p = (payload or "").strip()
    if len(p) < 2:
        return False
    atk_body_text = atk_full_raw if atk_full_raw is not None else atk_snapshot.raw_body
    base_body_text = base_full_raw if base_full_raw is not None else base_snapshot.raw_body
    atk_surface = (
        atk_body_text
        + "\n"
        + atk_snapshot.response_headers.get("location", "")
        + "\n"
        + atk_snapshot.response_headers.get("Location", "")
    )
    base_surface = (
        base_body_text
        + "\n"
        + base_snapshot.response_headers.get("location", "")
        + "\n"
        + base_snapshot.response_headers.get("Location", "")
    )
    return (p in atk_surface) and (p not in base_surface)


def _compute_auth_fingerprint(
    auth_headers: dict[str, str] | None,
    cookies: dict[str, str] | None,
) -> str:
    """Compute a one-way SHA-256[:16] digest of effective per-case auth credentials (never storing secrets)."""
    norm_hdrs = sorted(
        (k.strip().lower(), str(v).strip())
        for k, v in (auth_headers or {}).items()
        if k and k.strip() and str(v).strip()
    )
    norm_cookies = sorted(
        (k.strip(), str(v).strip())
        for k, v in (cookies or {}).items()
        if k and k.strip()
    )
    if not norm_hdrs and not norm_cookies:
        return ""
    blob = json.dumps({"h": norm_hdrs, "c": norm_cookies}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def build_replay_cache_key(
    case: VerificationCase,
    *,
    scan_auth_mode: str = "unknown",
    replay_auth_context: str = "unknown",
    auth_fingerprint: str = "",
    selective_passive_replay: bool = True,
) -> str:
    """Build collision-free replay_cache key bound to (case_id, dataset_id, evidence_hash, auth_context, mode)."""
    ds = (case.dataset_id or "").strip().casefold() or "-"
    evh = (case.evidence_hash or "").strip() or "-"
    fp = (auth_fingerprint or "").strip() or "none"
    mode_tag = "sel" if selective_passive_replay else "live"
    return f"{case.case_id}|{ds}|{evh}|{scan_auth_mode}|{replay_auth_context}|{fp}|{mode_tag}"


def _sanitize_loaded_replay_diff(diff: ReplayDiff) -> ReplayDiff:
    """Backfill legacy fields and sanitize binary/null bodies on a loaded ReplayDiff."""
    diff.from_cache = True
    if not diff.response_content_type:
        diff.response_content_type = (
            diff.attack_snapshot.response_headers.get("content-type")
            or diff.attack_snapshot.response_headers.get("Content-Type")
            or ""
        )
    if not diff.timing_samples_delta_ms and diff.elapsed_ms_delta == 0.0:
        diff.elapsed_ms_delta = round(
            diff.attack_snapshot.elapsed_ms - diff.baseline_snapshot.elapsed_ms, 2
        )
    for snap_attr, win_attr in (
        ("attack_snapshot", "context_window_atk"),
        ("baseline_snapshot", "context_window_base"),
    ):
        snap = getattr(diff, snap_attr)
        ct = (
            snap.response_headers.get("content-type")
            or snap.response_headers.get("Content-Type")
            or diff.response_content_type
            or ""
        )
        win = getattr(diff, win_attr) or ""
        is_bin, _ = _is_binary_payload(snap.cleaned_body or snap.raw_body or win, ct)
        if is_bin or "\x00" in snap.cleaned_body or "\x00" in win:
            cleaned = clean_http_body(snap.raw_body or snap.cleaned_body or win, content_type=ct)
            snap.cleaned_body = cleaned
            setattr(diff, win_attr, cleaned[:1200])
    return diff


def load_replay_cache_entries(cache_path: str | Path) -> dict[str, ReplayDiff]:
    """Load persisted ReplayDiff entries preserving their exact on-disk composite cache keys."""
    p = Path(cache_path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    out: dict[str, ReplayDiff] = {}
    for raw_key, payload in raw.items():
        try:
            diff = _sanitize_loaded_replay_diff(ReplayDiff.model_validate(payload))
            stored_key = diff.cache_key or str(raw_key)
            out[stored_key] = diff
        except Exception:
            continue
    return out


def _entry_matches_case_identity(diff: ReplayDiff, case: VerificationCase) -> bool:
    """Verify strict (case_id, dataset_id, evidence_hash) identity match against a VerificationCase."""
    if diff.case_id != case.case_id:
        return False
    case_ds = (case.dataset_id or "").strip().casefold()
    diff_ds = (diff.dataset_id or "").strip().casefold()
    if case_ds:
        if diff_ds != case_ds:
            return False
    elif diff_ds:
        return False
    case_evh = (case.evidence_hash or "").strip()
    diff_evh = (diff.evidence_hash or "").strip()
    if case_evh:
        if diff_evh != case_evh:
            return False
    elif diff_evh:
        return False
    return True


def load_replay_cache(
    cache_path: str | Path,
    *,
    cases: Sequence[VerificationCase] | None = None,
    target_config: TargetConfig | None = None,
    replay_config: ReplayConfig | None = None,
) -> dict[str, ReplayDiff]:
    """Load persisted ReplayDiff map keyed by case_id (strictly scoped by dataset_id + evidence_hash + auth when provided)."""
    entries = load_replay_cache_entries(cache_path)
    if cases is None:
        return {diff.case_id: diff for diff in entries.values()}
    helper_replayer = (
        LocalHttpReplayer(
            target_config=target_config,
            replay_config=replay_config or ReplayConfig(),
        )
        if target_config is not None
        else None
    )
    try:
        matched: dict[str, ReplayDiff] = {}
        for case in cases:
            if helper_replayer is not None:
                exact = helper_replayer._find_valid_cached_diff(case, entries)
                if exact is not None:
                    matched[case.case_id] = exact
                    continue
            best_clean: ReplayDiff | None = None
            best_any: ReplayDiff | None = None
            for diff in entries.values():
                if not _entry_matches_case_identity(diff, case):
                    continue
                best_any = diff
                if not diff.attack_snapshot.error and not diff.baseline_snapshot.error:
                    best_clean = diff
            chosen = best_clean or best_any
            if chosen is not None:
                matched[case.case_id] = chosen
        return matched
    finally:
        if helper_replayer is not None:
            helper_replayer.close()


def save_replay_cache(
    cache_path: str | Path,
    diffs: dict[str, ReplayDiff],
    *,
    redact: bool = True,
) -> Path:
    """Persist ReplayDiff dictionary to replay_cache.json with sensitive auth/session tokens redacted."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        (d.cache_key or k): (redact_replay_diff_copy(d) if redact else d).model_dump(mode="json")
        for k, d in diffs.items()
    }
    p.write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_canary_cache(cache_path: str | Path) -> dict[str, TargetCanary]:
    """Load persisted TargetCanary map keyed by normalized origin from target_canary.json."""
    p = Path(cache_path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    out: dict[str, TargetCanary] = {}
    for origin_key, payload in raw.items():
        try:
            canary = TargetCanary.model_validate(payload)
            norm_origin = extract_origin(canary.origin) or str(origin_key).strip().rstrip("/").lower()
            canary.origin = norm_origin
            out[norm_origin] = canary
        except Exception:
            continue
    return out


def save_canary_cache(
    cache_path: str | Path,
    canaries: dict[str, TargetCanary],
    *,
    redact: bool = True,
) -> Path:
    """Persist TargetCanary dictionary keyed by normalized origin to target_canary.json (redacted)."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        (extract_origin(c.origin) or k.strip().rstrip("/").lower()): (
            redact_canary_copy(c) if redact else c
        ).model_dump(mode="json")
        for k, c in canaries.items()
    }
    p.write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


class LocalHttpReplayer:
    """Sends contrastive (R_atk, R_base) HTTP pairs strictly to localhost with cache support."""

    def __init__(
        self,
        *,
        target_config: TargetConfig,
        replay_config: ReplayConfig,
        client: httpx.Client | None = None,
    ) -> None:
        self.target_config = target_config
        self.replay_config = replay_config
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=replay_config.timeout_seconds,
            follow_redirects=replay_config.allow_redirects,
            verify=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LocalHttpReplayer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _resolve_case_auth(
        self,
        case: VerificationCase,
    ) -> tuple[
        dict[str, str],
        dict[str, str] | None,
        Literal["authenticated", "session_cookie_present", "unauthenticated", "unknown"],
        Literal["auth", "unauth", "unknown"],
        bool,
    ]:
        """Resolve per-case auth headers/cookies separating scan_auth_mode from raw session-header presence."""
        raw_hdrs, _ = _extract_raw_request_headers_preserve_case(case.raw_request)
        raw_auth_hdrs = {
            k: v
            for k, v in raw_hdrs.items()
            if k.lower() in _AUTH_REQUEST_HEADERS and v.strip()
        }
        has_explicit_auth_hdr = any(
            k.lower() != "cookie" for k in raw_auth_hdrs.keys()
        )
        req_has_session = bool(case.original_auth_present is True or raw_auth_hdrs)
        cfg_auth_hdrs = dict(self.target_config.auth_headers or {})
        cfg_cookies = dict(self.target_config.cookies or {})
        has_cfg_auth = bool(cfg_auth_hdrs or cfg_cookies)
        scan_mode: Literal["auth", "unauth", "unknown"] = "auth" if has_cfg_auth else "unauth"

        if case.original_auth_present is False:
            return {}, None, "unauthenticated", scan_mode, False
        if case.original_auth_present is True:
            if has_cfg_auth:
                return cfg_auth_hdrs, (cfg_cookies or None), "authenticated", "auth", True
            # No live auth configured: distinguish explicit Authorization/API-key from anonymous session cookie (e.g. PHP PHPSESSID).
            ctx: Literal["authenticated", "session_cookie_present"] = (
                "authenticated" if has_explicit_auth_hdr else "session_cookie_present"
            )
            return raw_auth_hdrs, None, ctx, "unauth", True

        # Legacy traditional-json (original_auth_present is None): backward-compatible behavior
        if has_cfg_auth:
            return cfg_auth_hdrs, (cfg_cookies or None), "authenticated", "auth", req_has_session
        if raw_auth_hdrs:
            ctx = "authenticated" if has_explicit_auth_hdr else "session_cookie_present"
            return raw_auth_hdrs, None, ctx, "unknown", True
        return {}, None, "unauthenticated", "unauth", False

    def _send_single_with_full_body(
        self,
        *,
        method: str,
        url: str,
        extra_headers: dict[str, str],
        body: str,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> tuple[HttpSnapshot, str, str]:
        assert_local_replay_url(url)
        eff_auth = self.target_config.auth_headers if auth_headers is None else auth_headers
        eff_cookies = (
            (self.target_config.cookies or None)
            if (auth_headers is None and cookies is None)
            else (cookies or None)
        )
        # Build Cookie header explicitly and clear httpx client cookie jar so Set-Cookie never bleeds across cases.
        cookie_hdr: dict[str, str] = {}
        if eff_cookies and not any(k.lower() == "cookie" for k in extra_headers):
            existing_auth_cookie = next(
                (v for k, v in eff_auth.items() if k.lower() == "cookie"),
                "",
            )
            extra_cookie_str = "; ".join(f"{k}={v}" for k, v in eff_cookies.items())
            if existing_auth_cookie and extra_cookie_str:
                cookie_hdr["Cookie"] = f"{existing_auth_cookie}; {extra_cookie_str}"
            elif extra_cookie_str:
                cookie_hdr["Cookie"] = extra_cookie_str
        headers = _merge_headers_ci(
            {"User-Agent": "WebVA-Agents/3.0 (Local-Lab-Verifier)"},
            eff_auth,
            cookie_hdr,
            extra_headers,
        )
        t0 = time.perf_counter()
        try:
            self._client.cookies.clear()
            resp = self._client.request(
                method=method,
                url=url,
                headers=headers,
                content=body.encode("utf-8") if body else None,
                follow_redirects=self.replay_config.allow_redirects,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_body = resp.text
            resp_headers: dict[str, str] = {}
            for hk, hv in resp.headers.multi_items():
                existing_hk = next((ek for ek in resp_headers if ek.lower() == hk.lower()), None)
                if existing_hk is not None:
                    joiner = "\n" if hk.lower() == "set-cookie" else ", "
                    resp_headers[existing_hk] = f"{resp_headers[existing_hk]}{joiner}{hv}" if hv else resp_headers[existing_hk]
                else:
                    resp_headers[hk] = hv
            ct = resp_headers.get("content-type", resp_headers.get("Content-Type", ""))
            full_cleaned = clean_http_body(
                raw_body,
                content_type=ct,
                max_chars=None,
            )
            cleaned = full_cleaned[: self.replay_config.max_cleaned_body_chars]
            snap = HttpSnapshot(
                method=method,
                url=url,
                request_headers=headers,
                request_body=body,
                status_code=resp.status_code,
                response_headers=resp_headers,
                raw_body=raw_body[:16000],
                cleaned_body=cleaned,
                body_length=len(raw_body.encode("utf-8", errors="ignore")),
                elapsed_ms=elapsed_ms,
                error=None,
            )
            return snap, raw_body, full_cleaned
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            snap = HttpSnapshot(
                method=method,
                url=url,
                request_headers=headers,
                request_body=body,
                status_code=0,
                elapsed_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            )
            return snap, "", ""

    def _send_single(
        self,
        *,
        method: str,
        url: str,
        extra_headers: dict[str, str],
        body: str,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> HttpSnapshot:
        snap, _, _ = self._send_single_with_full_body(
            method=method,
            url=url,
            extra_headers=extra_headers,
            body=body,
            auth_headers=auth_headers,
            cookies=cookies,
        )
        return snap

    def _build_passive_diff_from_raw(self, case: VerificationCase) -> ReplayDiff | None:
        """Build a point-in-time ReplayDiff from ZAP traditional-json-plus messages without live replay."""
        url = assert_local_replay_url(case.uri)
        orig_status, orig_resp_hdrs, orig_resp_body = _parse_raw_response_message(case.raw_response)
        if orig_status <= 0:
            return None
        orig_req_hdrs, orig_req_body = _extract_raw_request_headers_preserve_case(case.raw_request)
        case_auth_headers, case_cookies, replay_auth_context, scan_auth_mode, req_has_session = (
            self._resolve_case_auth(case)
        )
        auth_fp = _compute_auth_fingerprint(case_auth_headers, case_cookies)
        cache_key = build_replay_cache_key(
            case,
            scan_auth_mode=scan_auth_mode,
            replay_auth_context=replay_auth_context,
            auth_fingerprint=auth_fp,
            selective_passive_replay=self.replay_config.selective_passive_replay,
        )
        resp_ct = next(
            (v for k, v in orig_resp_hdrs.items() if k.lower() == "content-type"),
            "",
        )
        full_cleaned = clean_http_body(
            orig_resp_body,
            content_type=resp_ct,
            max_chars=None,
        )
        cleaned = full_cleaned[: self.replay_config.max_cleaned_body_chars]
        snap = HttpSnapshot(
            method=(case.method or "GET").upper(),
            url=url,
            request_headers=orig_req_hdrs,
            request_body=orig_req_body,
            status_code=orig_status,
            response_headers=orig_resp_hdrs,
            raw_body=orig_resp_body[:16000],
            cleaned_body=cleaned,
            body_length=len(orig_resp_body.encode("utf-8", errors="ignore")),
            elapsed_ms=0.0,
            error=None,
        )
        sens_headers = _extract_sensitive_headers(orig_resp_hdrs)
        win_atk, win_base = extract_contrastive_windows(
            atk_body=full_cleaned or orig_resp_body,
            base_body=full_cleaned or orig_resp_body,
            attack_payload=case.attack_payload,
            scanner_evidence=case.scanner_evidence,
            radius=self.replay_config.window_radius_chars,
        )
        summary = (
            f"source=zap_original_passive (selective replay skipped); "
            f"status: {orig_status}; length: {snap.body_length}B; "
            f"auth={replay_auth_context}; sensitive_headers={len(sens_headers)}"
        )
        return ReplayDiff(
            case_id=case.case_id,
            dataset_id=case.dataset_id,
            evidence_hash=case.evidence_hash,
            cache_key=cache_key,
            auth_fingerprint=auth_fp,
            attack_snapshot=snap,
            baseline_snapshot=snap.model_copy(deep=True),
            status_delta=0,
            length_delta=0,
            elapsed_ms_delta=0.0,
            timing_samples_delta_ms=[],
            timing_anomaly_confirmed=False,
            raw_reflection=False,
            sensitive_headers=sens_headers,
            response_content_type=resp_ct,
            context_window_atk=win_atk,
            context_window_base=win_base,
            diff_summary=summary,
            evidence_source="zap_original_passive",
            scan_auth_mode=scan_auth_mode,
            request_has_session_header=req_has_session,
            replay_auth_context=replay_auth_context,
            auth_gate_blocked=False,
            from_cache=False,
        )

    def replay_case(self, case: VerificationCase) -> ReplayDiff:
        """Execute Selective Replay: reuse original ZAP passive control messages or run live (R_atk, R_base)."""
        if (
            self.replay_config.selective_passive_replay
            and case.has_original_http_messages
            and case.normalized_vuln_class in SELECTIVE_SKIP_REPLAY_CLASSES
            and not (case.attack_payload or "").strip()
            and case.raw_response
        ):
            passive_diff = self._build_passive_diff_from_raw(case)
            if passive_diff is not None:
                return passive_diff

        (atk_m, atk_u, atk_h, atk_b), (base_m, base_u, base_h, base_b) = (
            _build_attack_and_baseline_requests(
                case,
                baseline_value=self.replay_config.baseline_value,
            )
        )
        case_auth_headers, case_cookies, replay_auth_context, scan_auth_mode, req_has_session = (
            self._resolve_case_auth(case)
        )
        auth_fp = _compute_auth_fingerprint(case_auth_headers, case_cookies)
        cache_key = build_replay_cache_key(
            case,
            scan_auth_mode=scan_auth_mode,
            replay_auth_context=replay_auth_context,
            auth_fingerprint=auth_fp,
            selective_passive_replay=self.replay_config.selective_passive_replay,
        )
        atk_snap, atk_full_raw, atk_full_cleaned = self._send_single_with_full_body(
            method=atk_m,
            url=atk_u,
            extra_headers=atk_h,
            body=atk_b,
            auth_headers=case_auth_headers,
            cookies=case_cookies,
        )
        base_snap, base_full_raw, base_full_cleaned = self._send_single_with_full_body(
            method=base_m,
            url=base_u,
            extra_headers=base_h,
            body=base_b,
            auth_headers=case_auth_headers,
            cookies=case_cookies,
        )

        # Two-Step Timing Confirmation (jitter-immune blind SQLi / command-injection detection):
        # Supports fast baselines (< timing_max_base_ms) AND slow endpoints (<= max(timing_max_base_ms, 5000ms))
        # when the injected response exhibits a strong, reproducible relative slowdown (>= 2.0x baseline and >= threshold).
        initial_delta_ms = round(atk_snap.elapsed_ms - base_snap.elapsed_ms, 2)
        timing_deltas: list[float] = [initial_delta_ms]
        timing_confirmed = False
        slow_base_cap_ms = max(
            float(self.replay_config.timing_max_base_ms),
            float(getattr(self.replay_config, "timing_slow_base_cap_ms", 12000.0)),
        )
        initial_fast_ok = base_snap.elapsed_ms < self.replay_config.timing_max_base_ms
        initial_ratio_ok = (
            base_snap.elapsed_ms <= slow_base_cap_ms
            and base_snap.elapsed_ms > 0.0
            and atk_snap.elapsed_ms >= 2.0 * base_snap.elapsed_ms
        )
        if (
            atk_snap.error is None
            and base_snap.error is None
            and initial_delta_ms >= self.replay_config.timing_threshold_ms
            and (initial_fast_ok or initial_ratio_ok)
            and self.replay_config.timing_confirm_repeats > 0
        ):
            atk_samples = [atk_snap.elapsed_ms]
            base_samples = [base_snap.elapsed_ms]
            all_ok = True
            for _ in range(self.replay_config.timing_confirm_repeats):
                c_atk = self._send_single(
                    method=atk_m,
                    url=atk_u,
                    extra_headers=atk_h,
                    body=atk_b,
                    auth_headers=case_auth_headers,
                    cookies=case_cookies,
                )
                c_base = self._send_single(
                    method=base_m,
                    url=base_u,
                    extra_headers=base_h,
                    body=base_b,
                    auth_headers=case_auth_headers,
                    cookies=case_cookies,
                )
                if c_atk.error is not None or c_base.error is not None:
                    all_ok = False
                    break
                timing_deltas.append(round(c_atk.elapsed_ms - c_base.elapsed_ms, 2))
                atk_samples.append(c_atk.elapsed_ms)
                base_samples.append(c_base.elapsed_ms)
            median_delta_ms = round(float(statistics.median(timing_deltas)), 2)
            median_atk_ms = float(statistics.median(atk_samples))
            median_base_ms = float(statistics.median(base_samples))
            fast_confirmed = max(base_samples) < self.replay_config.timing_max_base_ms
            ratio_confirmed = (
                max(base_samples) <= slow_base_cap_ms
                and median_base_ms > 0.0
                and median_atk_ms >= 2.0 * median_base_ms
                and min(timing_deltas) >= 0.7 * self.replay_config.timing_threshold_ms
            )
            timing_confirmed = (
                all_ok
                and median_delta_ms >= self.replay_config.timing_threshold_ms
                and (fast_confirmed or ratio_confirmed)
            )
        else:
            median_delta_ms = initial_delta_ms

        status_delta = atk_snap.status_code - base_snap.status_code
        length_delta = atk_snap.body_length - base_snap.body_length
        raw_refl = _detect_raw_reflection(
            payload=case.attack_payload,
            atk_snapshot=atk_snap,
            base_snapshot=base_snap,
            atk_full_raw=atk_full_raw,
            base_full_raw=base_full_raw,
        )
        sens_headers = _extract_sensitive_headers(atk_snap.response_headers)
        resp_ct = (
            atk_snap.response_headers.get("content-type")
            or atk_snap.response_headers.get("Content-Type")
            or ""
        )

        # Detect unexpected auth-gate block on authenticated cases (401 or redirect to login)
        auth_gate_blocked = False
        if (
            case.original_auth_present is True
            and atk_snap.error is None
            and base_snap.error is None
            and _is_auth_gate_response(atk_snap.status_code, atk_snap.response_headers)
            and _is_auth_gate_response(base_snap.status_code, base_snap.response_headers)
        ):
            orig_status, orig_hdrs = _parse_raw_response_status_and_headers(case.raw_response)
            if orig_status == 0 or not _is_auth_gate_response(orig_status, orig_hdrs):
                auth_gate_blocked = True

        # Extract contrastive windows on FULL untruncated bodies so large JS/HTML evidence is never lost.
        # For raw reflection or HTML-markup payloads (e.g. XSS), preserve exact raw markup (<script> vs &lt;script&gt;)
        # because BeautifulSoup.get_text() strips HTML tags and unescapes HTML entities.
        payload_s = (case.attack_payload or "").strip()
        preserve_raw_markup = False
        if atk_full_raw and payload_s:
            has_html_chars = any(ch in payload_s for ch in "<>\"'")
            if raw_refl and has_html_chars:
                preserve_raw_markup = True
            elif has_html_chars and (
                payload_s.lower() in atk_full_raw.lower()
                or html.escape(payload_s).lower() in atk_full_raw.lower()
            ):
                preserve_raw_markup = True

        if preserve_raw_markup:
            win_atk_src = atk_full_raw.replace("\x00", "")
            win_base_src = (base_full_raw or base_snap.raw_body or "").replace("\x00", "")
        else:
            win_atk_src = atk_full_cleaned or atk_full_raw or atk_snap.cleaned_body or atk_snap.raw_body
            win_base_src = base_full_cleaned or base_full_raw or base_snap.cleaned_body or base_snap.raw_body

        win_atk, win_base = extract_contrastive_windows(
            atk_body=win_atk_src,
            base_body=win_base_src,
            attack_payload=case.attack_payload,
            scanner_evidence=case.scanner_evidence,
            radius=self.replay_config.window_radius_chars,
        )
        summary = (
            f"status: {atk_snap.status_code} vs {base_snap.status_code} (delta={status_delta:+d}); "
            f"length: {atk_snap.body_length}B vs {base_snap.body_length}B (delta={length_delta:+d}B); "
            f"timing_delta={median_delta_ms:+.1f}ms (confirmed={timing_confirmed}); "
            f"raw_reflection={raw_refl}; auth={replay_auth_context}; auth_gate_blocked={auth_gate_blocked}; "
            f"sensitive_headers={len(sens_headers)}"
        )
        return ReplayDiff(
            case_id=case.case_id,
            dataset_id=case.dataset_id,
            evidence_hash=case.evidence_hash,
            cache_key=cache_key,
            auth_fingerprint=auth_fp,
            attack_snapshot=atk_snap,
            baseline_snapshot=base_snap,
            status_delta=status_delta,
            length_delta=length_delta,
            elapsed_ms_delta=median_delta_ms,
            timing_samples_delta_ms=timing_deltas,
            timing_anomaly_confirmed=timing_confirmed,
            raw_reflection=raw_refl,
            sensitive_headers=sens_headers,
            response_content_type=resp_ct,
            context_window_atk=win_atk,
            context_window_base=win_base,
            diff_summary=summary,
            scan_auth_mode=scan_auth_mode,
            request_has_session_header=req_has_session,
            replay_auth_context=replay_auth_context,
            auth_gate_blocked=auth_gate_blocked,
            from_cache=False,
        )

    def _expected_cache_identity(self, case: VerificationCase) -> tuple[str, str, str, str]:
        """Compute expected (cache_key, scan_auth_mode, replay_auth_context, auth_fingerprint) without network I/O."""
        auth_hdrs, cookies, replay_auth_context, scan_auth_mode, _ = self._resolve_case_auth(case)
        auth_fp = _compute_auth_fingerprint(auth_hdrs, cookies)
        key = build_replay_cache_key(
            case,
            scan_auth_mode=scan_auth_mode,
            replay_auth_context=replay_auth_context,
            auth_fingerprint=auth_fp,
            selective_passive_replay=self.replay_config.selective_passive_replay,
        )
        return key, scan_auth_mode, replay_auth_context, auth_fp

    def _find_valid_cached_diff(
        self,
        case: VerificationCase,
        existing_entries: dict[str, ReplayDiff],
    ) -> ReplayDiff | None:
        """Look up a cached ReplayDiff strictly matching (case_id, dataset_id, evidence_hash, auth, mode) with no network error."""
        expected_key, scan_mode, auth_ctx, auth_fp = self._expected_cache_identity(case)

        def _is_usable(diff: ReplayDiff) -> bool:
            if diff.attack_snapshot.error or diff.baseline_snapshot.error:
                return False
            if not _entry_matches_case_identity(diff, case):
                return False
            if diff.scan_auth_mode != scan_mode or diff.replay_auth_context != auth_ctx:
                return False
            if diff.auth_fingerprint and diff.auth_fingerprint != auth_fp:
                return False
            if not self.replay_config.selective_passive_replay and diff.evidence_source == "zap_original_passive":
                return False
            return True

        direct = existing_entries.get(expected_key)
        if direct is not None and _is_usable(direct):
            return direct

        # Backward compatibility for legacy caches keyed only by case_id (strictly same untagged identity & auth)
        legacy = existing_entries.get(case.case_id)
        if legacy is not None and not legacy.cache_key and _is_usable(legacy):
            return legacy
        return None

    def replay_all(
        self,
        cases: list[VerificationCase],
        *,
        cache_path: str | Path | None = None,
        write_cache_path: str | Path | None = None,
        use_cache: bool = True,
    ) -> dict[str, ReplayDiff]:
        """Replay all cases using composite (case_id, dataset_id, evidence_hash, auth, mode) cache keys."""
        existing_entries = load_replay_cache_entries(cache_path) if (use_cache and cache_path) else {}
        results: dict[str, ReplayDiff] = {}
        persisted_for_run: dict[str, ReplayDiff] = {}

        for case in cases:
            if use_cache:
                cached = self._find_valid_cached_diff(case, existing_entries)
                if cached is not None:
                    results[case.case_id] = cached
                    persisted_for_run[cached.cache_key or case.case_id] = cached
                    continue
            fresh = self.replay_case(case)
            results[case.case_id] = fresh
            persisted_for_run[fresh.cache_key or case.case_id] = fresh

        target_write = write_cache_path if write_cache_path is not None else cache_path
        if target_write is not None:
            same_file = cache_path is not None and Path(target_write).resolve() == Path(cache_path).resolve()
            to_save = {**existing_entries, **persisted_for_run} if same_file else persisted_for_run
            save_replay_cache(target_write, to_save)
        return results

    def probe_target_canary(self, origin: str) -> TargetCanary:
        """Send 1 guaranteed-nonexistent GET probe per origin to calibrate Soft-404 fallback behavior."""
        norm_origin = extract_origin(origin) or (origin or "").strip().rstrip("/").lower()
        assert_local_replay_url(f"{norm_origin}/")
        probe_url = f"{norm_origin}/__webva_canary_{uuid.uuid4().hex[:8]}__.nonexistent"
        snap = self._send_single(method="GET", url=probe_url, extra_headers={}, body="")
        ct = (
            snap.response_headers.get("content-type")
            or snap.response_headers.get("Content-Type")
            or ""
        )
        return TargetCanary(
            origin=norm_origin,
            probe_url=probe_url,
            status_code=snap.status_code,
            content_type=ct,
            cleaned_body=snap.cleaned_body,
            body_length=snap.body_length,
        )

    def probe_canaries_for_cases(
        self,
        cases: list[VerificationCase],
        *,
        cache_path: str | Path | None = None,
        write_cache_path: str | Path | None = None,
        use_cache: bool = True,
    ) -> dict[str, TargetCanary]:
        """Probe or load 1 TargetCanary per unique origin across cases and persist target_canary.json."""
        existing = load_canary_cache(cache_path) if (use_cache and cache_path) else {}
        results: dict[str, TargetCanary] = dict(existing)
        seen_origins: list[str] = []
        for case in cases:
            orig = extract_origin(case.uri)
            if orig and orig not in seen_origins:
                seen_origins.append(orig)
        updated = False
        for orig in seen_origins:
            if use_cache and orig in results:
                continue
            results[orig] = self.probe_target_canary(orig)
            updated = True
        target_write = write_cache_path if write_cache_path is not None else cache_path
        if target_write is not None and (updated or not Path(target_write).exists()):
            save_canary_cache(target_write, results)
        return results
