"""Stage-3 UPCEV Verifier (Pure HTTP RFC 9110 Evidence Packet, 3 Universal Proof Classes, RAG-Free)."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from ..ingestion.normalizer import PASSIVE_CONFIG_CLASSES
from ..schemas import (
    BaselineVerifierPayload,
    CaseVerdict,
    ControlMetadataFacts,
    DiffSignalFacts,
    GranularityMode,
    HttpContextFacts,
    ObjectiveEvidencePacket,
    PromptStrategy,
    QuoteEvidentiaryRole,
    ReplayDiff,
    SanitizedBodyFacts,
    TargetCanary,
    VerificationCase,
    VerifierLLMPayload,
)
from .http_replayer import extract_origin
from .ollama_client import OllamaClient

_WS_RE = re.compile(r"\s+")
_ORIGINAL_STATUS_RE = re.compile(r"HTTP/\d+(?:\.\d+)?[ \t]+([1-5]\d\d)\b", re.IGNORECASE)
_DRIFT_BLOCKED_STATUSES: frozenset[int] = frozenset(
    {301, 302, 303, 307, 308, 401, 403, 404, 429, 502, 503, 504}
)
_MATCHER_RE = re.compile(r"matcher=([^;\s]+)", re.IGNORECASE)
_SET_COOKIE_SPLIT_RE = re.compile(r",\s*(?=[A-Za-z0-9_!#$%&'*+.^`|~-]+=)")
_ACTIVE_EXPLOIT_SIG_RE = re.compile(
    r"(SQLITE_ERROR|SQL\s+syntax|ORA-\d{4,5}|PostgreSQL|SyntaxError|SequelizeDatabaseError|"
    r"500\s+Internal\s+Server\s+Error|DB_HOST=|JWT_SECRET=|"
    r"# HELP |root:x:0:0:|Traceback)",
    re.IGNORECASE,
)
_ACTIVE_PAYLOAD_SIG_RE = re.compile(
    r"(Location:\s*https?://|<script|onerror=)",
    re.IGNORECASE,
)
_GENERIC_STATUS_ONLY_QUOTE_RE = re.compile(
    r"^(?:http(?:/\d+(?:\.\d+)?)?\s+[1-5]\d\d(?:\s+[a-z][a-z -]{0,28})?|status[_a-z]*\s*[:=]\s*[1-5]\d\d)$",
    re.IGNORECASE,
)
_PASSIVE_NON_POC_CLASSES: frozenset[str] = PASSIVE_CONFIG_CLASSES | frozenset(
    {
        "missing_csrf_token",
        "missing_sri_attribute",
        "cross_domain_js_inclusion",
        "session_id_in_url",
        "sensitive_info_in_url",
    }
)
_PASSIVE_NON_POC_CWES: frozenset[str] = frozenset(
    {
        "CWE-16",
        "CWE-345",
        "CWE-352",
        "CWE-497",
        "CWE-548",
        "CWE-598",
        "CWE-614",
        "CWE-615",
        "CWE-693",
        "CWE-829",
        "CWE-1004",
        "CWE-1021",
        "CWE-1275",
        "CWE-1395",
    }
)

# Volatile HTTP transport/framing headers excluded from control_metadata value map (kept in response_header_names).
_VOLATILE_TRANSPORT_HEADERS: frozenset[str] = frozenset(
    {
        "date",
        "etag",
        "content-length",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "vary",
        "accept-ranges",
        "last-modified",
    }
)
# Per-request proxy/tracing headers excluded from fingerprint value hashing to preserve valid reuse.
_TRACING_HEADERS: frozenset[str] = frozenset(
    {
        "x-request-id",
        "x-correlation-id",
        "x-trace-id",
        "x-amzn-trace-id",
        "cf-ray",
    }
)

# Strictly static, prefix-cacheable system prompts (zero target-specific rules or case variables).
# Baseline uses clean BaselineVerifierPayload (no UPCEV proof_class) for uncontaminated ablation.
_SYS_PROMPT_BASELINE = (
    "You are a Web DAST security analyst. Classify the scanner alert as 'TP', 'FP', or 'Uncertain'. "
    "Copy an exact short substring from the HTTP response, headers, or scanner evidence into `evidence_quote`. "
    "Keep `reasoning` concise (at most 2 sentences). Return ONLY valid JSON matching the schema."
)

_SYS_PROMPT_CEV = (
    "You are a precision Web DAST verifier using Unified Proof-Class Evidence Verification (UPCEV), "
    "grounded in HTTP RFC 9110, RFC 6797, Fetch CORS, and OWASP WSTG v4.2 for any web application architecture.\n"
    "Evaluate each case independently from the objective HTTP evidence. NEVER mark 'FP' solely because a real technical "
    "exposure or missing control has low severity, low impact, or common occurrence (risk prioritization happens in a later stage). "
    "NEVER treat missing, truncated, errored, or access-blocked evidence as proof of 'FP'.\n"
    "CONSISTENCY: Apply the same reasoning principles to equivalent conditions. "
    "Different conclusions must be justified by relevant differences in evidence or context. "
    "Do not introduce arbitrary exceptions or unsupported assumptions.\n"
    "First map the finding to ONE universal `proof_class` and adjudicate strictly:\n"
    "- Class 'I' (Active Behavioral & Causal Proof — injection, XSS, command injection, path traversal, open redirect, SSRF, method/auth bypass):\n"
    "  * Mark 'TP' ONLY when comparing R_atk against R_base (or concrete attack-triggered output/error in evidence) proves causal behavioral impact: "
    "database/runtime error absent in R_base, unencoded executable payload reflection (`diff_signals.raw_reflection == true` in executable context, NOT HTML-entity-escaped), "
    "attacker-controlled external Location redirect, unauthorized access/command/file output absent in R_base, "
    "or a repeatable server-side time delay strictly confirmed by `diff_signals.timing_anomaly_confirmed == true`.\n"
    "  * Mark 'FP' when R_atk and R_base behave identically/benignly with no causal impact, reflected input is safely encoded or inside a benign non-executable attribute, "
    "a time-based claim has `timing_anomaly_confirmed == false` without error/output proof, or an observed method/attribute behavior lacks security impact.\n"
    "- Class 'II' (Information, Identifier & Passive Artifact Exposure — passive disclosures in headers, URLs, or bodies without active payload injection: "
    "software/server/framework version banners & known-vulnerable version headers such as Server/X-Powered-By, internal/private IPs, directory listings, "
    "exposed files/configs/API docs/metrics, debug errors/stack traces, unsafe client-side code sinks, URL parameters, timestamps, comments):\n"
    "  * If `http_context.matches_nonexistent_fallback` is true, the server returned a catch-all Soft-404 shell instead of a real resource -> mark 'FP'.\n"
    "  * Verify BOTH presence and security semantics (identical R_atk and R_base is normal for passive checks):\n"
    "    - Concrete software/server version banners (e.g., `Product/x.y.z` in Server/X-Powered-By), known-vulnerable version strings, directory indexes, "
    "exposed sensitive files, internal IPs, stack traces, or confirmed unsafe code sinks directly present in evidence -> mark 'TP' (do NOT dismiss as low severity).\n"
    "    - URL parameter / identifier exposure: mark 'TP' ONLY when `http_context.query_string` genuinely exposes sensitive user PII, credentials, or an authentication/session token granting user identity/access; "
    "mark 'FP' when the parameter is a non-sensitive transport, handshake, polling, pagination, or UI identifier.\n"
    "    - Numeric/timestamp/comment/pattern disclosures: mark 'TP' ONLY when the matched token genuinely represents meaningful sensitive disclosure in context; "
    "mark 'FP' when it is an incidental numeric ID, asset/bundle identifier, CSS/JS constant, or benign public metadata/comment.\n"
    "- Class 'III' (Control & Resource-Context Applicability Proof — security headers, cookies, CORS, cache directives, anti-CSRF forms, SRI):\n"
    "  * If `http_context.matches_nonexistent_fallback` is true -> mark 'FP'.\n"
    "  * Mark 'TP' ONLY when BOTH (a) Exact Control Check AND (b) Protocol/Resource Applicability hold:\n"
    "    (a) Exact control check: the exact cited control is genuinely absent from `control_metadata.response_header_names` or weakly configured "
    "(e.g., missing cookie flags in `cookie_flags`, weak/wildcard CSP directive, state-changing HTML form lacking anti-CSRF token, external script/link lacking `integrity=`). "
    "NEVER treat an unrelated present header as a substitute; mark 'FP' if the control is already safely configured.\n"
    "    (b) Protocol and resource-context applicability:\n"
    "      - (b1) Transport-layer TLS controls (e.g., HSTS) apply ONLY over 'https' -> mark 'FP' over plain 'http' (cookie `HttpOnly`/`SameSite` and response headers apply over both 'http' and 'https').\n"
    "      - (b2) HTML document-protection controls (e.g., CSP, anti-clickjacking `X-Frame-Options`/`frame-ancestors`, COOP, COEP, Permissions-Policy) "
    "apply ONLY to served functional HTML documents (`http_context.status_is_2xx == true`, `content_type_atk` is `text/html`, `http_context.body_has_html_markup == true`, and `matches_nonexistent_fallback == false`) "
    "-> mark 'FP' when `body_has_html_markup == false` (minimal API/transport plain-text acknowledgments), `status_is_2xx == false` (4xx/5xx error responses), `matches_nonexistent_fallback == true` (Soft-404 fallbacks), or non-HTML responses.\n"
    "      - (b3) Non-HTML-specific response controls (e.g., `X-Content-Type-Options: nosniff` MIME-sniffing protection) apply across served 2xx web resources (HTML, scripts, stylesheets, images, text, APIs) when `matches_nonexistent_fallback == false` -> do NOT dismiss them as 'FP' solely because the resource is an image, stylesheet, or static file; mark 'FP' only on Soft-404 fallbacks, 4xx/5xx error responses, or when the control is already properly set.\n"
    "      - (b4) CORS: wildcard `Access-Control-Allow-Origin: *` without `Access-Control-Allow-Credentials: true` on public, unauthenticated static assets or public non-sensitive resources "
    "(scripts, stylesheets, icons, images, fonts, public metadata) is standard public sharing -> mark 'FP'; overly permissive CORS on authenticated, private, or user-specific application/API data -> mark 'TP'.\n"
    "- Mark 'Uncertain' when `sanitized_body.attack_error` is non-null, `http_context.auth_gate_blocked` is true, "
    "`http_context.http_status_changed` is true with live replay failing to reproduce an originally accessible/error scan response (`status_original` 2xx/5xx vs blocked/missing/redirected `status_atk` — state the status difference factually without speculating on unverified causes), "
    "or the HTTP evidence is genuinely insufficient, truncated without confirming proof, or conflicting.\n"
    "- LOGICAL COHERENCE, CONFIDENCE & QUOTE GUARD: `reasoning` (<= 2 sentences) MUST be logically consistent with `verdict` and `evidence_quote`. "
    "Use `confidence: 'High'` ONLY when HTTP evidence unambiguously proves the verdict, `'Medium'` for contextual judgment, and `'Low'` for partial/Uncertain cases. "
    "`evidence_quote` MUST be an EXACT verbatim substring (>= 3 chars) copied from R_atk body, headers, numeric status line (e.g., `HTTP 200`), `original_scan_window`, or `scanner_evidence`. "
    "For missing headers or Soft-404 in Class III, quote an existing value actually present in R_atk (such as `HTTP 200` or its `content-type` header) — NEVER quote an absent header name or placeholder. Return ONLY valid JSON."
)


def get_prompt_fingerprint(strategy: PromptStrategy = "cev_prompt") -> str:
    """Return deterministic SHA-256 fingerprint of the active Stage-3 system prompt for checkpoint versioning."""
    prompt = _SYS_PROMPT_BASELINE if strategy == "baseline" else _SYS_PROMPT_CEV
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _norm_ws(s: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", s or "").strip()).casefold()


def _unescape_json_representation(s: str) -> str:
    """Normalize JSON string escape sequences symmetrically without altering semantic content."""
    return (
        s.replace("\\r\\n", " ")
        .replace("\\n", " ")
        .replace("\\r", " ")
        .replace("\\t", " ")
        .replace('\\"', '"')
        .replace("\\'", "'")
        .replace("\\\\", "\\")
    )


def _primary_media_type(content_type: str) -> str:
    """Extract normalized primary MIME media type without parameters (e.g., 'text/html')."""
    return (content_type or "").split(";", 1)[0].strip().lower()


_HTML_DOCUMENT_TAG_RE = re.compile(
    r"<\s*(?:!doctype\s+html|html|head|body|title|meta|form|script|div|table|main|section|p|h[1-6]|a|ul|pre)\b",
    re.IGNORECASE,
)


def _body_contains_html_markup(text: str) -> bool:
    """Detect whether an HTTP response body contains actual HTML document/element markup (vs plain-text 'ok')."""
    if not text:
        return False
    return bool(_HTML_DOCUMENT_TAG_RE.search(text))


def _extract_raw_http_body(raw_response: str) -> str:
    if not raw_response:
        return ""
    for sep in ("\r\n\r\n", "\n\n"):
        if sep in raw_response:
            return raw_response.split(sep, 1)[1]
    return ""


def _parse_original_http_status(raw_response: str) -> int | None:
    """Extract HTTP status code from the original scan response header line, if present."""
    if not raw_response:
        return None
    m = _ORIGINAL_STATUS_RE.match(raw_response.lstrip())
    return int(m.group(1)) if m else None


def _extract_original_scan_excerpt(raw_response: str, max_chars: int = 420) -> str:
    """Extract a bounded excerpt of the original scan response when live replay diverges from scan."""
    text = (raw_response or "").strip()
    if not text:
        return ""
    return _WS_RE.sub(" ", text)[:max_chars]


def _is_replay_evidence_drift_blocking_fp(
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
) -> tuple[bool, int | None, int | None]:
    """Return (is_drift_blocking_fp, status_original, status_atk) when live replay failed to reproduce original 2xx/5xx."""
    if replay_diff is None or replay_diff.evidence_source != "live_replay":
        return False, _parse_original_http_status(case.raw_response), None
    atk = replay_diff.attack_snapshot
    if atk.error or not (100 <= atk.status_code <= 599):
        return False, _parse_original_http_status(case.raw_response), None
    orig = _parse_original_http_status(case.raw_response)
    if orig is None or orig == atk.status_code:
        return False, orig, atk.status_code
    orig_accessible_or_err = (200 <= orig < 300) or (orig >= 500)
    replay_blocked_or_gone = atk.status_code in _DRIFT_BLOCKED_STATUSES
    return (orig_accessible_or_err and replay_blocked_or_gone), orig, atk.status_code


def _format_headers_text(headers: dict[str, str]) -> str:
    lines: list[str] = []
    for k, v in headers.items():
        if k.strip().lower() == "set-cookie" and "\n" in str(v):
            for seg in str(v).splitlines():
                if seg.strip():
                    lines.append(f"{k}: {seg.strip()}")
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)


def _format_headers_raw_joined(headers: dict[str, str]) -> str:
    """Preserve raw multi-value header representations (e.g. Set-Cookie joined by newline in packet JSON)."""
    lines: list[str] = []
    for k, v in headers.items():
        val_s = str(v)
        if "\n" in val_s:
            lines.append(f"{k}: {val_s}")
    return "\n".join(lines)


def _format_headers_json_pairs(headers: dict[str, str]) -> str:
    lines: list[str] = []
    for k, v in headers.items():
        if k.strip().lower() == "set-cookie" and "\n" in str(v):
            for seg in str(v).splitlines():
                if seg.strip():
                    lines.append(f'"{k}": "{seg.strip()}"')
        else:
            lines.append(f'"{k}": "{v}"')
    return "\n".join(lines)


def _extract_matcher_key(other_info: str) -> str:
    m = _MATCHER_RE.search(other_info or "")
    if not m:
        return ""
    val = m.group(1).strip().lower()
    return "" if val == "default" else val


def _extract_cookie_flags(headers: dict[str, str]) -> list[str]:
    """Extract RFC 6265 Set-Cookie security attributes across multiple Set-Cookie headers without raw values."""
    flags: list[str] = []
    seen: set[str] = set()
    for k, v in headers.items():
        if k.strip().lower() != "set-cookie":
            continue
        raw_entries: list[str] = []
        for line in str(v).splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            raw_entries.extend(seg.strip() for seg in _SET_COOKIE_SPLIT_RE.split(line_s) if seg.strip())
        for entry in raw_entries:
            parts = [seg.strip() for seg in entry.split(";") if seg.strip()]
            if not parts:
                continue
            cookie_name = parts[0].split("=", 1)[0].strip()
            attrs = [p for p in parts[1:] if p]
            attr_str = "; ".join(attrs) if attrs else "(no flags)"
            formatted = f"{cookie_name}: {attr_str}"
            if formatted not in seen:
                seen.add(formatted)
                flags.append(formatted)
    return flags


def build_objective_evidence_packet(
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> ObjectiveEvidencePacket:
    """UPCEV Step 1: Extract pure HTTP RFC 9110 signals shared identically across all LLM configs."""
    parts = urlsplit((case.uri or "").strip())
    scheme = (parts.scheme or "http").lower()
    path = parts.path or "/"
    query_str = parts.query or ""
    path_ext = Path(path).suffix.lower()
    status_orig = _parse_original_http_status(case.raw_response)

    if replay_diff is not None:
        atk = replay_diff.attack_snapshot
        base = replay_diff.baseline_snapshot
        hdrs = atk.response_headers or {}
        resp_hdr_names = sorted({k.strip().lower() for k in hdrs.keys() if k.strip()})
        resp_hdrs_present = {
            k.strip().lower(): str(v)[:220]
            for k, v in hdrs.items()
            if k.strip() and k.strip().lower() not in _VOLATILE_TRANSPORT_HEADERS
        }
        ct_atk = (
            hdrs.get("content-type")
            or hdrs.get("Content-Type")
            or replay_diff.response_content_type
            or ""
        )
        atk_body = atk.cleaned_body or atk.raw_body or ""
        base_body = base.cleaned_body or base.raw_body or ""
        if atk_body == base_body:
            similarity = 1.0
        elif not atk_body or not base_body:
            similarity = 0.0
        else:
            similarity = round(SequenceMatcher(None, atk_body[:2000], base_body[:2000]).ratio(), 4)

        matches_fallback = False
        origin = extract_origin(case.uri)
        canary = (target_canaries or {}).get(origin)
        if canary is not None and path not in ("", "/"):
            ct_atk_main = _primary_media_type(ct_atk)
            ct_can_main = _primary_media_type(canary.content_type)
            if (
                canary.status_code == 200
                and atk.status_code == 200
                and ct_atk_main
                and ct_atk_main == ct_can_main
                and atk_body
                and canary.cleaned_body
            ):
                fallback_sim = SequenceMatcher(
                    None, atk_body[:2000], canary.cleaned_body[:2000]
                ).ratio()
                matches_fallback = fallback_sim >= 0.90

        http_status_changed: bool | None = None
        if (
            replay_diff.evidence_source == "live_replay"
            and not atk.error
            and status_orig is not None
            and 100 <= atk.status_code <= 599
        ):
            http_status_changed = status_orig != atk.status_code

        has_html_markup = _body_contains_html_markup(
            atk.raw_body
            or _extract_raw_http_body(case.raw_response)
            or atk.cleaned_body
            or replay_diff.context_window_atk
        )
        return ObjectiveEvidencePacket(
            http_context=HttpContextFacts(
                scheme=scheme,
                method=case.method.upper(),
                path=path,
                query_string=query_str,
                path_extension=path_ext,
                evidence_source=replay_diff.evidence_source,
                status_original=status_orig,
                status_atk=atk.status_code,
                status_base=base.status_code,
                status_is_2xx=(200 <= atk.status_code < 300),
                http_status_changed=http_status_changed,
                content_type_atk=ct_atk,
                body_length_atk=atk.body_length,
                body_has_html_markup=has_html_markup,
                matches_nonexistent_fallback=matches_fallback,
                scan_auth_mode=replay_diff.scan_auth_mode,
                request_has_session_header=replay_diff.request_has_session_header,
                replay_auth_context=replay_diff.replay_auth_context,
                auth_gate_blocked=replay_diff.auth_gate_blocked,
            ),
            diff_signals=DiffSignalFacts(
                status_changed=(atk.status_code != base.status_code),
                length_delta=replay_diff.length_delta,
                body_similarity=similarity,
                raw_reflection=replay_diff.raw_reflection,
                elapsed_ms_atk=round(atk.elapsed_ms, 2),
                elapsed_ms_base=round(base.elapsed_ms, 2),
                elapsed_ms_delta=round(
                    replay_diff.elapsed_ms_delta
                    if replay_diff.timing_samples_delta_ms
                    else (atk.elapsed_ms - base.elapsed_ms),
                    2,
                ),
                timing_anomaly_confirmed=replay_diff.timing_anomaly_confirmed,
            ),
            control_metadata=ControlMetadataFacts(
                response_header_names=resp_hdr_names,
                response_headers_present=resp_hdrs_present,
                cookie_flags=_extract_cookie_flags(hdrs),
            ),
            sanitized_body=SanitizedBodyFacts(
                r_atk_window=replay_diff.context_window_atk[:700],
                r_base_window=replay_diff.context_window_base[:500],
                original_scan_window=(
                    case.original_evidence_excerpt
                    if case.original_evidence_excerpt
                    else (
                        _extract_original_scan_excerpt(case.raw_response)
                        if http_status_changed is True
                        else ""
                    )
                ),
                attack_error=atk.error,
            ),
        )

    scan_only_body = _extract_raw_http_body(case.raw_response)
    return ObjectiveEvidencePacket(
        http_context=HttpContextFacts(
            scheme=scheme,
            method=case.method.upper(),
            path=path,
            query_string=query_str,
            path_extension=path_ext,
            evidence_source="scan_only" if case.raw_response else "unknown",
            status_original=status_orig,
            status_is_2xx=bool(status_orig is not None and 200 <= status_orig < 300),
            body_length_atk=len(scan_only_body),
            body_has_html_markup=_body_contains_html_markup(scan_only_body),
        ),
        diff_signals=DiffSignalFacts(
            status_changed=False,
            length_delta=0,
            body_similarity=1.0,
            raw_reflection=False,
        ),
        control_metadata=ControlMetadataFacts(),
        sanitized_body=SanitizedBodyFacts(
            original_scan_window=(
                case.original_evidence_excerpt
                if case.original_evidence_excerpt
                else (
                    _extract_original_scan_excerpt(case.raw_response)
                    if case.raw_response
                    else ""
                )
            ),
        ),
    )


def compute_response_fingerprint(
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> str:
    """UPCEV Step 2: Collision-free SHA-256 fingerprint for Case-Level Verdict Reuse.

    Hashes tool/rule/param/matcher/vuln_class, method/scheme/content_type/path_ext,
    status pair, length_delta, body pair hashes, response control headers & cookie flags,
    raw_reflection, Soft-404 fallback flag, timing confirmation, and auth context.
    """
    packet = build_objective_evidence_packet(case, replay_diff, target_canaries=target_canaries)
    ctx = packet.http_context
    matcher_key = _extract_matcher_key(case.other_info)
    param_low = (case.param_name or "").strip().lower()

    if replay_diff is not None:
        atk_body_hash = hashlib.sha256(
            (replay_diff.attack_snapshot.cleaned_body or "").encode("utf-8", errors="ignore")
        ).hexdigest()
        base_body_hash = hashlib.sha256(
            (replay_diff.baseline_snapshot.cleaned_body or "").encode("utf-8", errors="ignore")
        ).hexdigest()
    else:
        atk_body_hash = hashlib.sha256(
            (case.scanner_evidence or "").encode("utf-8", errors="ignore")
        ).hexdigest()
        base_body_hash = hashlib.sha256(
            (case.uri or "").encode("utf-8", errors="ignore")
        ).hexdigest()

    stable_hdr_names = [
        h for h in packet.control_metadata.response_header_names if h not in _TRACING_HEADERS
    ]
    stable_hdr_vals = {
        k: v
        for k, v in sorted(packet.control_metadata.response_headers_present.items())
        if k not in _TRACING_HEADERS
    }
    hdrs_hash = hashlib.sha256(
        json.dumps(
            {
                "names": stable_hdr_names,
                "values": stable_hdr_vals,
                "cookies": packet.control_metadata.cookie_flags,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8", errors="ignore")
    ).hexdigest()

    scanner_ev_hash = hashlib.sha256(
        (case.scanner_evidence or "")[:200].encode("utf-8", errors="ignore")
    ).hexdigest()
    query_scope_hash = ""
    if case.normalized_vuln_class in {"sensitive_info_in_url", "session_id_in_url"} or case.primary_cwe == "CWE-598":
        query_scope_hash = hashlib.sha256(
            (ctx.query_string or "").encode("utf-8", errors="ignore")
        ).hexdigest()

    title_low = (case.title or "").strip().lower()
    raw_key = (
        f"{case.source_tool}|{case.rule_id}|{title_low}|{param_low}|{matcher_key}|"
        f"{case.normalized_vuln_class}|{ctx.method}|{ctx.scheme}|{ctx.content_type_atk.strip().lower()}|"
        f"{ctx.path_extension}|{ctx.evidence_source}|{ctx.status_original}|{ctx.status_atk}|{ctx.status_base}|"
        f"{int(ctx.status_is_2xx)}|{int(ctx.body_has_html_markup)}|"
        f"{ctx.http_status_changed}|{packet.diff_signals.length_delta}|{atk_body_hash}|{base_body_hash}|"
        f"{hdrs_hash}|{int(packet.diff_signals.raw_reflection)}|"
        f"{int(ctx.matches_nonexistent_fallback)}|{int(packet.diff_signals.timing_anomaly_confirmed)}|"
        f"{ctx.replay_auth_context}|{int(ctx.auth_gate_blocked)}|{scanner_ev_hash}|{query_scope_hash}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def build_real_evidence_corpus(
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    *,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> str:
    """Assemble real HTTP/scanner/objective-packet evidence surface for deterministic evidence_quote verification."""
    packet = build_objective_evidence_packet(case, replay_diff, target_canaries=target_canaries)
    ctx = packet.http_context
    sig = packet.diff_signals
    ctrl = packet.control_metadata
    orig_status = _parse_original_http_status(case.raw_response)
    parts: list[str] = [
        case.uri,
        case.scanner_evidence,
        case.other_info,
        case.raw_response,
        case.original_evidence_excerpt,
        f"HTTP {orig_status}" if orig_status is not None else "",
        json.dumps(ctx.model_dump(), ensure_ascii=False),
        json.dumps(sig.model_dump(), ensure_ascii=False),
        json.dumps(ctrl.model_dump(), ensure_ascii=False),
        f"timing_anomaly_confirmed={str(sig.timing_anomaly_confirmed).lower()}",
        f"timing_anomaly_confirmed: {str(sig.timing_anomaly_confirmed).lower()}",
        f"raw_reflection={str(sig.raw_reflection).lower()}",
        f"raw_reflection: {str(sig.raw_reflection).lower()}",
        f"matches_nonexistent_fallback={str(ctx.matches_nonexistent_fallback).lower()}",
        f"matches_nonexistent_fallback: {str(ctx.matches_nonexistent_fallback).lower()}",
        f"body_has_html_markup={str(ctx.body_has_html_markup).lower()}",
        f"body_has_html_markup: {str(ctx.body_has_html_markup).lower()}",
        f"status_is_2xx={str(ctx.status_is_2xx).lower()}",
        f"status_is_2xx: {str(ctx.status_is_2xx).lower()}",
        f"status_changed={str(sig.status_changed).lower()}",
        f"http_status_changed={str(ctx.http_status_changed).lower()}",
        f"content_type_atk={ctx.content_type_atk}",
        f"content-type: {ctx.content_type_atk}" if ctx.content_type_atk else "",
        "\n".join(ctrl.cookie_flags),
        ", ".join(ctrl.response_header_names),
    ]
    if replay_diff is not None:
        atk = replay_diff.attack_snapshot
        base = replay_diff.baseline_snapshot
        parts.extend(
            [
                f"HTTP {atk.status_code}",
                f"timing_delta={replay_diff.elapsed_ms_delta:+.1f}ms",
                f"elapsed_ms_atk={atk.elapsed_ms:.1f}ms",
                f"elapsed_ms_base={base.elapsed_ms:.1f}ms",
                f"replay_auth_context={replay_diff.replay_auth_context}",
                f"auth_gate_blocked={replay_diff.auth_gate_blocked}",
                replay_diff.diff_summary,
                _format_headers_text(atk.response_headers),
                _format_headers_raw_joined(atk.response_headers),
                _format_headers_json_pairs(atk.response_headers),
                atk.raw_body,
                atk.cleaned_body,
                replay_diff.context_window_atk,
                f"HTTP {base.status_code}",
                _format_headers_text(base.response_headers),
                _format_headers_raw_joined(base.response_headers),
                _format_headers_json_pairs(base.response_headers),
                base.cleaned_body,
                replay_diff.context_window_base,
            ]
        )
    return "\n".join(p for p in parts if p)


def verify_evidence_quote_in_corpus(
    evidence_quote: str,
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    *,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> tuple[bool, str]:
    """UPCEV Step 4: Deterministic post-check verifying evidence_quote verbatim in real HTTP corpus."""
    quote = (evidence_quote or "").strip()
    if len(quote) < 3:
        return False, "Empty or overly short evidence_quote (<3 chars)."
    norm_quote = _norm_ws(quote)
    unescaped_quote = _norm_ws(_unescape_json_representation(norm_quote))
    # Check before either substring search: escaped whitespace can collapse to "".
    if min(len(norm_quote), len(unescaped_quote)) < 3:
        return False, "Empty or overly short evidence_quote after normalization (<3 chars)."
    corpus = build_real_evidence_corpus(case, replay_diff, target_canaries=target_canaries)
    norm_corpus = _norm_ws(corpus)
    if norm_quote in norm_corpus:
        return True, "Exact substring matched in real HTTP/scanner response corpus."
    stripped = norm_quote.strip("\"'`")
    if len(stripped) >= 3 and stripped in norm_corpus:
        return True, "Normalized substring matched in real HTTP/scanner response corpus."
    # Handle JSON-escaped quotes and whitespace escapes (\n, \r, \t) symmetrically across corpus and LLM quote
    # (e.g., `near \"(\"` or multi-line header values serialized with literal `\n` in ObjectiveEvidencePacket JSON).
    # Never relaxes missing or altered semantic characters (e.g., missing punctuation).
    unescaped_corpus = _norm_ws(_unescape_json_representation(norm_corpus))
    unescaped_stripped = unescaped_quote.strip("\"'`")
    if (
        unescaped_quote in unescaped_corpus
        or (len(unescaped_stripped) >= 3 and unescaped_stripped in unescaped_corpus)
    ):
        return True, "Matched JSON-unescaped substring in real HTTP/scanner response corpus."
    return False, "evidence_quote was NOT found in real HTTP replay or scanner response."


def is_near_miss_evidence_quote(
    evidence_quote: str,
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    *,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> bool:
    """Return True only when an unverified quote shares real tokens with the HTTP corpus (transcription near-miss, not pure hallucination)."""
    quote = (evidence_quote or "").strip().lower()
    if len(quote) < 3:
        return False
    tokens = re.findall(r"[a-z0-9]{3,}", quote)
    if not tokens:
        return False
    corpus_low = build_real_evidence_corpus(case, replay_diff, target_canaries=target_canaries).lower()
    matched = sum(1 for tok in tokens if tok in corpus_low)
    if matched == 0:
        return False
    if len(tokens) == 1:
        return len(tokens[0]) >= 5
    return matched >= 2 and (matched / len(tokens)) >= 0.5


def classify_quote_evidentiary_role(
    *,
    evidence_quote: str,
    evidence_quote_verified: bool,
    proof_class: str | None,
) -> QuoteEvidentiaryRole:
    """Distinguish verbatim substring existence from evidentiary sufficiency (e.g. generic `HTTP 200`)."""
    if not evidence_quote_verified:
        return "unverified"
    q = (evidence_quote or "").strip().strip("\"'`")
    if not q:
        return "unverified"
    if _GENERIC_STATUS_ONLY_QUOTE_RE.match(q):
        return "generic_status_only"
    if proof_class == "III":
        return "context_or_header_anchor"
    return "direct_proof"


def has_live_exploitation_proof(
    *,
    case: VerificationCase,
    replay_diff: ReplayDiff | None,
    final_verdict: str,
    evidence_quote: str,
    evidence_quote_verified: bool,
) -> bool:
    """Determine if a verified TP Case holds direct live exploitation proof (anchors SSVC Exploitation=PoC)."""
    if final_verdict != "TP":
        return False
    has_attack_payload = bool((case.attack_payload or "").strip())
    if case.normalized_vuln_class in _PASSIVE_NON_POC_CLASSES:
        return False
    if (case.primary_cwe or "").upper() in _PASSIVE_NON_POC_CWES and not has_attack_payload:
        return False
    if replay_diff is not None and replay_diff.attack_snapshot.error is None:
        if replay_diff.raw_reflection and has_attack_payload:
            return True
        if replay_diff.timing_anomaly_confirmed and has_attack_payload:
            return True
        if replay_diff.attack_snapshot.status_code >= 500 and replay_diff.status_delta != 0 and has_attack_payload:
            return True
        if (
            case.normalized_vuln_class == "open_redirect"
            and replay_diff.attack_snapshot.status_code in {301, 302, 303, 307, 308}
            and any(k.lower() == "location" for k in replay_diff.sensitive_headers)
        ):
            return True
        if (
            case.normalized_vuln_class
            in {
                "exposed_metrics_endpoint",
                "exposed_env_file",
                "backup_file_disclosure",
                "exposed_api_docs",
                "source_code_disclosure",
            }
            and replay_diff.attack_snapshot.status_code == 200
            and abs(replay_diff.length_delta) > 100
        ):
            return True
        if (
            replay_diff.evidence_source == "live_replay"
            and evidence_quote_verified
            and has_attack_payload
            and (
                (replay_diff.status_delta != 0 and 200 <= replay_diff.attack_snapshot.status_code < 300)
                or abs(replay_diff.length_delta) >= 32
            )
        ):
            return True
    if evidence_quote_verified and _ACTIVE_EXPLOIT_SIG_RE.search(evidence_quote or ""):
        return True
    if case.scanner_evidence and _ACTIVE_EXPLOIT_SIG_RE.search(case.scanner_evidence):
        return True
    if has_attack_payload:
        if evidence_quote_verified and _ACTIVE_PAYLOAD_SIG_RE.search(evidence_quote or ""):
            return True
        if case.scanner_evidence and _ACTIVE_PAYLOAD_SIG_RE.search(case.scanner_evidence):
            return True
    return False


class CaseLLMVerifier:
    """RAG-free Stage-3 UPCEV verifier feeding identical RFC 9110 packets across all 3 LLM configs."""

    def __init__(self, *, ollama_client: OllamaClient) -> None:
        self.ollama = ollama_client

    def _build_prompts(
        self,
        *,
        case: VerificationCase,
        replay_diff: ReplayDiff | None,
        strategy: PromptStrategy,
        alert_members: list[VerificationCase] | None = None,
        target_canaries: dict[str, TargetCanary] | None = None,
    ) -> list[dict[str, str]]:
        sys_prompt = _SYS_PROMPT_BASELINE if strategy == "baseline" else _SYS_PROMPT_CEV
        packet = build_objective_evidence_packet(case, replay_diff, target_canaries=target_canaries)

        alert_summary: dict[str, Any] = {
            "case_id": case.case_id,
            "source_tool": case.source_tool,
            "plugin_id": case.rule_id,
            "title": case.title,
            "raw_severity": case.raw_severity,
            "primary_cwe": case.primary_cwe,
            "vuln_class": case.normalized_vuln_class,
            "param_name": case.param_name,
            "attack_payload": case.attack_payload[:240],
            "scanner_evidence": case.scanner_evidence[:500],
            "other_info": case.other_info[:220],
        }
        if alert_members and len(alert_members) > 1:
            alert_summary["alert_instances_count"] = len(alert_members)
            alert_summary["sample_instances"] = [
                {"method": m.method, "uri": m.uri, "param": m.param_name}
                for m in alert_members[:6]
            ]

        user_prompt = (
            "Classify the DAST finding below as TP, FP, or Uncertain.\n\n"
            f"=== ALERT SUMMARY ===\n{json.dumps(alert_summary, ensure_ascii=False)}\n\n"
            f"=== OBJECTIVE HTTP EVIDENCE PACKET (RFC 9110) ===\n"
            f"{json.dumps(packet.model_dump(), ensure_ascii=False)}"
        )

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def verify_case(
        self,
        case: VerificationCase,
        *,
        replay_diff: ReplayDiff | None = None,
        strategy: PromptStrategy = "cev_prompt",
        granularity_mode: GranularityMode = "case_level",
        alert_members: list[VerificationCase] | None = None,
        response_fingerprint: str | None = None,
        target_canaries: dict[str, TargetCanary] | None = None,
    ) -> CaseVerdict:
        """Verify a single Case (or Alert representative) using UPCEV & deterministic quote guard."""
        fp = response_fingerprint or compute_response_fingerprint(
            case, replay_diff, target_canaries=target_canaries
        )
        messages = self._build_prompts(
            case=case,
            replay_diff=replay_diff,
            strategy=strategy,
            alert_members=alert_members,
            target_canaries=target_canaries,
        )
        response_schema: type[BaselineVerifierPayload] | type[VerifierLLMPayload] = (
            BaselineVerifierPayload if strategy == "baseline" else VerifierLLMPayload
        )
        res = self.ollama.chat_structured(
            messages,
            response_schema,
            max_output_tokens=self.ollama.config.verifier_max_output_tokens,
        )
        attempt_telemetry: list[dict[str, Any]] = [
            {"phase": "initial", **entry} for entry in getattr(res, "attempt_logs", [])
        ]
        if res.parsed is None:
            tech_err = f"LLM structured output failed: {res.error or 'unknown'}"
            return CaseVerdict(
                case_id=case.case_id,
                dataset_id=case.dataset_id,
                evidence_hash=case.evidence_hash,
                alert_group_id=case.alert_group_id,
                granularity_mode=granularity_mode,
                prompt_strategy=strategy,
                llm_verdict="Uncertain",
                final_verdict="Uncertain",
                proof_class=None,
                confidence="Low",
                llm_confidence=None,
                evidence_quote="",
                evidence_quote_verified=False,
                evidence_quote_note=tech_err,
                downgraded_to_uncertain=False,
                technical_error=tech_err,
                uncertain_category="technical_error",
                reasoning="Fallback to Uncertain due to JSON schema or Ollama failure.",
                response_fingerprint=fp,
                model_name=res.model,
                latency_ms=res.latency_ms,
                prompt_eval_count=res.prompt_eval_count,
                eval_count=res.eval_count,
                total_duration_ms=res.total_duration_ms,
                schema_retries=res.retries_used,
                quote_evidentiary_role="unverified",
                attempt_telemetry=attempt_telemetry,
            )

        payload: BaselineVerifierPayload | VerifierLLMPayload = res.parsed
        proof_class_val = payload.proof_class if isinstance(payload, VerifierLLMPayload) else None
        ev_ok, ev_note = verify_evidence_quote_in_corpus(
            payload.evidence_quote, case, replay_diff, target_canaries=target_canaries
        )
        # Keep the first parsed decision separate from later repair responses.
        initial_verdict, initial_confidence = payload.verdict, payload.confidence
        initial_quote_verified = ev_ok
        repair_verdict = repair_confidence = None
        total_latency_ms = res.latency_ms
        total_prompt_tok = res.prompt_eval_count
        total_eval_tok = res.eval_count
        total_dur_ms = res.total_duration_ms
        total_schema_retries = res.retries_used
        quote_repair_attempts = 0
        quote_repaired = False

        max_qr = max(0, int(getattr(self.ollama.config, "max_quote_repair_retries", 0)))
        if (
            strategy == "cev_prompt"
            and payload.verdict in {"TP", "FP"}
            and not ev_ok
            and max_qr > 0
            and is_near_miss_evidence_quote(
                payload.evidence_quote, case, replay_diff, target_canaries=target_canaries
            )
        ):
            for _ in range(max_qr):
                quote_repair_attempts += 1
                qr_messages = [
                    *messages,
                    {"role": "assistant", "content": payload.model_dump_json()},
                    {
                        "role": "user",
                        "content": (
                            "Your `evidence_quote` did NOT match verbatim in the HTTP evidence or scanner_evidence. "
                            "Copy an EXACT character-for-character substring (>= 3 chars, preserving exact punctuation "
                            "such as colons, quotes, and brackets) that literally exists in R_atk body, headers, "
                            "numeric status line (e.g. `HTTP 200`), or `scanner_evidence`; otherwise set `verdict` to "
                            "'Uncertain'. Return ONLY valid JSON."
                        ),
                    },
                ]
                qr_res = self.ollama.chat_structured(
                    qr_messages,
                    response_schema,
                    max_output_tokens=self.ollama.config.verifier_max_output_tokens,
                )
                total_latency_ms = round(total_latency_ms + qr_res.latency_ms, 2)
                total_prompt_tok += qr_res.prompt_eval_count
                total_eval_tok += qr_res.eval_count
                total_dur_ms = round(total_dur_ms + qr_res.total_duration_ms, 2)
                total_schema_retries += qr_res.retries_used
                attempt_telemetry.extend(
                    {"phase": "quote_repair", **entry} for entry in getattr(qr_res, "attempt_logs", [])
                )
                if qr_res.parsed is not None:
                    qr_ok, qr_note = verify_evidence_quote_in_corpus(
                        qr_res.parsed.evidence_quote, case, replay_diff, target_canaries=target_canaries
                    )
                    payload = qr_res.parsed
                    repair_verdict, repair_confidence = payload.verdict, payload.confidence
                    proof_class_val = payload.proof_class if isinstance(payload, VerifierLLMPayload) else None
                    ev_ok = qr_ok
                    ev_note = f"{qr_note} (after quote_repair)" if qr_ok else qr_note
                    if ev_ok or payload.verdict == "Uncertain":
                        quote_repaired = ev_ok
                        break

        final_verdict = payload.verdict
        final_conf = payload.confidence
        downgraded = False
        tech_err: str | None = None
        unc_cat: str | None = None
        confidence_calibrated = False

        replay_err = (
            replay_diff.attack_snapshot.error
            if (replay_diff is not None and replay_diff.evidence_source == "live_replay")
            else None
        )
        if replay_err:
            tech_err = f"HTTP replay error: {replay_err}"

        if strategy == "cev_prompt" and final_verdict in {"TP", "FP"} and not ev_ok:
            orig_verdict = final_verdict
            final_verdict = "Uncertain"
            final_conf = "Low"
            downgraded = True
            unc_cat = "unverified_quote_override"
            ev_note += f" -> Downgraded {orig_verdict} to Uncertain because evidence_quote is unverified."
        if (
            strategy == "cev_prompt"
            and replay_err
            and final_verdict == "FP"
        ):
            final_verdict = "Uncertain"
            final_conf = "Low"
            downgraded = True
            unc_cat = "technical_error"
            ev_note = (
                (ev_note + " ") if ev_note else ""
            ) + f"-> Overridden FP to Uncertain due to live HTTP replay technical error ({replay_err})."
        if (
            strategy == "cev_prompt"
            and replay_diff is not None
            and replay_diff.auth_gate_blocked
            and final_verdict == "FP"
        ):
            final_verdict = "Uncertain"
            final_conf = "Low"
            downgraded = True
            unc_cat = "auth_gate_override"
            ev_note = (
                (ev_note + " ") if ev_note else ""
            ) + "-> Overridden FP to Uncertain because authenticated replay hit an auth gate (401/login redirect)."

        drift_blocks_fp, orig_st, rep_st = _is_replay_evidence_drift_blocking_fp(case, replay_diff)
        if strategy == "cev_prompt" and drift_blocks_fp and final_verdict == "FP":
            final_verdict = "Uncertain"
            final_conf = "Low"
            downgraded = True
            unc_cat = "evidence_drift_override"
            ev_note = (
                (ev_note + " ") if ev_note else ""
            ) + (
                f"-> Overridden FP to Uncertain because live replay HTTP {rep_st} diverged from "
                f"original scan HTTP {orig_st}; conflicting evidence sources cannot refute the finding."
            )
        if (
            strategy == "cev_prompt"
            and replay_diff is not None
            and replay_diff.evidence_source == "live_replay"
            and replay_diff.attack_snapshot.error is None
            and replay_diff.raw_reflection
            and final_verdict == "FP"
        ):
            final_verdict = "Uncertain"
            final_conf = "Low"
            downgraded = True
            unc_cat = "raw_reflection_override"
            ev_note = (
                (ev_note + " ") if ev_note else ""
            ) + (
                "-> Overridden FP to Uncertain because live HTTP replay confirmed unencoded payload "
                "reflection (raw_reflection=true) in R_atk absent from R_base."
            )

        if final_verdict == "Uncertain" and unc_cat is None:
            if tech_err:
                unc_cat = "technical_error"
            elif orig_st is not None and rep_st is not None and orig_st != rep_st:
                unc_cat = "conflicting_evidence"
            else:
                unc_cat = "insufficient_evidence"

        # Objective confidence calibration: preserve raw `llm_confidence` for audit while
        # capping `final_conf` from High -> Medium when evidence drifted, was truncated, or required quote repair.
        http_changed = bool(orig_st is not None and rep_st is not None and orig_st != rep_st)
        if (
            strategy == "cev_prompt"
            and final_verdict in {"TP", "FP"}
            and final_conf == "High"
            and (http_changed or case.raw_response_truncated or quote_repaired)
        ):
            final_conf = "Medium"
            confidence_calibrated = True

        live_proof = has_live_exploitation_proof(
            case=case,
            replay_diff=replay_diff,
            final_verdict=final_verdict,
            evidence_quote=payload.evidence_quote,
            evidence_quote_verified=ev_ok,
        )

        quote_role = classify_quote_evidentiary_role(
            evidence_quote=payload.evidence_quote,
            evidence_quote_verified=ev_ok,
            proof_class=proof_class_val,
        )

        return CaseVerdict(
            case_id=case.case_id,
            dataset_id=case.dataset_id,
            evidence_hash=case.evidence_hash,
            alert_group_id=case.alert_group_id,
            granularity_mode=granularity_mode,
            prompt_strategy=strategy,
            llm_verdict=initial_verdict,
            final_verdict=final_verdict,
            proof_class=proof_class_val,
            confidence=final_conf,
            llm_confidence=initial_confidence,
            initial_quote_verified=initial_quote_verified,
            repair_verdict=repair_verdict,
            repair_confidence=repair_confidence,
            evidence_quote=payload.evidence_quote,
            evidence_quote_verified=ev_ok,
            evidence_quote_note=ev_note,
            downgraded_to_uncertain=downgraded,
            technical_error=tech_err,
            uncertain_category=unc_cat,
            reasoning=payload.reasoning,
            root_cause=payload.root_cause,
            response_fingerprint=fp,
            reused_from_case_id=None,
            has_live_exploitation_proof=live_proof,
            model_name=res.model,
            latency_ms=total_latency_ms,
            prompt_eval_count=total_prompt_tok,
            eval_count=total_eval_tok,
            total_duration_ms=total_dur_ms,
            schema_retries=total_schema_retries,
            quote_repair_attempts=quote_repair_attempts,
            quote_repaired=quote_repaired,
            confidence_calibrated=confidence_calibrated,
            quote_evidentiary_role=quote_role,
            attempt_telemetry=attempt_telemetry,
        )

    def reuse_verdict(
        self,
        *,
        case: VerificationCase,
        replay_diff: ReplayDiff | None,
        source_verdict: CaseVerdict,
        response_fingerprint: str,
    ) -> CaseVerdict:
        """Reuse a cached Case-Level verdict transparently with zero extra LLM tokens."""
        cloned = source_verdict.model_copy(deep=True)
        if cloned.llm_confidence is None:
            cloned.llm_confidence = source_verdict.original_confidence
        cloned.case_id = case.case_id
        cloned.dataset_id = case.dataset_id
        cloned.evidence_hash = case.evidence_hash
        cloned.alert_group_id = case.alert_group_id
        cloned.response_fingerprint = response_fingerprint
        cloned.reused_from_case_id = source_verdict.case_id
        cloned.latency_ms = 0.0
        cloned.prompt_eval_count = 0
        cloned.eval_count = 0
        cloned.total_duration_ms = 0.0
        cloned.schema_retries = 0
        cloned.quote_repair_attempts = 0
        cloned.quote_repaired = False
        ev_ok, ev_note = verify_evidence_quote_in_corpus(
            cloned.evidence_quote, case, replay_diff
        )
        cloned.evidence_quote_verified = ev_ok
        cloned.evidence_quote_note = ev_note
        cloned.attempt_telemetry = []
        cloned.quote_evidentiary_role = classify_quote_evidentiary_role(
            evidence_quote=cloned.evidence_quote,
            evidence_quote_verified=ev_ok,
            proof_class=cloned.proof_class,
        )
        if cloned.prompt_strategy == "cev_prompt" and cloned.final_verdict in {"TP", "FP"} and not ev_ok:
            orig_v = cloned.final_verdict
            cloned.final_verdict = "Uncertain"
            cloned.confidence = "Low"
            cloned.downgraded_to_uncertain = True
            cloned.uncertain_category = "unverified_quote_override"
            cloned.evidence_quote_note = (
                f"{ev_note} -> Downgraded reused {orig_v} to Uncertain because evidence_quote "
                f"from {source_verdict.case_id} was not verified in this case's corpus."
            )
        cloned.has_live_exploitation_proof = has_live_exploitation_proof(
            case=case,
            replay_diff=replay_diff,
            final_verdict=cloned.final_verdict,
            evidence_quote=cloned.evidence_quote,
            evidence_quote_verified=cloned.evidence_quote_verified,
        )
        return cloned

    @staticmethod
    def _is_cacheable_verdict(verdict: CaseVerdict) -> bool:
        """Allow fp_cache reuse ONLY for high-integrity uncalibrated verdicts (0 retries, verified quote)."""
        return (
            verdict.schema_retries == 0
            and verdict.quote_repair_attempts == 0
            and not verdict.confidence_calibrated
            and bool((verdict.reasoning or "").strip())
            and verdict.evidence_quote_verified
        )

    def verify_batch(
        self,
        cases: list[VerificationCase],
        *,
        replay_diffs: dict[str, ReplayDiff] | None = None,
        strategy: PromptStrategy = "cev_prompt",
        granularity_mode: GranularityMode = "case_level",
        preloaded_verdicts: dict[str, CaseVerdict] | None = None,
        on_verdict: Callable[[str, CaseVerdict], None] | None = None,
        max_workers: int | None = None,
        target_canaries: dict[str, TargetCanary] | None = None,
    ) -> dict[str, CaseVerdict]:
        """Verify Cases with 2-phase concurrent fingerprint reuse (case_level) or Alert grouping (alert_level).

        `preloaded_verdicts` and `on_verdict` use key=alert_group_id for alert_level
        and key=case_id for case_level; `on_verdict` is protected by a threading.Lock.
        """
        diffs = replay_diffs or {}
        canaries = target_canaries or {}
        preloaded = preloaded_verdicts or {}
        workers = max(1, int(max_workers if max_workers is not None else self.ollama.config.concurrency))
        cb_lock = threading.Lock()
        raw_verdicts: dict[str, CaseVerdict] = {}

        def _emit(key: str, verdict: CaseVerdict) -> None:
            if on_verdict is not None:
                with cb_lock:
                    on_verdict(key, verdict)

        if granularity_mode == "case_level":
            reuse_enabled = bool(getattr(self.ollama.config, "enable_fingerprint_reuse", True))
            fp_cache: dict[str, CaseVerdict] = {}
            if reuse_enabled:
                for v_prev in preloaded.values():
                    if (
                        v_prev.reused_from_case_id is None
                        and v_prev.response_fingerprint
                        and self._is_cacheable_verdict(v_prev)
                    ):
                        fp_cache.setdefault(v_prev.response_fingerprint, v_prev)

            fp_by_cid: dict[str, str] = {
                c.case_id: compute_response_fingerprint(c, diffs.get(c.case_id), target_canaries=canaries)
                for c in cases
            }
            pending_groups: dict[str, list[VerificationCase]] = {}

            for case in cases:
                fp = fp_by_cid[case.case_id]
                group_key = fp if reuse_enabled else f"{case.case_id}:{fp}"
                if case.case_id in preloaded:
                    raw_verdicts[case.case_id] = preloaded[case.case_id]
                elif reuse_enabled and fp in fp_cache:
                    v = self.reuse_verdict(
                        case=case,
                        replay_diff=diffs.get(case.case_id),
                        source_verdict=fp_cache[fp],
                        response_fingerprint=fp,
                    )
                    _emit(case.case_id, v)
                    raw_verdicts[case.case_id] = v
                else:
                    pending_groups.setdefault(group_key, []).append(case)

            # Phase 1: run 1 unique representative per fingerprint concurrently
            rep_items: list[tuple[str, VerificationCase]] = [
                (fp, members[0]) for fp, members in pending_groups.items()
            ]

            def _run_rep(item: tuple[str, VerificationCase]) -> tuple[str, VerificationCase, CaseVerdict]:
                fp_val, rep_case = item
                v_rep = self.verify_case(
                    rep_case,
                    replay_diff=diffs.get(rep_case.case_id),
                    strategy=strategy,
                    granularity_mode="case_level",
                    response_fingerprint=fp_val,
                    target_canaries=canaries,
                )
                _emit(rep_case.case_id, v_rep)
                return fp_val, rep_case, v_rep

            if workers > 1 and len(rep_items) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(rep_items))) as pool:
                    rep_results = list(pool.map(_run_rep, rep_items))
            else:
                rep_results = [_run_rep(it) for it in rep_items]

            for fp_val, rep_case, v_rep in rep_results:
                raw_verdicts[rep_case.case_id] = v_rep
                if self._is_cacheable_verdict(v_rep):
                    fp_cache[fp_val] = v_rep

            # Phase 2: reuse cacheable representative verdict across group followers;
            # otherwise verify followers independently (caching the first clean follower in that fp group).
            uncached_follower_groups: list[tuple[str, list[VerificationCase]]] = []
            for fp_val, members in pending_groups.items():
                followers = members[1:]
                if not followers:
                    continue
                if fp_val in fp_cache:
                    src_v = fp_cache[fp_val]
                    for flw in followers:
                        v_flw = self.reuse_verdict(
                            case=flw,
                            replay_diff=diffs.get(flw.case_id),
                            source_verdict=src_v,
                            response_fingerprint=fp_val,
                        )
                        _emit(flw.case_id, v_flw)
                        raw_verdicts[flw.case_id] = v_flw
                else:
                    uncached_follower_groups.append((fp_val, followers))

            def _run_follower_group(
                grp: tuple[str, list[VerificationCase]],
            ) -> list[tuple[str, CaseVerdict]]:
                fp_val, flws = grp
                local_clean: CaseVerdict | None = None
                out_pairs: list[tuple[str, CaseVerdict]] = []
                for flw in flws:
                    flw_diff = diffs.get(flw.case_id)
                    if local_clean is not None:
                        v_flw = self.reuse_verdict(
                            case=flw,
                            replay_diff=flw_diff,
                            source_verdict=local_clean,
                            response_fingerprint=fp_val,
                        )
                    else:
                        v_flw = self.verify_case(
                            flw,
                            replay_diff=flw_diff,
                            strategy=strategy,
                            granularity_mode="case_level",
                            response_fingerprint=fp_val,
                            target_canaries=canaries,
                        )
                        if self._is_cacheable_verdict(v_flw):
                            local_clean = v_flw
                    _emit(flw.case_id, v_flw)
                    out_pairs.append((flw.case_id, v_flw))
                return out_pairs

            if uncached_follower_groups:
                if workers > 1 and len(uncached_follower_groups) > 1:
                    with ThreadPoolExecutor(
                        max_workers=min(workers, len(uncached_follower_groups))
                    ) as pool:
                        for pairs in pool.map(_run_follower_group, uncached_follower_groups):
                            for cid, v_flw in pairs:
                                raw_verdicts[cid] = v_flw
                else:
                    for grp in uncached_follower_groups:
                        for cid, v_flw in _run_follower_group(grp):
                            raw_verdicts[cid] = v_flw

            return {c.case_id: raw_verdicts[c.case_id] for c in cases}

        # alert_level mode: run 1 representative per unique alert_group_id concurrently
        groups: dict[str, list[VerificationCase]] = {}
        for case in cases:
            groups.setdefault(case.alert_group_id, []).append(case)

        rep_verdicts: dict[str, CaseVerdict] = {}
        pending_alerts: list[tuple[str, list[VerificationCase]]] = []
        for agid, members in groups.items():
            if agid in preloaded:
                rep_verdicts[agid] = preloaded[agid]
            else:
                pending_alerts.append((agid, members))

        def _run_alert_rep(
            item: tuple[str, list[VerificationCase]],
        ) -> tuple[str, CaseVerdict]:
            agid_val, grp_members = item
            rep = grp_members[0]
            rep_diff = diffs.get(rep.case_id)
            rep_fp = compute_response_fingerprint(rep, rep_diff, target_canaries=canaries)
            v_rep = self.verify_case(
                rep,
                replay_diff=rep_diff,
                strategy=strategy,
                granularity_mode="alert_level",
                alert_members=grp_members,
                response_fingerprint=rep_fp,
                target_canaries=canaries,
            )
            _emit(agid_val, v_rep)
            return agid_val, v_rep

        if pending_alerts:
            if workers > 1 and len(pending_alerts) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(pending_alerts))) as pool:
                    for agid_val, v_rep in pool.map(_run_alert_rep, pending_alerts):
                        rep_verdicts[agid_val] = v_rep
            else:
                for it in pending_alerts:
                    agid_val, v_rep = _run_alert_rep(it)
                    rep_verdicts[agid_val] = v_rep

        for agid, members in groups.items():
            rep = members[0]
            rep_verdict = rep_verdicts[agid]
            for member in members:
                m_diff = diffs.get(member.case_id)
                propagated = rep_verdict.model_copy(deep=True)
                if propagated.llm_confidence is None:
                    propagated.llm_confidence = rep_verdict.original_confidence
                propagated.case_id = member.case_id
                propagated.dataset_id = member.dataset_id
                propagated.evidence_hash = member.evidence_hash
                propagated.response_fingerprint = compute_response_fingerprint(
                    member, m_diff, target_canaries=canaries
                )
                if member.case_id != rep.case_id:
                    propagated.reused_from_case_id = rep.case_id
                    propagated.latency_ms = 0.0
                    propagated.prompt_eval_count = 0
                    propagated.eval_count = 0
                    propagated.total_duration_ms = 0.0
                    propagated.schema_retries = 0
                    propagated.quote_repair_attempts = 0
                    propagated.quote_repaired = False
                    propagated.attempt_telemetry = []
                propagated.has_live_exploitation_proof = has_live_exploitation_proof(
                    case=member,
                    replay_diff=m_diff,
                    final_verdict=propagated.final_verdict,
                    evidence_quote=propagated.evidence_quote,
                    evidence_quote_verified=propagated.evidence_quote_verified,
                )
                raw_verdicts[member.case_id] = propagated

        return {c.case_id: raw_verdicts[c.case_id] for c in cases}
