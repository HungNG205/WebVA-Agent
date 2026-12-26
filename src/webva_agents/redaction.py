"""Shared secret and session-credential redaction utilities across all disk & log boundaries.

Used before writing `replay_cache.json`, `target_canary.json`, stage checkpoints (`.jsonl`/`.json`),
offline evaluation artifacts (`.csv`/`.json`/`.md`), and final report exports (`results.json`,
`report.md`, `report.html`) so bearer tokens, API keys, JWTs, multi-line cookies, URL session IDs,
and passwords never leak onto disk in plaintext while preserving deterministic audit hashes.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .schemas import CaseVerdict, RemediationPlan, ReplayDiff, TargetCanary, VerificationCase

_AUTH_SCHEME_RE = re.compile(r"(\b(?:Bearer|Token|ApiKey)\s+)([A-Za-z0-9._\-+/=]{8,})", re.IGNORECASE)
_BASIC_AUTH_RE = re.compile(r"(\bBasic\s+)([A-Za-z0-9+/=]{6,})", re.IGNORECASE)
_JWT_RE = re.compile(r"\b(eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,})\b")
_KNOWN_PREFIX_TOKEN_RE = re.compile(
    r"\b((?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{10,}"
    r"|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{16,}"
    r"|glpat-[A-Za-z0-9_\-]{12,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z\-_]{20,}"
    r"|xox[baprs]-[0-9A-Za-z\-]{10,})\b"
)
_COOKIE_HDR_RE = re.compile(r"((?:Set-)?Cookie\s*[:=]\s*)([^\r\n]+)", re.IGNORECASE)
# Standalone / multi-line continuation Set-Cookie lines lacking the 'Set-Cookie:' prefix on line 2+
_RFC6265_COOKIE_LINE_RE = re.compile(
    r"^([ \t]*)((?:[A-Za-z0-9_\-.]{1,64}=[^;\r\n]+;[ \t]*)+"
    r"(?:HttpOnly|Secure|(?:Path|Domain|SameSite|Max-Age|Expires)\s*=[^;\r\n]*)"
    r"(?:;[ \t]*[^;\r\n]*)*)(?=\r?$)",
    re.IGNORECASE | re.MULTILINE,
)
# URL query & matrix session/token parameters (e.g. ?sid=..., &token=..., ;jsessionid=...)
_URL_PARAM_SECRET_RE = re.compile(
    r"([?;&](?:sid|sess(?:ion)?(?:[-_]?id)?|phpsessid|jsessionid|aspsessionid[a-z0-9]*"
    r"|cfid|cftoken|connect\.sid|token|access[-_]?token|refresh[-_]?token|auth[-_]?token"
    r"|id[-_]?token|csrf[-_]?token|xsrf[-_]?token|api[-_]?key|client[-_]?secret|jwt"
    r"|passwd|password|pwd)=)([^&#?;\s'\"]{4,})",
    re.IGNORECASE,
)
# Header / JSON / form secret key-values supporting BOTH '-' and '_' (e.g. X-API-Key, X-Auth-Token, PHPSESSID)
_SECRET_KV_RE = re.compile(
    r"((?:\b(?:x[-_])?(?:api[-_]?key|auth[-_]?token|access[-_]?token|refresh[-_]?token"
    r"|csrf[-_]?token|xsrf[-_]?token|id[-_]?token|client[-_]?secret|secret[-_]?key|private[-_]?key"
    r"|sid|session[-_]?id|session[-_]?key|sessid|phpsessid|jsessionid|aspsessionid[a-z0-9]*"
    r"|cfid|cftoken|connect\.sid|token|jwt)|['\"](?:sid|session)['\"])['\"]?\s*[:=]\s*['\"]?)"
    r"([A-Za-z0-9._\-+/=%]{6,})(['\"]?)",
    re.IGNORECASE,
)
_PASSWORD_KV_RE = re.compile(
    r"((?:\b(?:password|passwd|pwd|client[-_]?secret))['\"]?\s*[:=]\s*['\"]?)([^\s'\",;&}{]{4,})(['\"]?)",
    re.IGNORECASE,
)
_COOKIE_METADATA_ATTRS: frozenset[str] = frozenset({"path", "domain", "samesite", "max-age", "expires"})
_NON_SECRET_LITERALS: frozenset[str] = frozenset(
    {
        "unauthenticated",
        "authenticated",
        "unknown",
        "missing",
        "present",
        "disabled",
        "enabled",
        "expired",
        "invalid",
        "redacted",
        "absent",
        "none",
        "null",
        "true",
        "false",
    }
)
_SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "x-access-token",
        "x-csrf-token",
        "x-xsrf-token",
    }
)


def mask_secret_value(val: str, head: int = 6, tail: int = 4) -> str:
    s = (val or "").strip()
    if "***" in s:
        return s
    if len(s) <= head + tail + 3:
        return s[:2] + "***" if len(s) > 2 else "***"
    return f"{s[:head]}***{s[-tail:]}"


def _redact_cookie_segments(body: str) -> str:
    parts: list[str] = []
    for seg in body.split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            k_low = k.strip().lower()
            if k_low in _COOKIE_METADATA_ATTRS:
                parts.append(seg)
            else:
                parts.append(f"{k}={mask_secret_value(v.strip(), head=4, tail=3)}")
        else:
            parts.append(seg)
    return ";".join(parts)


def redact_secrets(text: str) -> str:
    """Mask Bearer/Basic auth, API keys, JWTs, single/multi-line Cookies, URL session IDs, and passwords."""
    if not text:
        return text
    out = _AUTH_SCHEME_RE.sub(lambda m: f"{m.group(1)}{mask_secret_value(m.group(2))}", text)
    out = _BASIC_AUTH_RE.sub(lambda m: f"{m.group(1)}{mask_secret_value(m.group(2))}", out)
    out = _JWT_RE.sub(lambda m: mask_secret_value(m.group(1)), out)
    out = _KNOWN_PREFIX_TOKEN_RE.sub(lambda m: mask_secret_value(m.group(1)), out)
    out = _COOKIE_HDR_RE.sub(lambda m: m.group(1) + _redact_cookie_segments(m.group(2)), out)
    out = _RFC6265_COOKIE_LINE_RE.sub(lambda m: m.group(1) + _redact_cookie_segments(m.group(2)), out)
    out = _URL_PARAM_SECRET_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(2).strip().lower() in _NON_SECRET_LITERALS
            else f"{m.group(1)}{mask_secret_value(m.group(2), head=4, tail=3)}"
        ),
        out,
    )
    out = _SECRET_KV_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(2).strip().lower() in _NON_SECRET_LITERALS
            else f"{m.group(1)}{mask_secret_value(m.group(2), head=4, tail=3)}{m.group(3)}"
        ),
        out,
    )
    out = _PASSWORD_KV_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(2).strip().lower() in _NON_SECRET_LITERALS
            else f"{m.group(1)}{mask_secret_value(m.group(2), head=2, tail=2)}{m.group(3)}"
        ),
        out,
    )
    return out


def redact_headers_dict(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of HTTP headers with auth/cookie/token header values masked (including multi-line Set-Cookie)."""
    clean: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower().strip()
        v_str = str(v)
        if kl in _SENSITIVE_HEADER_NAMES:
            if kl in {"cookie", "set-cookie"} and "\n" in v_str:
                masked_lines = [
                    _redact_cookie_segments(
                        line.split(":", 1)[-1].strip()
                        if line.strip().lower().startswith(("cookie:", "set-cookie:"))
                        else line
                    )
                    for line in v_str.splitlines()
                    if line.strip()
                ]
                clean[k] = "\n".join(masked_lines)
            elif kl in {"authorization", "proxy-authorization", "cookie", "set-cookie"}:
                redacted = redact_secrets(f"{k}: {v_str}").split(":", 1)[-1].strip()
                if redacted == v_str.strip() and v_str.strip():
                    redacted = mask_secret_value(v_str)
                clean[k] = redacted
            else:
                clean[k] = mask_secret_value(v_str) if v_str.strip() else ""
        else:
            clean[k] = redact_secrets(v_str)
    return clean


def redact_structure(value: Any) -> Any:
    """Recursively sanitize strings and header-like dicts inside arbitrary JSON-serializable structures."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_structure(x) for x in value]
    if isinstance(value, tuple):
        return [redact_structure(x) for x in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            ks = str(k).lower().strip()
            if isinstance(v, str) and ks in _SENSITIVE_HEADER_NAMES:
                out[k] = redact_headers_dict({str(k): v})[str(k)]
            else:
                out[k] = redact_structure(v)
        return out
    return value


def redact_replay_diff_copy(diff: ReplayDiff) -> ReplayDiff:
    """Return a detached copy of ReplayDiff with sensitive auth/cookie/JWT tokens masked for safe disk persistence."""
    rd = diff.model_copy(deep=True)
    rd.sensitive_headers = redact_headers_dict(rd.sensitive_headers)
    rd.context_window_atk = redact_secrets(rd.context_window_atk)
    rd.context_window_base = redact_secrets(rd.context_window_base)
    rd.diff_summary = redact_secrets(rd.diff_summary)
    for snap in (rd.attack_snapshot, rd.baseline_snapshot):
        snap.url = redact_secrets(snap.url)
        snap.request_headers = redact_headers_dict(snap.request_headers)
        snap.response_headers = redact_headers_dict(snap.response_headers)
        snap.request_body = redact_secrets(snap.request_body)
        snap.raw_body = redact_secrets(snap.raw_body)
        snap.cleaned_body = redact_secrets(snap.cleaned_body)
        if snap.error:
            snap.error = redact_secrets(snap.error)
    return rd


def redact_canary_copy(canary: TargetCanary) -> TargetCanary:
    """Return a detached copy of TargetCanary with URL/body sanitized before writing target_canary.json."""
    c = canary.model_copy(deep=True)
    c.probe_url = redact_secrets(c.probe_url)
    c.cleaned_body = redact_secrets(c.cleaned_body)
    return c


def redact_verdict_copy(verdict: CaseVerdict) -> CaseVerdict:
    """Return a detached copy of CaseVerdict with quotes/errors/reasoning sanitized before checkpointing."""
    v = verdict.model_copy(deep=True)
    if v.technical_error:
        v.technical_error = redact_secrets(v.technical_error)
    v.evidence_quote = redact_secrets(v.evidence_quote)
    v.evidence_quote_note = redact_secrets(v.evidence_quote_note)
    v.reasoning = redact_secrets(v.reasoning)
    v.root_cause = redact_secrets(v.root_cause)
    return v


def redact_remediation_copy(plan: RemediationPlan | None) -> RemediationPlan | None:
    """Return a detached copy of RemediationPlan sanitized before checkpointing."""
    if plan is None:
        return None
    rem = plan.model_copy(deep=True)
    rem.summary = redact_secrets(rem.summary)
    rem.secure_code_or_config_snippet = redact_secrets(rem.secure_code_or_config_snippet)
    rem.verification_steps = [redact_secrets(st) for st in rem.verification_steps]
    if rem.fallback_reason:
        rem.fallback_reason = redact_secrets(rem.fallback_reason)
    if rem.attempt_telemetry:
        rem.attempt_telemetry = redact_structure(rem.attempt_telemetry)
    return rem


def redact_case_in_place(case: VerificationCase) -> None:
    """Mask secrets in VerificationCase text fields in-place (on an already-copied report bundle)."""
    # Partial excerpts may contain fragments without a recognizable header.
    case.original_evidence_excerpt = ""
    for field in ("title", "description", "solution_hint"):
        setattr(case, field, redact_secrets(getattr(case, field)))
    case.uri = redact_secrets(case.uri)
    case.normalized_path = redact_secrets(case.normalized_path)
    case.attack_payload = redact_secrets(case.attack_payload)
    case.scanner_evidence = redact_secrets(case.scanner_evidence)
    case.other_info = redact_secrets(case.other_info)
    case.raw_request = redact_secrets(case.raw_request)
    case.raw_response = redact_secrets(case.raw_response)
