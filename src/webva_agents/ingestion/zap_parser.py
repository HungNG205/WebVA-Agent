"""OWASP ZAP JSON parser producing atomic Case-Level VerificationCase records."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from ..schemas import VerificationCase
from .normalizer import (
    build_canonical_vuln_key,
    map_owasp_2025,
    normalize_cwes,
    normalize_severity,
    normalize_url,
    normalize_vuln_class,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_REQ_LINE_RE = re.compile(r"^[A-Z]+\s+\S+\s+HTTP/\d", re.IGNORECASE)
_CONF_MAP = {"0": "False Positive", "1": "Low", "2": "Medium", "3": "High", "4": "Confirmed"}
_AUTH_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "cookie",
        "x-api-key",
        "x-auth-token",
        "x-access-token",
        "proxy-authorization",
    }
)
_MAX_RAW_REQUEST_BODY_CHARS = 32768
_MAX_RAW_RESPONSE_BODY_CHARS = 16000
_CONTENT_LENGTH_RE = re.compile(r"(?im)^\s*content-length\s*:\s*(\d+)\s*$")


def _parse_declared_content_length(header_block: str) -> int | None:
    if not header_block:
        return None
    m = _CONTENT_LENGTH_RE.search(header_block)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", text)).strip()


def _combine_http_message(
    header_block: str,
    body_block: str,
    *,
    max_body_chars: int | None = None,
) -> str:
    """Combine ZAP traditional-json-plus header and body strings into a raw HTTP message."""
    hdr = (header_block or "").rstrip("\r\n")
    body = body_block or ""
    if max_body_chars is not None and len(body) > max_body_chars:
        body = body[:max_body_chars]
    if not hdr and not body:
        return ""
    if not hdr:
        return body
    return f"{hdr}\r\n\r\n{body}"


def _extract_truncated_evidence_excerpt(
    resp_body: str,
    evidence: str,
    *,
    prefix_limit: int = _MAX_RAW_RESPONSE_BODY_CHARS,
    radius: int = 240,
) -> str:
    """Capture a bounded excerpt around scanner_evidence when full body exceeds prefix_limit."""
    ev = (evidence or "").strip()
    if not resp_body or len(resp_body) <= prefix_limit or not ev:
        return ""
    if ev.casefold() in resp_body[:prefix_limit].casefold():
        return ""
    idx = resp_body.casefold().find(ev.casefold())
    if idx < 0:
        return ""
    start = max(0, idx - radius)
    end = min(len(resp_body), idx + len(ev) + radius)
    snippet = re.sub(r"\s+", " ", resp_body[start:end]).strip()
    prefix = f"[offset={idx}/{len(resp_body)}] ... " if start > 0 else f"[offset={idx}/{len(resp_body)}] "
    suffix = " ..." if end < len(resp_body) else ""
    return f"{prefix}{snippet}{suffix}"[:700]


def _detect_auth_header_present(request_header: str) -> bool | None:
    """Detect whether original ZAP request-header carries auth credentials (True/False) or is absent (None)."""
    hdr = (request_header or "").strip()
    if not hdr:
        return None
    lines = hdr.splitlines()
    start_idx = 1 if lines and _REQ_LINE_RE.match(lines[0].strip()) else 0
    for line in lines[start_idx:]:
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        if key.strip().lower() in _AUTH_HEADER_NAMES and val.strip():
            return True
    return False


class ZapParser:
    """Adapter for OWASP ZAP traditional-json and traditional-json-plus reports (ZAP 2.17+)."""

    tool_name = "owasp_zap"

    def can_parse(self, file_path: Path) -> bool:
        if file_path.suffix.lower() != ".json":
            return False
        try:
            with file_path.open("r", encoding="utf-8") as fh:
                head = fh.read(4096)
            if '"@programName"' in head and '"ZAP"' in head:
                return True
            if '"site"' in head and ('"alerts"' in head or '"@name"' in head):
                return True
            with file_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return False
            if "SchemaVersion" in data or "runs" in data:
                return False
            return (
                "ZAP" in str(data.get("@programName") or "").upper()
                or ("site" in data and isinstance(data["site"], (list, dict)))
            )
        except (OSError, ValueError):
            return False

    def parse(self, file_path: Path) -> tuple[list[VerificationCase], int]:
        """Parse ZAP JSON into flattened VerificationCase list and raw alert count."""
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        sites = data.get("site") or []
        if isinstance(sites, dict):
            sites = [sites]

        cases: list[VerificationCase] = []
        raw_alert_count = 0

        for site_idx, site in enumerate(sites):
            if not isinstance(site, dict):
                continue
            site_name = str(site.get("@name") or "")
            site_host_raw = str(site.get("@host") or "")
            site_port = str(site.get("@port") or "")
            fallback_host = (
                f"{site_host_raw}:{site_port}".lower()
                if site_host_raw and site_port and site_port not in {"80", "443"}
                else site_host_raw.lower()
            )
            alerts = site.get("alerts") or []
            for alert_idx, alert in enumerate(alerts):
                if not isinstance(alert, dict):
                    continue
                raw_alert_count += 1
                cases.extend(
                    self._disaggregate_alert(
                        alert=alert,
                        site_name=site_name,
                        fallback_host=fallback_host,
                        site_idx=site_idx,
                        alert_idx=alert_idx,
                    )
                )

        return cases, raw_alert_count

    def _disaggregate_alert(
        self,
        *,
        alert: dict[str, Any],
        site_name: str,
        fallback_host: str,
        site_idx: int,
        alert_idx: int,
    ) -> list[VerificationCase]:
        rule_id = str(alert.get("pluginid") or alert.get("alertRef") or "unknown")
        alert_ref = str(alert.get("alertRef") or "").strip()
        title = str(alert.get("name") or alert.get("alert") or f"ZAP Alert {rule_id}").strip()
        desc = _strip_html(alert.get("desc"))
        solution = _strip_html(alert.get("solution"))
        raw_sev = normalize_severity(alert.get("riskcode") or alert.get("riskdesc"))
        conf_code = str(alert.get("confidence") or "").strip()
        scanner_conf = _CONF_MAP.get(conf_code, "Medium")
        cwe_ids, primary_cwe = normalize_cwes(
            [alert.get("cweid")],
            source_tool="owasp_zap",
            rule_id=rule_id,
            title=title,
        )
        vuln_class = normalize_vuln_class(
            source_tool="owasp_zap",
            rule_id=rule_id,
            title=title,
            primary_cwe=primary_cwe,
        )
        canonical_key = build_canonical_vuln_key(
            primary_cwe=primary_cwe,
            normalized_vuln_class=vuln_class,
        )
        owasp_cat = map_owasp_2025(
            primary_cwe=primary_cwe,
            normalized_vuln_class=vuln_class,
        )

        instances = alert.get("instances") or []
        if not instances:
            instances = [{"uri": site_name or f"http://{fallback_host}/", "method": "GET"}]

        alert_group_seed = f"zap|{site_name}|{rule_id}|{alert_ref}|{title}"
        alert_group_id = "ALG-" + hashlib.sha256(alert_group_seed.encode("utf-8")).hexdigest()[:8]

        out: list[VerificationCase] = []
        seen_content_seeds: dict[str, int] = {}
        for inst in instances:
            if not isinstance(inst, dict):
                continue
            raw_uri = str(inst.get("uri") or site_name or "").strip()
            host, norm_path, q_params = normalize_url(raw_uri)
            if host == "unknown-host" and fallback_host:
                host = fallback_host
            method = str(inst.get("method") or "GET").upper().strip() or "GET"
            param_name = str(inst.get("param") or "").strip()
            attack_payload = str(inst.get("attack") or "")
            if not param_name and attack_payload.strip() and q_params:
                raw_q_pairs = parse_qsl(urlsplit(raw_uri).query, keep_blank_values=True)
                matched_q = next(
                    (k for k, v in raw_q_pairs if k and attack_payload in v),
                    None,
                )
                if matched_q:
                    param_name = matched_q
                elif len(q_params) == 1:
                    param_name = q_params[0]
            evidence = str(inst.get("evidence") or "")
            other_info = str(inst.get("otherinfo") or "")
            req_header = str(inst.get("request-header") or inst.get("requestHeader") or "")
            req_body = str(inst.get("request-body") or inst.get("requestBody") or "")
            resp_header = str(inst.get("response-header") or inst.get("responseHeader") or "")
            resp_body = str(inst.get("response-body") or inst.get("responseBody") or "")
            raw_request = _combine_http_message(
                req_header,
                req_body,
                max_body_chars=_MAX_RAW_REQUEST_BODY_CHARS,
            )
            has_orig_msgs = bool(req_header.strip() or resp_header.strip())
            orig_resp_body_len = len(resp_body)
            orig_resp_body_bytes = len(resp_body.encode("utf-8", errors="replace")) if (has_orig_msgs or resp_body) else None
            stored_resp_chars = min(orig_resp_body_len, _MAX_RAW_RESPONSE_BODY_CHARS)
            declared_cl = _parse_declared_content_length(resp_header)
            resp_truncated = orig_resp_body_len > _MAX_RAW_RESPONSE_BODY_CHARS
            trunc_reason = f"max_raw_response_body_chars_{_MAX_RAW_RESPONSE_BODY_CHARS}" if resp_truncated else ""
            orig_ev_excerpt = (
                _extract_truncated_evidence_excerpt(resp_body, evidence)
                if resp_truncated
                else ""
            )
            raw_response = _combine_http_message(
                resp_header,
                resp_body,
                max_body_chars=_MAX_RAW_RESPONSE_BODY_CHARS,
            )
            orig_auth_present = _detect_auth_header_present(req_header)
            evidence_hash = (
                hashlib.sha256(
                    f"{req_header}\n--REQ-BODY--\n{req_body}\n--RESP-HDR--\n{resp_header}\n--RESP-BODY--\n{resp_body}".encode(
                        "utf-8", errors="replace"
                    )
                ).hexdigest()[:16]
                if has_orig_msgs
                else ""
            )

            # Order-independent deterministic case_id (Demo & Full produce identical IDs;
            # independent of traditional-json vs traditional-json-plus; duplicate identical
            # instances inside the same alert get a deterministic occurrence suffix).
            base_case_seed = (
                f"owasp_zap|{rule_id}|{alert_ref or title}|{method}|{raw_uri}|{param_name}|{attack_payload}|{evidence}|{other_info}"
            )
            occ = seen_content_seeds.get(base_case_seed, 0)
            seen_content_seeds[base_case_seed] = occ + 1
            case_seed = base_case_seed if occ == 0 else f"{base_case_seed}|dup:{occ}"
            case_id = "CASE-" + hashlib.sha256(case_seed.encode("utf-8")).hexdigest()[:10]

            out.append(
                VerificationCase(
                    case_id=case_id,
                    evidence_hash=evidence_hash,
                    alert_group_id=alert_group_id,
                    source_tool="owasp_zap",
                    rule_id=rule_id,
                    title=title,
                    description=desc,
                    solution_hint=solution,
                    raw_severity=raw_sev,
                    scanner_confidence=scanner_conf,
                    cwe_ids=cwe_ids,
                    primary_cwe=primary_cwe,
                    normalized_vuln_class=vuln_class,
                    canonical_vuln_key=canonical_key,
                    owasp_category=owasp_cat,
                    host=host,
                    method=method,
                    uri=raw_uri,
                    normalized_path=norm_path,
                    param_name=param_name,
                    attack_payload=attack_payload,
                    scanner_evidence=evidence,
                    other_info=other_info,
                    raw_request=raw_request,
                    raw_response=raw_response,
                    original_response_body_length=orig_resp_body_len,
                    original_response_body_bytes=orig_resp_body_bytes,
                    stored_response_body_chars=stored_resp_chars,
                    declared_content_length=declared_cl,
                    raw_response_truncated=resp_truncated,
                    truncation_reason=trunc_reason,
                    original_evidence_excerpt=orig_ev_excerpt,
                    has_original_http_messages=has_orig_msgs,
                    original_auth_present=orig_auth_present,
                    promoted_from_zap_info=(raw_sev == "Info" and len(cwe_ids) > 0),
                    alert_instance_count=len(instances),
                )
            )
        return out
