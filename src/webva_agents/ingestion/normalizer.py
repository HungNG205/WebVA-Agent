"""Deterministic DAST URL, CWE, vulnerability class, and OWASP 2025 normalizers."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlsplit

from ..schemas import SeverityLevel, SourceTool

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HASH_RE = re.compile(r"^[0-9a-fA-F]{24,64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT_RE = re.compile(r"^\d+$")
_JWT_RE = re.compile(r"^[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}$")
_BASE64URL_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,}$")
_STATIC_EXT_RE = re.compile(r"\.(js|css|png|svg|html|json|map|ico|woff2?)$", re.IGNORECASE)
_CWE_EXTRACT_RE = re.compile(r"(?:CWE-)?0*(\d+)$", re.IGNORECASE)

BROAD_CWES: frozenset[str] = frozenset(
    {"CWE-200", "CWE-16", "CWE-693", "CWE-284", "CWE-20"}
)

SITE_WIDE_CLASSES: frozenset[str] = frozenset(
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
    }
)

PASSIVE_CONFIG_CLASSES: frozenset[str] = SITE_WIDE_CLASSES | frozenset(
    {
        "cookie_missing_flags",
        "directory_listing_info",
        "cache_control_info",
        "timestamp_disclosure",
        "modern_web_app_info",
        "user_agent_fuzzer_info",
    }
)

CWE_ABSTRACTION: dict[str, tuple[str, str | None]] = {
    "CWE-89": ("Base", None),
    "CWE-564": ("Variant", "CWE-89"),
    "CWE-79": ("Base", None),
    "CWE-80": ("Variant", "CWE-79"),
    "CWE-78": ("Base", None),
    "CWE-77": ("Class", None),
    "CWE-74": ("Class", None),
    "CWE-22": ("Base", None),
    "CWE-23": ("Base", "CWE-22"),
    "CWE-918": ("Base", None),
    "CWE-601": ("Base", None),
    "CWE-611": ("Base", None),
    "CWE-502": ("Base", None),
    "CWE-287": ("Class", None),
    "CWE-384": ("Base", None),
    "CWE-639": ("Base", None),
    "CWE-200": ("Class", None),
    "CWE-209": ("Base", None),
    "CWE-530": ("Base", None),
    "CWE-538": ("Base", None),
    "CWE-541": ("Base", None),
    "CWE-550": ("Base", None),
    "CWE-598": ("Base", None),
    "CWE-798": ("Base", None),
    "CWE-693": ("Class", None),
    "CWE-1021": ("Base", None),
    "CWE-16": ("Category", None),
    "CWE-94": ("Base", None),
    "CWE-614": ("Base", None),
    "CWE-1004": ("Base", None),
    "CWE-942": ("Base", None),
}

SCANNER_RULE_TO_CWE: dict[tuple[str, str], str] = {
    ("owasp_zap", "40018"): "CWE-89",
    ("owasp_zap", "40019"): "CWE-89",
    ("owasp_zap", "40020"): "CWE-89",
    ("owasp_zap", "40012"): "CWE-79",
    ("owasp_zap", "40014"): "CWE-79",
    ("owasp_zap", "6"): "CWE-22",
    ("owasp_zap", "0"): "CWE-548",
    ("owasp_zap", "90020"): "CWE-78",
    ("owasp_zap", "90037"): "CWE-78",
    ("owasp_zap", "20019"): "CWE-601",
    ("owasp_zap", "10028"): "CWE-601",
    ("owasp_zap", "43"): "CWE-541",
    ("owasp_zap", "3"): "CWE-598",
    ("owasp_zap", "10024"): "CWE-598",
    ("owasp_zap", "10095"): "CWE-530",
    ("owasp_zap", "90022"): "CWE-550",
    ("owasp_zap", "10023"): "CWE-1295",
    ("owasp_zap", "10202"): "CWE-352",
    ("owasp_zap", "10038"): "CWE-693",
    ("owasp_zap", "10020"): "CWE-1021",
    ("owasp_zap", "10021"): "CWE-693",
    ("owasp_zap", "10035"): "CWE-693",
    ("owasp_zap", "90004"): "CWE-693",
    ("owasp_zap", "10063"): "CWE-693",
    ("owasp_zap", "10036"): "CWE-200",
    ("owasp_zap", "10037"): "CWE-200",
    ("owasp_zap", "40035"): "CWE-200",
}

_RULE_ID_TO_VULN_CLASS: dict[tuple[str, str], str] = {
    ("owasp_zap", "40018"): "sql_injection",
    ("owasp_zap", "40019"): "sql_injection",
    ("owasp_zap", "40020"): "sql_injection",
    ("owasp_zap", "40012"): "cross_site_scripting",
    ("owasp_zap", "40014"): "cross_site_scripting",
    ("owasp_zap", "6"): "path_traversal",
    ("owasp_zap", "0"): "directory_listing_info",
    ("owasp_zap", "90020"): "os_command_injection",
    ("owasp_zap", "90037"): "os_command_injection",
    ("owasp_zap", "20019"): "open_redirect",
    ("owasp_zap", "10028"): "open_redirect",
    ("owasp_zap", "43"): "source_code_disclosure",
    ("owasp_zap", "3"): "session_id_in_url",
    ("owasp_zap", "10024"): "sensitive_info_in_url",
    ("owasp_zap", "10095"): "backup_file_disclosure",
    ("owasp_zap", "90022"): "application_error_disclosure",
    ("owasp_zap", "10023"): "application_error_disclosure",
    ("owasp_zap", "10202"): "missing_csrf_token",
    ("owasp_zap", "10038"): "missing_csp_header",
    ("owasp_zap", "10020"): "missing_x_frame_options",
    ("owasp_zap", "10021"): "missing_x_content_type_options",
    ("owasp_zap", "10035"): "missing_hsts_header",
    ("owasp_zap", "90004"): "missing_coop_coep_header",
    ("owasp_zap", "10063"): "missing_permissions_policy",
    ("owasp_zap", "10036"): "server_banner_leak",
    ("owasp_zap", "10037"): "x_powered_by_leak",
    ("owasp_zap", "10098"): "permissive_cors_global",
    ("owasp_zap", "10096"): "timestamp_disclosure",
    ("owasp_zap", "10049"): "cache_control_info",
    ("owasp_zap", "10109"): "modern_web_app_info",
    ("owasp_zap", "10104"): "user_agent_fuzzer_info",
    ("owasp_zap", "40035"): "exposed_env_file",
}

_TITLE_TO_VULN_CLASS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\.env|dotenv|environment\s+file", re.IGNORECASE), "exposed_env_file"),
    (re.compile(r"prometheus|metrics", re.IGNORECASE), "exposed_metrics_endpoint"),
    (re.compile(r"content[\s-]+security[\s-]+policy|\bcsp\b", re.IGNORECASE), "missing_csp_header"),
    (re.compile(r"x-frame-options|anti-clickjacking", re.IGNORECASE), "missing_x_frame_options"),
    (re.compile(r"x-content-type-options", re.IGNORECASE), "missing_x_content_type_options"),
    (re.compile(r"strict-transport-security|\bhsts\b", re.IGNORECASE), "missing_hsts_header"),
    (re.compile(r"cross-origin-(opener|embedder)-policy", re.IGNORECASE), "missing_coop_coep_header"),
    (re.compile(r"permissions\s+policy", re.IGNORECASE), "missing_permissions_policy"),
    (re.compile(r"referrer-policy", re.IGNORECASE), "missing_referrer_policy"),
    (re.compile(r"server\s+leaks\s+version|server\s+banner", re.IGNORECASE), "server_banner_leak"),
    (re.compile(r"x-powered-by", re.IGNORECASE), "x_powered_by_leak"),
    (re.compile(r"cross-domain\s+misconfiguration|permissive\s+cors", re.IGNORECASE), "permissive_cors_global"),
    (re.compile(r"sql\s+injection", re.IGNORECASE), "sql_injection"),
    (re.compile(r"cross[\s-]+site\s+scripting|\bxss\b", re.IGNORECASE), "cross_site_scripting"),
    (re.compile(r"path\s+traversal|directory\s+traversal|\blfi\b", re.IGNORECASE), "path_traversal"),
    (re.compile(r"command\s+injection|\brce\b", re.IGNORECASE), "os_command_injection"),
    (re.compile(r"open\s+redirect|external\s+redirect|off-site\s+redirect", re.IGNORECASE), "open_redirect"),
    (re.compile(r"server[\s-]+side\s+request\s+forgery|\bssrf\b", re.IGNORECASE), "ssrf"),
    (re.compile(r"backup\s+file", re.IGNORECASE), "backup_file_disclosure"),
    (re.compile(r"source\s+code\s+disclosure", re.IGNORECASE), "source_code_disclosure"),
    (re.compile(r"session\s+id\s+in\s+url", re.IGNORECASE), "session_id_in_url"),
    (re.compile(r"sensitive\s+information\s+in\s+url", re.IGNORECASE), "sensitive_info_in_url"),
    (re.compile(r"application\s+error\s+disclosure|debug\s+error\s+messages", re.IGNORECASE), "application_error_disclosure"),
    (re.compile(r"directory\s+(browsing|listing)", re.IGNORECASE), "directory_listing_info"),
    (re.compile(r"anti-csrf|cross-site\s+request\s+forgery", re.IGNORECASE), "missing_csrf_token"),
    (re.compile(r"cookie\s+.*(httponly|secure|samesite)", re.IGNORECASE), "cookie_missing_flags"),
]


def normalize_url(raw_uri: str) -> tuple[str, str, list[str]]:
    """Normalize URL: drop SPA #fragment, normalize dynamic segments, return (host, path, params)."""
    uri = (raw_uri or "").strip()
    if not uri:
        return "unknown-host", "/", []

    if "://" not in uri and not uri.startswith("/"):
        uri = f"http://{uri}"

    parts = urlsplit(uri)
    host = (parts.netloc or "unknown-host").lower()
    if host.endswith(":80") and parts.scheme.lower() == "http":
        host = host[:-3]
    elif host.endswith(":443") and parts.scheme.lower() == "https":
        host = host[:-4]

    raw_path = re.sub(r"/{2,}", "/", parts.path or "/")
    if len(raw_path) > 1 and raw_path.endswith("/"):
        raw_path = raw_path[:-1]

    norm_segments: list[str] = []
    for seg in raw_path.split("/"):
        if not seg:
            continue
        if _UUID_RE.match(seg):
            norm_segments.append("{uuid}")
        elif _HASH_RE.match(seg):
            norm_segments.append("{hash}")
        elif _DATE_RE.match(seg):
            norm_segments.append("{date}")
        elif _INT_RE.match(seg):
            norm_segments.append("{id}")
        elif _JWT_RE.match(seg) and not _STATIC_EXT_RE.search(seg):
            norm_segments.append("{token}")
        elif (
            _BASE64URL_TOKEN_RE.match(seg)
            and not _STATIC_EXT_RE.search(seg)
            and any(ch.isalpha() for ch in seg)
            and any(ch.isdigit() for ch in seg)
        ):
            norm_segments.append("{token}")
        else:
            norm_segments.append(seg)

    normalized_path = "/" + "/".join(norm_segments) if norm_segments else "/"
    query_params = sorted(
        {k.lower() for k, _ in parse_qsl(parts.query, keep_blank_values=True) if k}
    )
    return host, normalized_path, query_params


def normalize_cwes(
    raw_cwes: list[str | int | None],
    *,
    source_tool: SourceTool,
    rule_id: str = "",
    title: str = "",
) -> tuple[list[str], str | None]:
    """Normalize CWE identifiers (filtering ZAP CWE--1 / CWE-0) and choose Base primary_cwe."""
    cleaned: list[str] = []
    for item in raw_cwes:
        if item is None:
            continue
        s = str(item).strip()
        if not s or s in {"-1", "0"} or s.upper().startswith("NVD-CWE"):
            continue
        match = _CWE_EXTRACT_RE.match(s)
        if not match:
            continue
        num = int(match.group(1))
        if num <= 0:
            continue
        cwe = f"CWE-{num}"
        if cwe not in cleaned:
            cleaned.append(cwe)

    if not cleaned:
        fallback = SCANNER_RULE_TO_CWE.get((source_tool, str(rule_id).strip().lower()))
        if not fallback:
            fallback = _infer_cwe_from_title(title)
        if fallback:
            cleaned.append(fallback)

    return cleaned, _select_primary_cwe(cleaned)


def _infer_cwe_from_title(title: str) -> str | None:
    low = (title or "").lower()
    if "sql injection" in low:
        return "CWE-89"
    if "cross-site scripting" in low or "cross site scripting" in low or "xss" in low:
        return "CWE-79"
    if "path traversal" in low or "directory traversal" in low:
        return "CWE-22"
    if "command injection" in low:
        return "CWE-78"
    if "ssrf" in low:
        return "CWE-918"
    if "redirect" in low:
        return "CWE-601"
    if "x-frame-options" in low or "anti-clickjacking" in low:
        return "CWE-1021"
    if "cors" in low or "cross-domain misconfiguration" in low:
        return "CWE-942"
    if "cookie" in low:
        return "CWE-1004" if "httponly" in low else "CWE-614"
    if "backup" in low:
        return "CWE-530"
    if ".env" in low or "dotenv" in low or "prometheus" in low or "swagger" in low or "openapi" in low:
        return "CWE-200"
    if (
        "content security policy" in low
        or "x-content-type-options" in low
        or "strict-transport-security" in low
    ):
        return "CWE-693"
    return None


def _select_primary_cwe(cwe_ids: list[str]) -> str | None:
    if not cwe_ids:
        return None
    for cwe in cwe_ids:
        abstraction, _ = CWE_ABSTRACTION.get(cwe, ("Unknown", None))
        if abstraction == "Base":
            return cwe
    for cwe in cwe_ids:
        abstraction, parent = CWE_ABSTRACTION.get(cwe, ("Unknown", None))
        if abstraction == "Variant" and parent:
            return parent
    return cwe_ids[0]


def normalize_vuln_class(
    *,
    source_tool: SourceTool,
    rule_id: str,
    title: str,
    primary_cwe: str | None,
) -> str:
    """Map ZAP pluginid / title to canonical vulnerability class."""
    key = (source_tool, str(rule_id or "").strip().lower())
    if key in _RULE_ID_TO_VULN_CLASS:
        return _RULE_ID_TO_VULN_CLASS[key]

    for pattern, vuln_class in _TITLE_TO_VULN_CLASS:
        if pattern.search(title or "") or pattern.search(rule_id or ""):
            return vuln_class

    if primary_cwe:
        return primary_cwe.lower().replace("-", "_")
    slug = re.sub(r"[^a-z0-9]+", "_", (title or "generic_vuln").lower()).strip("_")
    return slug[:48] or "generic_vuln"


def build_canonical_vuln_key(
    *,
    primary_cwe: str | None,
    normalized_vuln_class: str,
) -> str:
    if normalized_vuln_class in SITE_WIDE_CLASSES:
        prefix = primary_cwe or "CWE-693"
        return f"{prefix}:{normalized_vuln_class}"
    if primary_cwe:
        if primary_cwe in BROAD_CWES:
            return f"{primary_cwe}:{normalized_vuln_class}"
        return primary_cwe
    return normalized_vuln_class


def map_owasp_2025(
    *,
    primary_cwe: str | None,
    normalized_vuln_class: str,
) -> str | None:
    """Map DAST finding to OWASP Top 10:2025 category."""
    if primary_cwe in {"CWE-22", "CWE-639", "CWE-284", "CWE-918", "CWE-942", "CWE-601", "CWE-352"}:
        return "A01:2025"
    if (
        primary_cwe in {
            "CWE-693", "CWE-16", "CWE-1021", "CWE-200", "CWE-530",
            "CWE-538", "CWE-541", "CWE-548", "CWE-497", "CWE-615",
        }
        or normalized_vuln_class in SITE_WIDE_CLASSES | {"exposed_env_file", "exposed_metrics_endpoint", "directory_listing_info"}
    ):
        return "A02:2025"
    if primary_cwe in {"CWE-1395", "CWE-1104"}:
        return "A03:2025"
    if primary_cwe in {"CWE-327", "CWE-328", "CWE-798", "CWE-598"}:
        return "A04:2025"
    if primary_cwe in {"CWE-89", "CWE-79", "CWE-78", "CWE-77", "CWE-74", "CWE-94", "CWE-611"}:
        return "A05:2025"
    if primary_cwe in {"CWE-287", "CWE-384", "CWE-614", "CWE-1004", "CWE-1275"}:
        return "A07:2025"
    if primary_cwe in {"CWE-502", "CWE-345", "CWE-829"}:
        return "A08:2025"
    if primary_cwe in {"CWE-209", "CWE-550", "CWE-755", "CWE-1295"}:
        return "A10:2025"
    return None


def normalize_severity(raw_value: str | int | None) -> SeverityLevel:
    s = str(raw_value or "").strip().lower()
    if s in {"4", "critical", "crit"}:
        return "Critical"
    if s in {"3", "high"} or s.startswith("high"):
        return "High"
    if s in {"2", "medium", "med"} or s.startswith("medium"):
        return "Medium"
    if s in {"1", "low"} or s.startswith("low"):
        return "Low"
    return "Info"
