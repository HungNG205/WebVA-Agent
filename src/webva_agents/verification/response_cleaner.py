"""HTML DOM noise removal and anchor/difflib context window extractor for HTTP responses."""

from __future__ import annotations

import difflib
import re
from bs4 import BeautifulSoup

NOISE_TAGS: tuple[str, ...] = ("nav", "footer", "style", "svg", "aside", "noscript")
_NOISE_ATTR_RE = re.compile(
    r"\b(menu|navbar|nav-bar|sidebar|side-bar|breadcrumb|footer|site-footer|header-nav)\b",
    re.IGNORECASE,
)
_ERROR_ANCHOR_RE = re.compile(
    r"(SQLITE_ERROR|SQL\s+syntax|ORA-\d{4,5}|PostgreSQL|SyntaxError|SequelizeDatabaseError|"
    r"Traceback\s+\(most\s+recent|Internal\s+Server\s+Error|DB_HOST=|JWT_SECRET=|root:x:0:0:|"
    r"Exception\s+in|Warning:\s+mysql|unrecognized\s+token)",
    re.IGNORECASE,
)
_HTML_DETECT_RE = re.compile(r"<\s*(?:!doctype\s+html|html|head|body|div|p|table|form|script)\b", re.IGNORECASE)
_BINARY_CONTENT_TYPE_PREFIXES: tuple[str, ...] = (
    "image/",
    "font/",
    "audio/",
    "video/",
    "application/octet-stream",
)


def _is_binary_payload(raw_body: str, content_type: str) -> tuple[bool, str]:
    ct_mime = (content_type or "").split(";", 1)[0].strip().lower()
    if any(ct_mime.startswith(prefix) for prefix in _BINARY_CONTENT_TYPE_PREFIXES):
        return True, ct_mime
    if "\x00" in raw_body:
        sample = raw_body[:4096]
        non_printable = sum(
            1 for ch in sample if ch not in ("\n", "\r", "\t") and (ord(ch) < 32 or ord(ch) == 127)
        )
        if sample and (non_printable / len(sample)) >= 0.20:
            return True, ct_mime or "application/octet-stream"
    return False, ct_mime


def clean_http_body(
    raw_body: str,
    *,
    content_type: str = "",
    max_chars: int | None = 3500,
) -> str:
    """Strip noisy HTML DOM layout elements and neutralize binary/null payloads while preserving text/errors."""
    if not raw_body:
        return ""
    is_bin, ct_label = _is_binary_payload(raw_body, content_type)
    if is_bin:
        byte_len = len(raw_body.encode("utf-8", errors="ignore"))
        return f"[binary content: {ct_label}, {byte_len} bytes]"

    text = raw_body.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    ct_lower = (content_type or "").lower()
    is_html = ("html" in ct_lower) or (
        "json" not in ct_lower and "text/plain" not in ct_lower and bool(_HTML_DETECT_RE.search(text[:2000]))
    )

    if not is_html:
        cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
        if max_chars is not None and max_chars > 0:
            return cleaned[:max_chars]
        return cleaned[:4_000_000]

    try:
        soup = BeautifulSoup(text, "lxml")
    except Exception:
        soup = BeautifulSoup(text, "html.parser")

    # Remove standard structural noise tags
    for tag_name in NOISE_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()

    # Remove menu / sidebar / footer wrapper elements by role, id, or class
    for el in list(soup.find_all(True)):
        if getattr(el, "attrs", None) is None:
            continue
        role = str(el.attrs.get("role") or "")
        el_id = str(el.attrs.get("id") or "")
        classes = " ".join(el.attrs.get("class") or []) if isinstance(el.attrs.get("class"), list) else str(el.attrs.get("class") or "")
        attr_blob = f"{role} {el_id} {classes}"
        if role.lower() in {"navigation", "menu", "menubar", "complementary", "contentinfo"} or _NOISE_ATTR_RE.search(attr_blob):
            el.decompose()

    # Preserve raw inline <script> only if small/payload-like; drop huge bundled scripts
    for sc in list(soup.find_all("script")):
        sc_txt = sc.get_text() or ""
        if len(sc_txt) > 500 or sc.get("src"):
            sc.decompose()

    # Extract readable text while keeping raw inline tags if needed for XSS inspection
    body_text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body_text.splitlines()]
    compact = "\n".join(ln for ln in lines if ln)
    if not compact:
        compact = re.sub(r"\s+", " ", text).strip()
    if max_chars is not None and max_chars > 0:
        return compact[:max_chars]
    return compact[:4_000_000]


def _slice_window(text: str, start_idx: int, end_idx: int, radius: int) -> str:
    if not text:
        return ""
    lo = max(0, start_idx - radius)
    hi = min(len(text), end_idx + radius)
    prefix = "... " if lo > 0 else ""
    suffix = " ..." if hi < len(text) else ""
    return f"{prefix}{text[lo:hi]}{suffix}"


def _find_anchor_span(text: str, anchors: list[str]) -> tuple[int, int] | None:
    if not text:
        return None
    low = text.lower()
    for a in anchors:
        s = (a or "").strip()
        if len(s) < 2:
            continue
        idx = low.find(s.lower())
        if idx >= 0:
            return idx, idx + len(s)
    m = _ERROR_ANCHOR_RE.search(text)
    if m:
        return m.start(), m.end()
    return None


def extract_contrastive_windows(
    *,
    atk_body: str,
    base_body: str,
    attack_payload: str = "",
    scanner_evidence: str = "",
    radius: int = 450,
    max_window_chars: int = 1200,
) -> tuple[str, str]:
    """Extract aligned context windows from R_atk and R_base around payload/error anchors or difflib hunk."""
    anchors = [attack_payload, scanner_evidence]

    # 1. Priority: anchor match in R_atk
    span = _find_anchor_span(atk_body, anchors)
    if span is not None:
        win_atk = _slice_window(atk_body, span[0], span[1], radius)[:max_window_chars]
        # Align R_base at approximately the same region or first diff
        win_base = _slice_window(base_body, min(span[0], len(base_body)), min(span[1], len(base_body)), radius)[:max_window_chars]
        return win_atk, win_base

    # 2. Fallback: first non-equal diff hunk via difflib
    if atk_body and base_body and atk_body != base_body:
        matcher = difflib.SequenceMatcher(None, base_body[:8000], atk_body[:8000], autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                win_atk = _slice_window(atk_body, j1, j2, radius)[:max_window_chars]
                win_base = _slice_window(base_body, i1, i2, radius)[:max_window_chars]
                return win_atk, win_base

    # 3. Default: leading slice
    return atk_body[:max_window_chars], base_body[:max_window_chars]
