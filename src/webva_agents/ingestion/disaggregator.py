"""Alert -> Case disaggregator, scope/path filter, and pre-verification non-CWE Info partitioner."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

from ..config import TargetConfig
from ..schemas import VerificationCase
from .zap_parser import ZapParser


@dataclass
class DisaggregationStats:
    raw_alert_count: int = 0
    raw_case_count: int = 0
    dropped_out_of_scope_count: int = 0
    dropped_excluded_path_count: int = 0
    informational_observations_count: int = 0
    promoted_info_with_cwe_count: int = 0
    in_scope_alert_count: int = 0
    in_scope_case_count: int = 0
    multi_instance_alert_count: int = 0
    informational_observations: list[VerificationCase] = field(default_factory=list)


def _normalize_host(raw: str) -> str:
    s = (raw or "").strip().lower()
    scheme = ""
    if "://" in s:
        parts = urlsplit(s)
        scheme = parts.scheme.lower()
        s = parts.netloc.lower()
    host = s.split("/", 1)[0].strip()
    if host.endswith(":80") and scheme in {"", "http"}:
        host = host[:-3]
    elif host.endswith(":443") and scheme in {"", "https"}:
        host = host[:-4]
    return host


def _normalize_exact_path(raw: str) -> str:
    """Normalize a URL or path string to lowercase path without trailing slash."""
    s = (raw or "").strip()
    if "://" in s:
        s = urlsplit(s).path
    else:
        s = s.split("?", 1)[0].split("#", 1)[0]
    s = s.strip().lower()
    if len(s) > 1 and s.endswith("/"):
        s = s[:-1]
    return s or "/"


def is_excluded_session_path(uri: str, excluded_paths: list[str]) -> bool:
    """Exact path check for session-destroying endpoints (NEVER substring match like 'reset')."""
    if not excluded_paths:
        return False
    target_path = _normalize_exact_path(uri)
    exact_exclusions = {_normalize_exact_path(p) for p in excluded_paths if p and p.strip()}
    return target_path in exact_exclusions


def is_informational_observation(case: VerificationCase) -> bool:
    """Pre-verification scope filter for non-CWE Info surface-discovery observations.

    Referencing the `kind: "informational"` concept in OASIS SARIF 2.1.0 Section 3.27.9,
    this implementation heuristic routes Info-severity ZAP alerts lacking any CWE
    weakness identifier (after title-based CWE inference) to a separate observation list
    so vulnerability TP/FP triage focuses on CWE-bearing security findings.
    """
    return case.raw_severity == "Info" and len(case.cwe_ids) == 0


def partition_informational_cases(
    cases: list[VerificationCase],
) -> tuple[list[VerificationCase], list[VerificationCase]]:
    """Split scope-filtered Cases into (actionable_security_cases, informational_observations)."""
    actionable: list[VerificationCase] = []
    informational: list[VerificationCase] = []
    for c in cases:
        if is_informational_observation(c):
            informational.append(c)
        else:
            if c.raw_severity == "Info" and len(c.cwe_ids) > 0:
                c.promoted_from_zap_info = True
            actionable.append(c)

    counts: dict[str, int] = {}
    for c in actionable:
        counts[c.alert_group_id] = counts.get(c.alert_group_id, 0) + 1
    for c in actionable:
        c.alert_instance_count = counts[c.alert_group_id]

    return actionable, informational


def filter_cases_by_scope_and_paths(
    cases: list[VerificationCase],
    target_config: TargetConfig,
) -> tuple[list[VerificationCase], int, int]:
    """Filter Cases by allowed_hosts and exact excluded_paths (never substring-matching paths like /reset-password)."""
    allowed = {_normalize_host(h) for h in target_config.allowed_hosts if _normalize_host(h)}

    kept: list[VerificationCase] = []
    dropped_oos = 0
    dropped_excl = 0

    for c in cases:
        case_host = _normalize_host(c.host or c.uri)
        if allowed and case_host not in allowed:
            dropped_oos += 1
            continue
        if is_excluded_session_path(c.uri, target_config.excluded_paths):
            dropped_excl += 1
            continue
        kept.append(c)

    counts: dict[str, int] = {}
    for c in kept:
        counts[c.alert_group_id] = counts.get(c.alert_group_id, 0) + 1
    for c in kept:
        c.alert_instance_count = counts[c.alert_group_id]

    return kept, dropped_oos, dropped_excl


def group_cases_by_alert(
    cases: list[VerificationCase],
) -> OrderedDict[str, list[VerificationCase]]:
    """Group Cases by alert_group_id for Alert-Level baseline comparison (Sun et al., 2026)."""
    groups: OrderedDict[str, list[VerificationCase]] = OrderedDict()
    for c in cases:
        groups.setdefault(c.alert_group_id, []).append(c)
    return groups


_GENERIC_PARENT_NAMES: frozenset[str] = frozenset(
    {"", ".", "tmp", "temp", "data", "zap_logs", "demo", "input", "inputs", "scans", "logs"}
)


def derive_dataset_id(scan_paths: Sequence[str | Path]) -> str:
    """Derive a clean, target-agnostic dataset_id from scan input file path(s)."""
    parts: list[str] = []
    for raw in scan_paths:
        p = Path(raw)
        stem = re.sub(r"[^a-z0-9]+", "_", p.stem.lower()).strip("_") or "dataset"
        parent = re.sub(r"[^a-z0-9]+", "_", p.parent.name.lower()).strip("_")
        if stem.startswith("zap_") and parent and parent not in _GENERIC_PARENT_NAMES:
            token = f"{parent}_{stem[4:]}"
        elif stem == "zap" and parent and parent not in _GENERIC_PARENT_NAMES:
            token = parent
        else:
            token = stem
        if token not in parts:
            parts.append(token)
    if not parts:
        return "unknown_dataset"
    joined = "__".join(parts)
    if len(joined) > 48:
        digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]
        return f"{joined[:39]}_{digest}"
    return joined


def disaggregate_alerts_to_cases(
    scan_paths: list[str | Path],
    target_config: TargetConfig,
    *,
    separate_informational: bool = True,
    dataset_id: str | None = None,
) -> tuple[list[VerificationCase], DisaggregationStats]:
    """Parse OWASP ZAP JSON into scope-filtered actionable Cases + SARIF info bucket."""
    zap_parser = ZapParser()
    resolved_dataset_id = (dataset_id or "").strip() or derive_dataset_id(scan_paths)

    raw_cases: list[VerificationCase] = []
    raw_alerts = 0

    for p_raw in scan_paths:
        p = Path(p_raw)
        if zap_parser.can_parse(p):
            parsed_cases, alert_cnt = zap_parser.parse(p)
            for c in parsed_cases:
                c.dataset_id = resolved_dataset_id
            raw_cases.extend(parsed_cases)
            raw_alerts += alert_cnt
        else:
            raise ValueError(
                f"Unsupported DAST scan format (only OWASP ZAP JSON supported): {p}"
            )

    in_scope, dropped_oos, dropped_excl = filter_cases_by_scope_and_paths(raw_cases, target_config)
    if separate_informational:
        actionable, info_obs = partition_informational_cases(in_scope)
    else:
        actionable, info_obs = in_scope, []

    grouped = group_cases_by_alert(actionable)
    multi_cnt = sum(1 for grp in grouped.values() if len(grp) >= 2)
    promoted_info_cnt = sum(1 for c in actionable if c.raw_severity == "Info" and len(c.cwe_ids) > 0)

    stats = DisaggregationStats(
        raw_alert_count=raw_alerts,
        raw_case_count=len(raw_cases),
        dropped_out_of_scope_count=dropped_oos,
        dropped_excluded_path_count=dropped_excl,
        informational_observations_count=len(info_obs),
        promoted_info_with_cwe_count=promoted_info_cnt,
        in_scope_alert_count=len(grouped),
        in_scope_case_count=len(actionable),
        multi_instance_alert_count=multi_cnt,
        informational_observations=info_obs,
    )
    return actionable, stats
