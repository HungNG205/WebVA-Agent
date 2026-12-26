"""DAST ingestion package: OWASP ZAP JSON, normalizer, and Case disaggregator."""

from .disaggregator import (
    DisaggregationStats,
    derive_dataset_id,
    disaggregate_alerts_to_cases,
    filter_cases_by_scope_and_paths,
    group_cases_by_alert,
    is_informational_observation,
    partition_informational_cases,
)
from .normalizer import (
    PASSIVE_CONFIG_CLASSES,
    SITE_WIDE_CLASSES,
    build_canonical_vuln_key,
    map_owasp_2025,
    normalize_cwes,
    normalize_severity,
    normalize_url,
    normalize_vuln_class,
)
from .zap_parser import ZapParser

__all__ = [
    "DisaggregationStats",
    "PASSIVE_CONFIG_CLASSES",
    "SITE_WIDE_CLASSES",
    "ZapParser",
    "build_canonical_vuln_key",
    "derive_dataset_id",
    "disaggregate_alerts_to_cases",
    "filter_cases_by_scope_and_paths",
    "group_cases_by_alert",
    "is_informational_observation",
    "map_owasp_2025",
    "normalize_cwes",
    "normalize_severity",
    "normalize_url",
    "normalize_vuln_class",
    "partition_informational_cases",
]
