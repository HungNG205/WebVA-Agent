"""Remediation Advisor, ModSecurity WAF Static Validator & Dynamic Sandbox Tester (pure DAST)."""

from .advisor import RemediationAdvisor, get_advisor_prompt_fingerprint
from .waf_dynamic_tester import (
    ModSecurityDynamicTester,
    prepare_sandbox_rule,
    rewrite_url_to_sandbox,
)
from .waf_validator import (
    ModSecurityStaticValidator,
    is_waf_applicable,
    map_default_crs_category,
)

__all__ = [
    "ModSecurityDynamicTester",
    "ModSecurityStaticValidator",
    "RemediationAdvisor",
    "get_advisor_prompt_fingerprint",
    "is_waf_applicable",
    "map_default_crs_category",
    "prepare_sandbox_rule",
    "rewrite_url_to_sandbox",
]
