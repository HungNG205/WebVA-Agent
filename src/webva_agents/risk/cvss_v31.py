"""FIRST CVSS v3.1 Base & Environmental calculator (Chapter 1 Equations 1.1-1.8, Temporal=1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from ..config import AssetProfile
from ..schemas import CvssCalculationTrace, SeverityLevel, VerificationCase

CvssVectorSource = Literal["SCANNER_CVSS", "CWE_ESTIMATED", "SEVERITY_FALLBACK"]

# FIRST CVSS v3.1 official metric weights.
_AV_WEIGHT: dict[str, float] = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_AC_WEIGHT: dict[str, float] = {"L": 0.77, "H": 0.44}
_PR_WEIGHT_U: dict[str, float] = {"N": 0.85, "L": 0.62, "H": 0.27}
_PR_WEIGHT_C: dict[str, float] = {"N": 0.85, "L": 0.68, "H": 0.50}
_UI_WEIGHT: dict[str, float] = {"N": 0.85, "R": 0.62}
_CIA_WEIGHT: dict[str, float] = {"N": 0.00, "L": 0.22, "H": 0.56}
_REQ_WEIGHT: dict[str, float] = {"L": 0.50, "M": 1.00, "H": 1.50, "X": 1.00}

# CWE classes where an active prevention-mode HTTP WAF raises Attack Complexity to H.
WAF_MITIGATABLE_CWES: frozenset[str] = frozenset(
    {"CWE-89", "CWE-79", "CWE-78", "CWE-77", "CWE-22", "CWE-918", "CWE-611", "CWE-502"}
)

# Conservative CWE-to-CVSS v3.1 Base Vector mapping for pure DAST alerts.
_CWE_ESTIMATED_VECTORS: dict[str, str] = {
    "CWE-89:GET": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
    "CWE-89:WRITE": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",
    "CWE-200:exposed_env_file": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
    "CWE-200:exposed_metrics_endpoint": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-200:server_banner_leak": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-497:server_banner_leak": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-200:x_powered_by_leak": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-497:x_powered_by_leak": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-264:permissive_cors_global": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-942:permissive_cors_global": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-78": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    "CWE-77": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    "CWE-79": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N",
    "CWE-22": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
    "CWE-918": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:N/A:N",
    "CWE-601": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N",
    "CWE-611": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:L",
    "CWE-502": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    "CWE-287": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",
    "CWE-639": "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:L/A:N",
    "CWE-352": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-345": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-829": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-942": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-530": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
    "CWE-538": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-548": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-541": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-550": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-497": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-1295": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-615": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "CWE-1395": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:L/A:N",
    "CWE-614": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N",
    "CWE-1004": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N",
    "CWE-1275": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:N/I:L/A:N",
    "CWE-598": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N",
    "CWE-693": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-1021": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:L/A:N",
    "CWE-200": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
}

_SEVERITY_FALLBACK_VECTORS: dict[SeverityLevel, str] = {
    "Critical": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",
    "High": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
    "Medium": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
    "Low": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N",
    "Info": "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:N/I:N/A:N",
}


def roundup_first(value: float | Decimal) -> float:
    """FIRST CVSS v3.1 Appendix A Roundup using Decimal ROUND_HALF_UP."""
    scaled = (Decimal(str(value)) * Decimal("100000")).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    )
    int_input = int(scaled)
    if (int_input % 10000) == 0:
        return int_input / 100000.0
    return (math.floor(int_input / 10000) + 1) / 10.0


@dataclass
class CvssCalculationResult:
    vector_source: CvssVectorSource
    base_vector: str
    base_score: float
    env_vector: str
    env_score: float
    effective_metrics: dict[str, str]
    cvss_trace: CvssCalculationTrace


class CvssV31Calculator:
    """Deterministic CVSS v3.1 calculator implementing Chapter 1 (1.1)-(1.8) with Temporal=1.0."""

    @staticmethod
    def parse_vector(vector: str) -> dict[str, str]:
        raw = vector.strip()
        if raw.startswith("CVSS:3.1/") or raw.startswith("CVSS:3.0/"):
            raw = raw.split("/", 1)[1]
        metrics: dict[str, str] = {}
        for token in raw.split("/"):
            if ":" not in token:
                continue
            k, v = token.split(":", 1)
            metrics[k.strip().upper()] = v.strip().upper()
        required = {"AV", "AC", "PR", "UI", "S", "C", "I", "A"}
        missing = required - set(metrics.keys())
        if missing:
            raise ValueError(f"Incomplete CVSS v3.1 vector (missing {sorted(missing)}): {vector}")
        return metrics

    @staticmethod
    def _compute_base_details(
        metrics: dict[str, str],
    ) -> tuple[float, float, float, float, str]:
        c_w = _CIA_WEIGHT[metrics["C"]]
        i_w = _CIA_WEIGHT[metrics["I"]]
        a_w = _CIA_WEIGHT[metrics["A"]]
        # Equation (1.1)
        iss = 1.0 - ((1.0 - c_w) * (1.0 - i_w) * (1.0 - a_w))
        scope = metrics["S"]
        # Equation (1.2)
        if scope == "U":
            impact = 6.42 * iss
        else:
            impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)

        pr_w = _PR_WEIGHT_U[metrics["PR"]] if scope == "U" else _PR_WEIGHT_C[metrics["PR"]]
        # Equation (1.3)
        exploitability = (
            8.22
            * _AV_WEIGHT[metrics["AV"]]
            * _AC_WEIGHT[metrics["AC"]]
            * pr_w
            * _UI_WEIGHT[metrics["UI"]]
        )
        if impact <= 0.0:
            return 0.0, round(iss, 4), round(impact, 4), round(exploitability, 4), "Impact <= 0 -> BaseScore = 0.0"

        # Equation (1.4)
        k = 1.0 if scope == "U" else 1.08
        k_str = "1.0" if scope == "U" else "1.08"
        score = roundup_first(min(k * (impact + exploitability), 10.0))
        summary = f"Roundup(min({k_str} * ({impact:.4f} + {exploitability:.4f}), 10.0)) = {score:.1f}"
        return score, round(iss, 4), round(impact, 4), round(exploitability, 4), summary

    @staticmethod
    def _compute_env_details(
        base_metrics: dict[str, str],
        env_overrides: dict[str, str],
    ) -> tuple[float, dict[str, str], float, float, float, str]:
        def eff(mod_key: str, base_key: str) -> str:
            val = env_overrides.get(mod_key, "X")
            return base_metrics[base_key] if val in {"X", ""} else val

        mav = eff("MAV", "AV")
        mac = eff("MAC", "AC")
        mpr = eff("MPR", "PR")
        mui = eff("MUI", "UI")
        ms = eff("MS", "S")
        mc = eff("MC", "C")
        mi = eff("MI", "I")
        ma = eff("MA", "A")
        cr = env_overrides.get("CR", "M")
        ir = env_overrides.get("IR", "M")
        ar = env_overrides.get("AR", "M")

        # Equation (1.5): MISS capped at 0.915
        miss = min(
            1.0
            - (1.0 - _REQ_WEIGHT[cr] * _CIA_WEIGHT[mc])
            * (1.0 - _REQ_WEIGHT[ir] * _CIA_WEIGHT[mi])
            * (1.0 - _REQ_WEIGHT[ar] * _CIA_WEIGHT[ma]),
            0.915,
        )

        # Equation (1.6): MS=U vs MS=C (0.9731, exponent 13)
        if ms == "U":
            mod_impact = 6.42 * miss
        else:
            mod_impact = 7.52 * (miss - 0.029) - 3.25 * ((miss * 0.9731 - 0.02) ** 13)

        effective = {
            "MAV": mav,
            "MAC": mac,
            "MPR": mpr,
            "MUI": mui,
            "MS": ms,
            "MC": mc,
            "MI": mi,
            "MA": ma,
            "CR": cr,
            "IR": ir,
            "AR": ar,
        }
        mpr_w = _PR_WEIGHT_U[mpr] if ms == "U" else _PR_WEIGHT_C[mpr]
        # Equation (1.7)
        mod_exp = (
            8.22
            * _AV_WEIGHT[mav]
            * _AC_WEIGHT[mac]
            * mpr_w
            * _UI_WEIGHT[mui]
        )
        if mod_impact <= 0.0:
            return 0.0, effective, round(miss, 4), round(mod_impact, 4), round(mod_exp, 4), "ModifiedImpact <= 0 -> EnvScore = 0.0"

        # Equation (1.8): Environmental Score with Temporal fixed at E=RL=RC=1.0 (Not Defined)
        k = 1.0 if ms == "U" else 1.08
        k_str = "1.0" if ms == "U" else "1.08"
        env_score = roundup_first(min(k * (mod_impact + mod_exp), 10.0))
        summary = f"Roundup(min({k_str} * ({mod_impact:.4f} + {mod_exp:.4f}), 10.0)) = {env_score:.1f} (Temporal=1.0)"
        return env_score, effective, round(miss, 4), round(mod_impact, 4), round(mod_exp, 4), summary

    def select_base_vector(self, case: VerificationCase) -> tuple[str, CvssVectorSource]:
        if case.cvss_hint_vector and case.cvss_hint_vector.startswith("CVSS:3."):
            return case.cvss_hint_vector, "SCANNER_CVSS"

        if case.primary_cwe == "CWE-89":
            is_write = case.method.upper() in {"POST", "PUT", "DELETE", "PATCH"}
            vec = (
                _CWE_ESTIMATED_VECTORS["CWE-89:WRITE"]
                if is_write
                else _CWE_ESTIMATED_VECTORS["CWE-89:GET"]
            )
            return vec, "CWE_ESTIMATED"

        if case.canonical_vuln_key in _CWE_ESTIMATED_VECTORS:
            return _CWE_ESTIMATED_VECTORS[case.canonical_vuln_key], "CWE_ESTIMATED"

        if case.primary_cwe and case.primary_cwe in _CWE_ESTIMATED_VECTORS:
            return _CWE_ESTIMATED_VECTORS[case.primary_cwe], "CWE_ESTIMATED"

        return _SEVERITY_FALLBACK_VECTORS[case.raw_severity], "SEVERITY_FALLBACK"

    def _derive_env_overrides(
        self,
        case: VerificationCase,
        base_metrics: dict[str, str],
        asset_profile: AssetProfile,
    ) -> tuple[dict[str, str], list[str]]:
        overrides: dict[str, str] = {}
        reasons: list[str] = []
        base_av = base_metrics["AV"]
        base_ac = base_metrics["AC"]

        # Exposure -> MAV
        if asset_profile.exposure == "internal" and base_av == "N":
            overrides["MAV"] = "A"
            reasons.append("exposure=internal (AV:N) -> MAV:A")
        elif asset_profile.exposure == "isolated_test" and base_av in {"N", "A"}:
            overrides["MAV"] = "L"
            reasons.append(f"exposure=isolated_test (AV:{base_av}) -> MAV:L")
        else:
            reasons.append(f"exposure={asset_profile.exposure} -> MAV:{base_av}")

        mav_eff = overrides.get("MAV", base_av)

        # CIA Security Requirements
        if (
            asset_profile.exposure == "isolated_test"
            and asset_profile.environment_tier == "development"
        ):
            overrides["CR"] = "L"
            overrides["IR"] = "L"
            overrides["AR"] = "L"
            reasons.append("exposure=isolated_test & tier=development -> CR/IR/AR:L")
        else:
            overrides["CR"] = asset_profile.security_requirements.CR
            overrides["IR"] = asset_profile.security_requirements.IR
            overrides["AR"] = asset_profile.security_requirements.AR
            reasons.append(
                f"security_requirements -> CR:{overrides['CR']}, IR:{overrides['IR']}, AR:{overrides['AR']}"
            )

        # 4-condition active WAF prevention control (requires MAV_eff == "N")
        if (
            asset_profile.waf_enabled
            and asset_profile.waf_mode == "prevention"
            and base_ac == "L"
            and mav_eff == "N"
            and case.primary_cwe in WAF_MITIGATABLE_CWES
        ):
            overrides["MAC"] = "H"
            reasons.append(
                f"waf_prevention_4_conditions (mode=prevention, AC=L, MAV_eff=N, cwe={case.primary_cwe}) -> MAC:H"
            )
        elif asset_profile.waf_enabled:
            reasons.append(
                f"waf_not_applied (mode={asset_profile.waf_mode}, AC={base_ac}, MAV_eff={mav_eff}, cwe={case.primary_cwe})"
            )

        return overrides, reasons

    @staticmethod
    def format_env_vector(base_vector: str, env_overrides: dict[str, str]) -> str:
        order = ["CR", "IR", "AR", "MAV", "MAC", "MPR", "MUI", "MS", "MC", "MI", "MA"]
        suffix = [
            f"{k}:{env_overrides[k]}"
            for k in order
            if k in env_overrides and env_overrides[k] not in {"X", ""}
        ]
        return f"{base_vector}/" + "/".join(suffix) if suffix else base_vector

    def calculate_for_case(
        self,
        case: VerificationCase,
        asset_profile: AssetProfile,
    ) -> CvssCalculationResult:
        base_vector, source = self.select_base_vector(case)
        base_metrics = self.parse_vector(base_vector)
        base_score, iss, base_impact, base_exp, base_formula = self._compute_base_details(base_metrics)
        env_overrides, reasons = self._derive_env_overrides(case, base_metrics, asset_profile)
        env_score, effective, miss, mod_impact, mod_exp, env_formula = self._compute_env_details(
            base_metrics, env_overrides
        )
        env_vector = self.format_env_vector(base_vector, env_overrides)
        trace = CvssCalculationTrace(
            vector_source=source,
            base_vector=base_vector,
            env_vector=env_vector,
            env_override_reasons=reasons,
            iss=iss,
            base_impact=base_impact,
            base_exploitability=base_exp,
            miss=miss,
            modified_impact=mod_impact,
            modified_exploitability=mod_exp,
            base_formula_summary=base_formula,
            env_formula_summary=env_formula,
        )
        return CvssCalculationResult(
            vector_source=source,
            base_vector=base_vector,
            base_score=base_score,
            env_vector=env_vector,
            env_score=env_score,
            effective_metrics=effective,
            cvss_trace=trace,
        )
