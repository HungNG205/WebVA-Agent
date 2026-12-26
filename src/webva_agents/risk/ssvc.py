"""Post-verification CISA SSVC v2.0 36-combination Deployer classifier (pure DAST)."""

from __future__ import annotations

from ..config import AssetProfile
from ..ingestion.normalizer import PASSIVE_CONFIG_CLASSES
from ..schemas import (
    CaseVerdict,
    FinalSsvcDecision,
    RiskAssessment,
    SsvcAutomatable,
    SsvcDecision,
    SsvcDecisionTrace,
    SsvcExploitation,
    SsvcInputs,
    SsvcMissionWellbeing,
    SsvcTechnicalImpact,
    VerificationCase,
)
from .cvss_v31 import CvssCalculationResult, CvssV31Calculator

# Complete 36-combination CISA SSVC v2.0 Deployer decision table (Chapter 1).
CISA_SSVC_V2_TABLE: dict[
    tuple[SsvcExploitation, SsvcAutomatable, SsvcTechnicalImpact, SsvcMissionWellbeing],
    SsvcDecision,
] = {
    # Active
    ("Active", "Yes", "Total", "High"): "Act",
    ("Active", "Yes", "Total", "Medium"): "Act",
    ("Active", "Yes", "Total", "Low"): "Attend",
    ("Active", "Yes", "Partial", "High"): "Act",
    ("Active", "Yes", "Partial", "Medium"): "Attend",
    ("Active", "Yes", "Partial", "Low"): "Track*",
    ("Active", "No", "Total", "High"): "Act",
    ("Active", "No", "Total", "Medium"): "Attend",
    ("Active", "No", "Total", "Low"): "Attend",
    ("Active", "No", "Partial", "High"): "Attend",
    ("Active", "No", "Partial", "Medium"): "Attend",
    ("Active", "No", "Partial", "Low"): "Track",
    # PoC
    ("PoC", "Yes", "Total", "High"): "Act",
    ("PoC", "Yes", "Total", "Medium"): "Attend",
    ("PoC", "Yes", "Total", "Low"): "Track*",
    ("PoC", "Yes", "Partial", "High"): "Attend",
    ("PoC", "Yes", "Partial", "Medium"): "Track",
    ("PoC", "Yes", "Partial", "Low"): "Track",
    ("PoC", "No", "Total", "High"): "Attend",
    ("PoC", "No", "Total", "Medium"): "Track*",
    ("PoC", "No", "Total", "Low"): "Track",
    ("PoC", "No", "Partial", "High"): "Track*",
    ("PoC", "No", "Partial", "Medium"): "Track",
    ("PoC", "No", "Partial", "Low"): "Track",
    # None
    ("None", "Yes", "Total", "High"): "Attend",
    ("None", "Yes", "Total", "Medium"): "Track",
    ("None", "Yes", "Total", "Low"): "Track",
    ("None", "Yes", "Partial", "High"): "Attend",
    ("None", "Yes", "Partial", "Medium"): "Track",
    ("None", "Yes", "Partial", "Low"): "Track",
    ("None", "No", "Total", "High"): "Track*",
    ("None", "No", "Total", "Medium"): "Track",
    ("None", "No", "Total", "Low"): "Track",
    ("None", "No", "Partial", "High"): "Track",
    ("None", "No", "Partial", "Medium"): "Track",
    ("None", "No", "Partial", "Low"): "Track",
}

SSVC_WEIGHT: dict[FinalSsvcDecision, int] = {
    "Act": 4,
    "Attend": 3,
    "Track*": 2,
    "Track": 1,
    "Suppressed": 0,
}

TOTAL_IMPACT_CLASSES: frozenset[str] = frozenset(
    {
        "CWE-89",
        "CWE-78",
        "CWE-77",
        "CWE-94",
        "CWE-22",
        "CWE-918",
        "CWE-611",
        "CWE-502",
        "CWE-287",
        "CWE-200:exposed_env_file",
        "CWE-530",
    }
)


def lookup_cisa_ssvc_v2(inputs: SsvcInputs) -> SsvcDecision:
    key = (
        inputs.exploitation,
        inputs.automatable,
        inputs.technical_impact,
        inputs.mission_wellbeing,
    )
    return CISA_SSVC_V2_TABLE[key]


class CisaSsvcClassifier:
    """Post-verification pure-DAST risk classifier combining CVSS v3.1 Env & CISA SSVC v2.0."""

    def __init__(self, *, cvss_calculator: CvssV31Calculator | None = None) -> None:
        self.cvss_calculator = cvss_calculator or CvssV31Calculator()

    def _derive_inputs(
        self,
        *,
        case: VerificationCase,
        verdict: CaseVerdict,
        asset_profile: AssetProfile,
        cvss_res: CvssCalculationResult,
        active_exploitation: bool = False,
    ) -> tuple[SsvcInputs, SsvcDecisionTrace]:
        eff = cvss_res.effective_metrics

        # 1. Exploitation: anchored directly to live HTTP Replay (Chapter 1).
        exploitation: SsvcExploitation
        if active_exploitation:
            exploitation = "Active"
            exp_reason = "Explicit active exploitation indicator flagged -> Active"
        elif (
            verdict.final_verdict == "TP"
            and verdict.has_live_exploitation_proof
            and case.normalized_vuln_class not in PASSIVE_CONFIG_CLASSES
        ):
            exploitation = "PoC"
            exp_reason = (
                "Verified TP with direct live HTTP Replay proof "
                f"(class={case.normalized_vuln_class}) -> PoC"
            )
        else:
            exploitation = "None"
            if case.normalized_vuln_class in PASSIVE_CONFIG_CLASSES:
                exp_reason = f"Passive configuration class ({case.normalized_vuln_class}) -> None"
            else:
                exp_reason = f"verdict={verdict.final_verdict}, live_proof={verdict.has_live_exploitation_proof} -> None"

        # 2. Automatable
        automatable: SsvcAutomatable
        if asset_profile.exposure == "isolated_test":
            automatable = "No"
            auto_reason = "exposure=isolated_test -> No"
        elif (
            eff["MAV"] == "N"
            and eff["MAC"] == "L"
            and eff["MPR"] == "N"
            and eff["MUI"] == "N"
        ):
            automatable = "Yes"
            auto_reason = "MAV=N, MAC=L, MPR=N, MUI=N -> Yes"
        else:
            automatable = "No"
            auto_reason = (
                f"MAV={eff['MAV']}, MAC={eff['MAC']}, MPR={eff['MPR']}, MUI={eff['MUI']} -> No"
            )

        # 3. Technical Impact
        technical_impact: SsvcTechnicalImpact
        if eff["MC"] == "H" and eff["MI"] == "H":
            technical_impact = "Total"
            impact_reason = "MC=H and MI=H -> Total"
        elif eff["MS"] == "C" and (eff["MC"] == "H" or eff["MI"] == "H"):
            technical_impact = "Total"
            impact_reason = f"MS=C with MC={eff['MC']}, MI={eff['MI']} -> Total"
        elif case.canonical_vuln_key in TOTAL_IMPACT_CLASSES or (
            case.primary_cwe is not None and case.primary_cwe in TOTAL_IMPACT_CLASSES
        ):
            technical_impact = "Total"
            impact_reason = f"{case.canonical_vuln_key} in TOTAL_IMPACT_CLASSES -> Total"
        else:
            technical_impact = "Partial"
            impact_reason = f"MC={eff['MC']}, MI={eff['MI']}, MS={eff['MS']} -> Partial"

        # 4. Mission & Well-being
        mission: SsvcMissionWellbeing
        if asset_profile.environment_tier == "development":
            mission = "Low"
            mission_reason = "environment_tier=development -> Low"
        else:
            mission = asset_profile.mission_wellbeing
            mission_reason = f"asset_profile.mission_wellbeing={mission} -> {mission}"

        inputs = SsvcInputs(
            exploitation=exploitation,
            automatable=automatable,
            technical_impact=technical_impact,
            mission_wellbeing=mission,
        )
        decision = lookup_cisa_ssvc_v2(inputs)
        trace = SsvcDecisionTrace(
            exploitation_reason=exp_reason,
            automatable_reason=auto_reason,
            technical_impact_reason=impact_reason,
            mission_reason=mission_reason,
            decision_rule=f"({exploitation}, {automatable}, {technical_impact}, {mission}) -> {decision}",
        )
        return inputs, trace

    def assess_case(
        self,
        *,
        case: VerificationCase,
        verdict: CaseVerdict,
        asset_profile: AssetProfile,
        active_exploitation: bool = False,
    ) -> RiskAssessment:
        """Compute CVSS v3.1 Env & CISA SSVC v2.0; suppress confirmed FP cases."""
        cvss_res = self.cvss_calculator.calculate_for_case(case, asset_profile)
        inputs, trace = self._derive_inputs(
            case=case,
            verdict=verdict,
            asset_profile=asset_profile,
            cvss_res=cvss_res,
            active_exploitation=active_exploitation,
        )

        if verdict.final_verdict == "FP":
            trace.decision_rule = "Verified FP -> Suppressed (excluded from active remediation)"
            return RiskAssessment(
                case_id=case.case_id,
                cvss_base_score=cvss_res.base_score,
                cvss_env_score=cvss_res.env_score,
                cvss_base_vector=cvss_res.base_vector,
                cvss_env_vector=cvss_res.env_vector,
                ssvc_inputs=inputs,
                ssvc_decision="Suppressed",
                is_suppressed=True,
                priority_rank=0,
                cvss_trace=cvss_res.cvss_trace,
                ssvc_trace=trace,
            )

        decision: FinalSsvcDecision = lookup_cisa_ssvc_v2(inputs)
        return RiskAssessment(
            case_id=case.case_id,
            cvss_base_score=cvss_res.base_score,
            cvss_env_score=cvss_res.env_score,
            cvss_base_vector=cvss_res.base_vector,
            cvss_env_vector=cvss_res.env_vector,
            ssvc_inputs=inputs,
            ssvc_decision=decision,
            is_suppressed=False,
            priority_rank=0,
            cvss_trace=cvss_res.cvss_trace,
            ssvc_trace=trace,
        )

    def assess_and_rank(
        self,
        *,
        cases: list[VerificationCase],
        verdicts: dict[str, CaseVerdict],
        asset_profile: AssetProfile,
    ) -> dict[str, RiskAssessment]:
        """Assess all cases and assign 1-based priority ranks descending by SSVC & CVSS Env."""
        assessments: list[RiskAssessment] = []
        for case in cases:
            verdict = verdicts[case.case_id]
            assessments.append(
                self.assess_case(case=case, verdict=verdict, asset_profile=asset_profile)
            )

        ordered = sorted(
            assessments,
            key=lambda r: (
                SSVC_WEIGHT[r.ssvc_decision],
                1 if verdicts[r.case_id].final_verdict == "TP" else 0,
                r.cvss_env_score,
                r.cvss_base_score,
                r.case_id,
            ),
            reverse=True,
        )
        for rank, item in enumerate(ordered, start=1):
            item.priority_rank = rank
        return {r.case_id: r for r in ordered}
