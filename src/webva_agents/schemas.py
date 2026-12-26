"""Pydantic v2 data contracts for WebVA-Agents (UPCEV + RAG-1 + SARIF 2.1.0 informational split)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceTool = Literal["owasp_zap"]
SeverityLevel = Literal["Info", "Low", "Medium", "High", "Critical"]
PromptStrategy = Literal["baseline", "cev_prompt"]
GranularityMode = Literal["case_level", "alert_level"]
VerdictLabel = Literal["TP", "FP", "Uncertain"]
ProofClass = Literal["I", "II", "III"]
ConfidenceLevel = Literal["Low", "Medium", "High"]
SsvcExploitation = Literal["None", "PoC", "Active"]
SsvcAutomatable = Literal["No", "Yes"]
SsvcTechnicalImpact = Literal["Partial", "Total"]
SsvcMissionWellbeing = Literal["Low", "Medium", "High"]
SsvcDecision = Literal["Track", "Track*", "Attend", "Act"]
FinalSsvcDecision = Literal["Track", "Track*", "Attend", "Act", "Suppressed"]
RemediationStrategy = Literal["code_fix", "config_hardening", "virtual_patch_only"]
AdvisorGenerationStatus = Literal[
    "succeeded_first_try",
    "succeeded_after_retry",
    "partial_missing_fields",
    "fallback_used",
    "error_confirmed",
]
KbRetrievalStatus = Literal[
    "kb_grounded",
    "taxonomy_only_no_owasp_cs",
    "no_suitable_kb_chunk",
    "retriever_disabled",
]
ContentCompleteness = Literal[
    "complete",
    "partial_content",
    "summary_only",
    "empty",
]
CapecSource = Literal[
    "llm_cited",
    "kb_graph_mapped",
    "expert_verified",
    "unverified",
]
QuoteEvidentiaryRole = Literal[
    "direct_proof",
    "context_or_header_anchor",
    "generic_status_only",
    "unverified",
]
WafStaticStatus = Literal["NOT_APPLICABLE", "PASSED", "FAILED"]
WafDynamicStatus = Literal["NOT_APPLICABLE", "NOT_TESTED", "PASSED", "FAILED"]
CrsFallbackStatus = Literal["NOT_NEEDED", "RECOMMENDED"]
WafDeploymentStatus = Literal["NOT_DEPLOYED", "AUDIT_MODE_READY"]
RunStatus = Literal["COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"]


class RAGCitation(BaseModel):
    chunk_id: str
    source_kb: Literal["CWE", "CAPEC", "ATTACK", "OWASP_CS"]
    section_title: str = ""
    retrieval_score: float = 0.0


class VerificationCase(BaseModel):
    """Atomic DAST verification unit (1 Alert Instance = 1 independent Case)."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    dataset_id: str = ""
    evidence_hash: str = ""
    alert_group_id: str
    source_tool: SourceTool
    rule_id: str
    title: str
    description: str = ""
    solution_hint: str = ""
    raw_severity: SeverityLevel = "Medium"
    scanner_confidence: str = "Medium"
    cwe_ids: list[str] = Field(default_factory=list)
    primary_cwe: str | None = None
    normalized_vuln_class: str = "generic_web_flaw"
    canonical_vuln_key: str = "CWE-0:generic_web_flaw"
    owasp_category: str | None = None

    # Concrete HTTP endpoint & payload metadata
    host: str
    method: str = "GET"
    uri: str
    normalized_path: str = "/"
    param_name: str = ""
    attack_payload: str = ""
    scanner_evidence: str = ""
    other_info: str = ""
    raw_request: str = ""
    raw_response: str = ""
    original_response_body_length: int = 0
    original_response_body_bytes: int | None = None
    stored_response_body_chars: int = 0
    declared_content_length: int | None = None
    raw_response_truncated: bool = False
    truncation_reason: str = ""
    original_evidence_excerpt: str = ""
    has_original_http_messages: bool = False
    original_auth_present: bool | None = None
    promoted_from_zap_info: bool = False
    cvss_hint_vector: str | None = None

    # Alert-Level comparison metadata
    alert_instance_count: int = 1


class HttpSnapshot(BaseModel):
    """Single HTTP request/response snapshot captured during local replay."""

    method: str
    url: str
    request_headers: dict[str, str] = Field(default_factory=dict)
    request_body: str = ""
    status_code: int = 0
    response_headers: dict[str, str] = Field(default_factory=dict)
    raw_body: str = ""
    cleaned_body: str = ""
    body_length: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None


class ReplayDiff(BaseModel):
    """Differential HTTP features computed from comparing R_atk vs R_base."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    dataset_id: str = ""
    evidence_hash: str = ""
    cache_key: str = ""
    auth_fingerprint: str = ""
    replayed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    attack_snapshot: HttpSnapshot
    baseline_snapshot: HttpSnapshot
    status_delta: int = 0
    length_delta: int = 0
    elapsed_ms_delta: float = 0.0
    timing_samples_delta_ms: list[float] = Field(default_factory=list)
    timing_anomaly_confirmed: bool = False
    raw_reflection: bool = False
    sensitive_headers: dict[str, str] = Field(default_factory=dict)
    response_content_type: str = ""
    context_window_atk: str = ""
    context_window_base: str = ""
    diff_summary: str = ""
    evidence_source: Literal["live_replay", "zap_original_passive"] = "live_replay"
    scan_auth_mode: Literal["auth", "unauth", "unknown"] = "unknown"
    request_has_session_header: bool = False
    replay_auth_context: Literal["authenticated", "session_cookie_present", "unauthenticated", "unknown"] = "unknown"
    auth_gate_blocked: bool = False
    from_cache: bool = False


class TargetCanary(BaseModel):
    """Single target-origin Soft-404 calibration response from a guaranteed-nonexistent URL."""

    model_config = ConfigDict(extra="ignore")

    origin: str
    probe_url: str
    status_code: int = 0
    content_type: str = ""
    cleaned_body: str = ""
    body_length: int = 0


class HttpContextFacts(BaseModel):
    """Pure HTTP RFC 9110 request/response framing context."""

    scheme: str = "http"
    method: str = "GET"
    path: str = "/"
    query_string: str = ""
    path_extension: str = ""
    evidence_source: str = "unknown"
    status_original: int | None = None
    status_atk: int = 0
    status_base: int = 0
    status_is_2xx: bool = False
    http_status_changed: bool | None = None
    content_type_atk: str = ""
    body_length_atk: int = 0
    body_has_html_markup: bool = False
    matches_nonexistent_fallback: bool = False
    scan_auth_mode: str = "unknown"
    request_has_session_header: bool = False
    replay_auth_context: str = "unknown"
    auth_gate_blocked: bool = False


class DiffSignalFacts(BaseModel):
    """Objective differential signals between R_atk and R_base."""

    status_changed: bool = False
    length_delta: int = 0
    body_similarity: float = 1.0
    raw_reflection: bool = False
    elapsed_ms_atk: float = 0.0
    elapsed_ms_base: float = 0.0
    elapsed_ms_delta: float = 0.0
    timing_anomaly_confirmed: bool = False


class ControlMetadataFacts(BaseModel):
    """Objective HTTP response control headers and Set-Cookie attributes (RFC 9110 / RFC 6265)."""

    response_header_names: list[str] = Field(default_factory=list)
    response_headers_present: dict[str, str] = Field(default_factory=dict)
    cookie_flags: list[str] = Field(default_factory=list)


class SanitizedBodyFacts(BaseModel):
    """DOM-cleaned contrastive response windows for R_atk and R_base."""

    r_atk_window: str = ""
    r_base_window: str = ""
    original_scan_window: str = ""
    attack_error: str | None = None


class ObjectiveEvidencePacket(BaseModel):
    """UPCEV Step-1 universal RFC 9110 evidence packet shared identically across all 3 LLM configs."""

    http_context: HttpContextFacts = Field(default_factory=HttpContextFacts)
    diff_signals: DiffSignalFacts = Field(default_factory=DiffSignalFacts)
    control_metadata: ControlMetadataFacts = Field(default_factory=ControlMetadataFacts)
    sanitized_body: SanitizedBodyFacts = Field(default_factory=SanitizedBodyFacts)


class AttackTechniqueRef(BaseModel):
    technique_id: str
    technique_name: str = ""
    tactic: str = ""


class BaselineVerifierPayload(BaseModel):
    """Clean Stage-3 baseline JSON Schema for Alert-Level & Case-Level Baseline (zero UPCEV proof_class)."""

    verdict: VerdictLabel
    confidence: ConfidenceLevel
    evidence_quote: str = Field(..., min_length=3)
    reasoning: str = Field(..., min_length=1)
    root_cause: str = Field(...)


class VerifierLLMPayload(BaseModel):
    """Stage-3 UPCEV verification JSON Schema exclusively for Case-Level + CEV-Prompt."""

    proof_class: ProofClass
    evidence_quote: str = Field(..., min_length=3)
    reasoning: str = Field(..., min_length=1)
    root_cause: str = Field(...)
    verdict: VerdictLabel
    confidence: ConfidenceLevel


class CaseVerdict(BaseModel):
    """Outer verified verdict container with UPCEV proof class, fingerprint reuse, quote guard & telemetry."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    dataset_id: str = ""
    evidence_hash: str = ""
    alert_group_id: str
    granularity_mode: GranularityMode = "case_level"
    prompt_strategy: PromptStrategy = "cev_prompt"
    llm_verdict: VerdictLabel
    final_verdict: VerdictLabel
    proof_class: ProofClass | None = None
    confidence: ConfidenceLevel = "Medium"
    llm_confidence: ConfidenceLevel | None = None
    initial_quote_verified: bool | None = None
    repair_verdict: VerdictLabel | None = None
    repair_confidence: ConfidenceLevel | None = None
    evidence_quote: str = ""
    evidence_quote_verified: bool = False
    evidence_quote_note: str = ""
    downgraded_to_uncertain: bool = False
    technical_error: str | None = None
    uncertain_category: str | None = None
    reasoning: str = ""
    root_cause: str = ""
    response_fingerprint: str = ""
    reused_from_case_id: str | None = None
    capec_ids: list[str] = Field(default_factory=list)
    attack_techniques: list[AttackTechniqueRef] = Field(default_factory=list)
    validated_citations: list[RAGCitation] = Field(default_factory=list)
    has_live_exploitation_proof: bool = False
    model_name: str = ""
    latency_ms: float = 0.0
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ms: float = 0.0
    schema_retries: int = 0
    quote_repair_attempts: int = 0
    quote_repaired: bool = False
    confidence_calibrated: bool = False
    quote_evidentiary_role: QuoteEvidentiaryRole = "unverified"
    attempt_telemetry: list[dict[str, Any]] = Field(default_factory=list)


    @property
    def skipped_llm(self) -> bool:
        return self.model_name == "skip-llm" or self.uncertain_category == "skipped"

    @property
    def has_technical_error(self) -> bool:
        return not self.skipped_llm and bool(
            self.technical_error or self.uncertain_category == "technical_error"
            or self.evidence_quote_note.startswith("LLM structured output failed:")
        )

    @property
    def original_confidence(self) -> ConfidenceLevel | None:
        if self.skipped_llm:
            return None
        if self.llm_confidence is not None:
            return self.llm_confidence
        # Older reports only retained the final confidence.
        if (self.has_technical_error or self.downgraded_to_uncertain
                or self.llm_verdict != self.final_verdict or "confidence" not in self.model_fields_set):
            return None
        return self.confidence


class SsvcInputs(BaseModel):
    exploitation: SsvcExploitation = "None"
    automatable: SsvcAutomatable = "No"
    technical_impact: SsvcTechnicalImpact = "Partial"
    mission_wellbeing: SsvcMissionWellbeing = "Medium"


class CvssCalculationTrace(BaseModel):
    vector_source: Literal["SCANNER_CVSS", "CWE_ESTIMATED", "SEVERITY_FALLBACK"]
    base_vector: str
    env_vector: str
    env_override_reasons: list[str] = Field(default_factory=list)
    iss: float = 0.0
    base_impact: float = 0.0
    base_exploitability: float = 0.0
    miss: float = 0.0
    modified_impact: float = 0.0
    modified_exploitability: float = 0.0
    base_formula_summary: str = ""
    env_formula_summary: str = ""


class SsvcDecisionTrace(BaseModel):
    exploitation_reason: str = ""
    automatable_reason: str = ""
    technical_impact_reason: str = ""
    mission_reason: str = ""
    decision_rule: str = ""


class RiskAssessment(BaseModel):
    """Post-verification CVSS v3.1 Environmental (Temporal=1.0) & CISA SSVC v2.0."""

    case_id: str
    cvss_base_score: float = 0.0
    cvss_env_score: float = 0.0
    cvss_base_vector: str = ""
    cvss_env_vector: str = ""
    ssvc_inputs: SsvcInputs = Field(default_factory=SsvcInputs)
    ssvc_decision: FinalSsvcDecision = "Track"
    is_suppressed: bool = False
    priority_rank: int = 0
    cvss_trace: CvssCalculationTrace | None = None
    ssvc_trace: SsvcDecisionTrace | None = None


class RemediationLLMPayload(BaseModel):
    strategy: RemediationStrategy = "code_fix"
    summary: str = Field(default="", max_length=700)
    secure_code_or_config_snippet: str = Field(default="", max_length=1600)
    verification_steps: list[str] = Field(default_factory=list, max_length=4)
    capec_ids: list[str] = Field(default_factory=list, max_length=5)
    attack_techniques: list[AttackTechniqueRef] = Field(default_factory=list, max_length=4)
    draft_secrule_text: str | None = Field(default=None, max_length=900)
    target_crs_category: str | None = Field(default=None, max_length=120)
    cited_chunk_ids: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("summary", "secure_code_or_config_snippet", mode="before")
    @classmethod
    def _strip_text_fields(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("verification_steps", mode="before")
    @classmethod
    def _clean_verification_steps(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("verification_steps must be a list of strings")
        cleaned: list[str] = []
        for item in v:
            s = str(item or "").strip()
            if s:
                cleaned.append(s)
        return cleaned

    @model_validator(mode="after")
    def _reject_all_empty_remediation_content(self) -> RemediationLLMPayload:
        if (
            not self.summary
            and not self.secure_code_or_config_snippet
            and not self.verification_steps
        ):
            raise ValueError(
                "RemediationLLMPayload cannot have empty summary, secure_code_or_config_snippet, "
                "and verification_steps simultaneously."
            )
        return self

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Emit strict GBNF-enforced JSON Schema requiring non-empty summary, snippet, and verification_steps."""
        schema = super().model_json_schema(*args, **kwargs)
        props = schema.get("properties") or {}
        if "summary" in props:
            props["summary"]["minLength"] = 10
            props["summary"].pop("default", None)
        if "secure_code_or_config_snippet" in props:
            props["secure_code_or_config_snippet"]["minLength"] = 10
            props["secure_code_or_config_snippet"].pop("default", None)
        if "verification_steps" in props:
            props["verification_steps"]["minItems"] = 1
            props["verification_steps"].pop("default", None)
            items_schema = props["verification_steps"].get("items")
            if isinstance(items_schema, dict):
                items_schema["minLength"] = 5
        req = list(schema.get("required") or [])
        for must_have in (
            "strategy",
            "summary",
            "secure_code_or_config_snippet",
            "verification_steps",
            "capec_ids",
            "attack_techniques",
            "cited_chunk_ids",
        ):
            if must_have in props and must_have not in req:
                req.append(must_have)
        schema["required"] = req
        return schema


class WafDynamicTestResult(BaseModel):
    """Runtime verification result of a generated ModSecurity rule inside the isolated WAF sandbox."""

    tested: bool = False
    passed: bool = False
    attack_blocked: bool = False
    benign_allowed: bool = False
    attack_status: int = 0
    benign_status: int = 0
    sandbox_url: str = ""
    error: str | None = None


class WafValidationResult(BaseModel):
    applicable: bool = False
    syntax_valid: bool = False
    waf_static_status: WafStaticStatus = "NOT_APPLICABLE"
    waf_dynamic_status: WafDynamicStatus = "NOT_APPLICABLE"
    crs_fallback_status: CrsFallbackStatus = "NOT_NEEDED"
    deployment_status: WafDeploymentStatus = "NOT_DEPLOYED"
    allocated_rule_id: int | None = None
    validated_secrule_text: str | None = None
    fallback_crs_category: str | None = None
    validation_errors: list[str] = Field(default_factory=list)
    deployment_warning: str = ""
    dynamic_test: WafDynamicTestResult | None = None
    validator_limitation_note: str = (
        "Static validation via Python regex & SecRule checks does not replace "
        "runtime verification on libmodsecurity or Coraza WAF."
    )


class RemediationPlan(BaseModel):
    case_id: str
    strategy: RemediationStrategy = "code_fix"
    summary: str = ""
    secure_code_or_config_snippet: str = ""
    verification_steps: list[str] = Field(default_factory=list)
    capec_ids: list[str] = Field(default_factory=list)
    kb_mapped_capec_ids: list[str] = Field(default_factory=list)
    capec_source: CapecSource = "unverified"
    attack_techniques: list[AttackTechniqueRef] = Field(default_factory=list)
    waf_validation: WafValidationResult = Field(default_factory=WafValidationResult)
    validated_citations: list[RAGCitation] = Field(default_factory=list)
    generation_status: AdvisorGenerationStatus | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    recovered_via_repair: bool = False
    kb_retrieval_status: KbRetrievalStatus = "kb_grounded"
    raw_cited_count: int = 0
    content_completeness: ContentCompleteness = "summary_only"
    llm_raw_completeness: ContentCompleteness | None = None
    missing_content_fields: list[str] = Field(default_factory=list)
    retry_stop_reason: str | None = None
    attempt_telemetry: list[dict[str, Any]] = Field(default_factory=list)
    llm_calls: int = 1
    latency_ms: float = 0.0
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ms: float = 0.0


class VerifiedFinding(BaseModel):
    """Complete verified Case bundle combining Case, ReplayDiff, Verdict, Risk, and Remediation."""

    case: VerificationCase
    replay_diff: ReplayDiff | None = None
    verdict: CaseVerdict
    risk: RiskAssessment
    remediation: RemediationPlan | None = None


class ConfigEvalMetrics(BaseModel):
    """Evaluation metrics matching Equations (1.10)-(1.12) plus Coverage, Uncertain Rate & Decided-only F1."""

    config_name: str
    total_cases: int = 0
    gt_tp_count: int = 0
    gt_fp_count: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    frr: float | None = None
    tp_loss: float | None = None
    tpr: float | None = None
    precision: float | None = None
    f1: float | None = None
    uncertain_count: int = 0
    decided_count: int = 0
    coverage: float = 0.0
    uncertain_rate: float = 0.0
    decided_precision: float | None = None
    decided_recall: float | None = None
    decided_f1: float | None = None
    correct_decisions_count: int = 0
    correct_decisions_rate: float | None = None


class EvalReport(BaseModel):
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ground_truth_path: str = ""
    excluded_informational_count: int = 0
    excluded_informational_ids: list[str] = Field(default_factory=list)
    excluded_informational_gt_breakdown: dict[str, int] = Field(default_factory=dict)
    configs: list[ConfigEvalMetrics] = Field(default_factory=list)
    plot_path: str | None = None
    mixed_groups_csv_path: str | None = None


class CaseComparisonRow(BaseModel):
    """Per-case Ground Truth vs LLM Verdict vs Post-Check Final Verdict audit row."""

    case_id: str
    dataset_id: str = ""
    evidence_hash: str = ""
    rule_id: str = ""
    title: str = ""
    uri: str = ""
    ground_truth: str
    llm_verdict: str
    final_verdict: str
    post_check_changed: bool = False
    override_reason: str = ""
    llm_outcome: Literal["Đúng", "Sai", "Chờ duyệt"] = "Chờ duyệt"
    final_outcome: Literal["Đúng", "Sai", "Chờ duyệt"] = "Chờ duyệt"
    evidence_source: str = "unknown"
    original_http_status: int | None = None
    replay_http_status: int | None = None
    http_status_changed: bool | None = None
    confidence: str = ""
    llm_confidence: str | None = None
    final_confidence: str = ""
    quote_verified: bool = False
    quote_evidentiary_role: str = ""
    quote_is_status_only: bool = False
    high_confidence_llm_error: bool = False
    verified_quote_llm_error: bool = False
    reused_from_case_id: str = ""
    is_propagated_reuse_error: bool = False
    human_rationale: str = ""
    model_reasoning: str = ""
    review_note: str = ""
    reasoning_review: str = ""
    reasoning_flags: str = ""
    verifier_input_tokens: int = 0
    verifier_output_tokens: int = 0
    advisor_input_tokens: int = 0
    advisor_output_tokens: int = 0


class StageTimingSummary(BaseModel):
    """Per-stage wall-clock timing separated from cumulative LLM inference duration."""

    stage1_2_wall_sec: float = 0.0
    stage3_wall_sec: float = 0.0
    stage4_wall_sec: float = 0.0
    stage5_wall_sec: float = 0.0
    end_to_end_wall_sec: float = 0.0
    total_llm_duration_sec: float = 0.0
    current_session_llm_duration_sec: float = 0.0
    prior_checkpoint_llm_duration_sec: float = 0.0
    resumed_from_checkpoint: bool = False


class RunProvenance(BaseModel):
    """Immutable run versioning & reproducibility fingerprint (never overwrites prior runs)."""

    run_id: str = ""
    dataset_id: str = ""
    code_version: str = ""
    git_commit: str = ""
    config_sha256: str = ""
    input_sha256: str = ""
    evidence_sha256: str = ""
    asset_profile_sha256: str = ""
    prompt_sha256: str = ""
    advisor_prompt_sha256: str = ""
    kb_version: str = ""
    stage3_checkpoint_key: str = ""
    stage5_checkpoint_key: str = ""
    llm_model: str = ""
    embedding_model: str = ""
    think: bool = True
    temperature: float = 0.0
    seed: int | None = None
    num_ctx: int = 6144
    started_at: str = ""
    completed_at: str = ""
    resumed_from_checkpoint: bool = False


class TelemetrySummary(BaseModel):
    """Aggregated runtime, token, reuse, evidence_quote, advisor grounding, and WAF telemetry."""

    total_llm_calls: int = 0
    total_prompt_eval_count: int = 0
    total_eval_count: int = 0
    total_duration_ms: float = 0.0
    evidence_quote_pass_count: int = 0
    evidence_quote_total_checked: int = 0
    evidence_quote_pass_rate: float = 0.0
    downgraded_to_uncertain_count: int = 0
    independent_inference_count: int = 0
    fingerprint_reused_count: int = 0
    waf_applicable_count: int = 0
    waf_passed_count: int = 0
    waf_pass_rate: float = 0.0
    waf_dynamic_tested_count: int = 0
    waf_dynamic_passed_count: int = 0
    schema_retry_count: int = 0
    # Separated LLM raw verdict vs Post-Check final verdict & decision coverage
    llm_tp_count: int = 0
    llm_fp_count: int = 0
    llm_uncertain_count: int = 0
    post_check_override_count: int = 0
    post_check_override_rate: float = 0.0
    technical_error_count: int = 0
    skipped_llm_count: int = 0
    evidence_discrepancy_count: int = 0
    coverage: float = 0.0
    uncertain_rate: float = 0.0
    # Stage-5 Advisor grounding & fallback observability
    advisor_total_count: int = 0
    advisor_capec_present_count: int = 0
    advisor_rag_citations_present_count: int = 0
    advisor_full_grounding_count: int = 0
    advisor_capec_coverage: float = 0.0
    advisor_rag_coverage: float = 0.0
    advisor_status_breakdown: dict[str, int] = Field(default_factory=dict)
    # Auditability & methodology transparency counters
    unique_evidence_hash_count: int = 0
    truncated_raw_response_count: int = 0
    reuse_cross_title_count: int = 0
    cvss_vector_source_breakdown: dict[str, int] = Field(default_factory=dict)
    rag_total_citations_count: int = 0
    rag_raw_citations_count: int = 0
    rag_citation_validity_rate: float | None = None
    rag_cwe_aligned_cases: int = 0
    rag_cwe_mismatch_cases: int = 0
    kb_retrieval_status_breakdown: dict[str, int] = Field(default_factory=dict)
    rag_relevance_status: str = "UNVERIFIED_PENDING_HUMAN_REVIEW"
    rag_faithfulness_status: str = "UNVERIFIED_PENDING_HUMAN_REVIEW"
    promoted_info_with_cwe_count: int = 0
    quote_repaired_count: int = 0
    confidence_calibrated_count: int = 0
    evidence_quote_status_only_count: int = 0
    advisor_complete_content_count: int = 0
    advisor_partial_content_count: int = 0
    advisor_summary_only_count: int = 0
    advisor_empty_content_count: int = 0
    advisor_content_completeness_breakdown: dict[str, int] = Field(default_factory=dict)
    advisor_kb_graph_capec_count: int = 0
    advisor_capec_source_breakdown: dict[str, int] = Field(default_factory=dict)


class RunSummary(BaseModel):
    project_id: str = ""
    project_revision: int = 0
    report_id: str
    run_id: str = ""
    dataset_id: str = ""
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    target_base_url: str
    asset_name: str
    granularity_mode: GranularityMode = "case_level"
    prompt_strategy: PromptStrategy = "cev_prompt"
    llm_model: str = "qwen3:8b"
    scan_sources: list[SourceTool] = Field(default_factory=list)
    raw_alert_count: int = 0
    raw_case_count: int = 0
    dropped_out_of_scope_count: int = 0
    dropped_excluded_path_count: int = 0
    informational_observations_count: int = 0
    promoted_info_with_cwe_count: int = 0
    total_verified_cases: int = 0
    tp_count: int = 0
    fp_count: int = 0
    uncertain_count: int = 0
    ssvc_distribution: dict[str, int] = Field(default_factory=dict)
    owasp_distribution: dict[str, int] = Field(default_factory=dict)
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)
    duration_sec: float = 0.0
    run_status: RunStatus = "COMPLETED"
    run_status_warnings: list[str] = Field(default_factory=list)
    timing: StageTimingSummary | None = None
    provenance: RunProvenance | None = None


class WebVAReport(BaseModel):
    """Top-level report artifact serialized to results.json, report.md, and report.html."""

    summary: RunSummary
    verified_tp_findings: list[VerifiedFinding] = Field(default_factory=list)
    uncertain_findings: list[VerifiedFinding] = Field(default_factory=list)
    suppressed_fp_findings: list[VerifiedFinding] = Field(default_factory=list)
    informational_observations: list[VerificationCase] = Field(default_factory=list)
