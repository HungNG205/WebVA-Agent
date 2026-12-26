"""Two-tier WebVAReport assembler with Secret Redaction, Telemetry aggregation, and XSS-safe HTML export."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from jinja2 import Environment, FileSystemLoader

from .. import __version__
from ..config import AssetProfile, WebVAConfig
from ..redaction import (
    mask_secret_value as _mask_secret_value,
    redact_case_in_place as _redact_case_for_export,
    redact_headers_dict,
    redact_secrets,
)
from ..schemas import (
    CaseVerdict,
    ContentCompleteness,
    GranularityMode,
    PromptStrategy,
    RemediationPlan,
    ReplayDiff,
    RiskAssessment,
    RunProvenance,
    RunStatus,
    RunSummary,
    StageTimingSummary,
    TelemetrySummary,
    VerificationCase,
    VerifiedFinding,
    WebVAReport,
)
from ..verification.llm_verifier import classify_quote_evidentiary_role

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _redact_report_copy(report: WebVAReport) -> WebVAReport:
    """Create a redacted deep copy for safe JSON/Markdown/HTML export (never mutating in-memory model)."""
    copy = report.model_copy(deep=True)
    for bucket in (
        copy.verified_tp_findings,
        copy.uncertain_findings,
        copy.suppressed_fp_findings,
    ):
        for item in bucket:
            _redact_case_for_export(item.case)
            if item.verdict.technical_error:
                item.verdict.technical_error = redact_secrets(item.verdict.technical_error)
            item.verdict.evidence_quote = redact_secrets(item.verdict.evidence_quote)
            item.verdict.evidence_quote_note = redact_secrets(item.verdict.evidence_quote_note)
            item.verdict.reasoning = redact_secrets(item.verdict.reasoning)
            item.verdict.root_cause = redact_secrets(item.verdict.root_cause)
            if item.replay_diff is not None:
                rd = item.replay_diff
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
            if item.remediation is not None:
                rem = item.remediation
                rem.summary = redact_secrets(rem.summary)
                rem.secure_code_or_config_snippet = redact_secrets(rem.secure_code_or_config_snippet)
                rem.verification_steps = [redact_secrets(st) for st in rem.verification_steps]
                if rem.fallback_reason:
                    rem.fallback_reason = redact_secrets(rem.fallback_reason)
    for obs in copy.informational_observations:
        _redact_case_for_export(obs)
    return copy


def _get_git_short_commit() -> str:
    """Return short git commit hash when running inside a git repository, else empty string."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def compute_files_sha256(paths: Sequence[str | Path]) -> str:
    """Compute a deterministic SHA-256 fingerprint across one or more scan input files."""
    h = hashlib.sha256()
    for p_raw in sorted(str(Path(p)) for p in paths):
        p = Path(p_raw)
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
            h.update(b"\x00")
    return h.hexdigest()


def compute_config_sha256(config: WebVAConfig) -> str:
    """Compute SHA-256 of WebVAConfig excluding runtime auth headers/cookies."""
    data = config.model_dump()
    if isinstance(data.get("target"), dict):
        data["target"]["auth_headers"] = {}
        data["target"]["cookies"] = {}
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def generate_run_id(dataset_id: str, config_slug: str, started_at: str | None = None) -> str:
    """Generate an immutable, collision-resistant run_id per execution."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    ds = re.sub(r"[^a-zA-Z0-9_-]+", "_", (dataset_id or "dataset").strip()).strip("_") or "dataset"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (config_slug or "run").strip()).strip("_") or "run"
    salt = hashlib.sha256(f"{ds}|{slug}|{started_at or ts}|{datetime.now(timezone.utc).isoformat()}".encode("utf-8")).hexdigest()[:6]
    return f"RUN-{ds}-{slug}-{ts}-{salt}"


def compute_kb_version(index_dir: str | Path | None) -> str:
    """Compute a deterministic version tag for the local Hybrid RAG knowledge base."""
    if not index_dir:
        return ""
    db = Path(index_dir) / "kb_metadata.sqlite"
    if not db.is_file():
        return ""
    import sqlite3

    try:
        uri = f"{db.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as con:
            rows = con.execute("SELECT key, value FROM kb_meta ORDER BY key ASC").fetchall()
        blob = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        total = dict(rows).get("total_chunks", "?")
        return f"kb-{total}ch-{hashlib.sha256(blob).hexdigest()[:10]}"
    except Exception:
        return ""


def build_run_provenance(
    *,
    run_id: str,
    dataset_id: str,
    config: WebVAConfig,
    input_paths: Sequence[str | Path],
    prompt_sha256: str,
    started_at: str,
    completed_at: str | None = None,
    resumed_from_checkpoint: bool = False,
    advisor_prompt_sha256: str = "",
    kb_version: str = "",
    evidence_sha256: str = "",
    asset_profile_sha256: str = "",
    stage3_checkpoint_key: str = "",
    stage5_checkpoint_key: str = "",
) -> RunProvenance:
    """Construct immutable RunProvenance capturing code, config, evidence, prompt, KB, model, and checkpoint digests."""
    resolved_adv_sha = advisor_prompt_sha256
    if not resolved_adv_sha:
        from ..remediation.advisor import get_advisor_prompt_fingerprint

        resolved_adv_sha = get_advisor_prompt_fingerprint()
    resolved_asset_sha = asset_profile_sha256
    if not resolved_asset_sha:
        from ..checkpointing import compute_asset_profile_sha256

        resolved_asset_sha = compute_asset_profile_sha256(config.asset_profile)
    return RunProvenance(
        run_id=run_id,
        dataset_id=dataset_id,
        code_version=__version__,
        git_commit=_get_git_short_commit(),
        config_sha256=compute_config_sha256(config),
        input_sha256=compute_files_sha256(input_paths),
        evidence_sha256=evidence_sha256,
        asset_profile_sha256=resolved_asset_sha,
        prompt_sha256=prompt_sha256,
        advisor_prompt_sha256=resolved_adv_sha,
        kb_version=kb_version,
        stage3_checkpoint_key=stage3_checkpoint_key,
        stage5_checkpoint_key=stage5_checkpoint_key,
        llm_model=config.ollama.model,
        embedding_model=config.ollama.embedding_model,
        think=bool(config.ollama.think),
        temperature=float(config.ollama.temperature),
        seed=config.ollama.seed,
        num_ctx=int(config.ollama.num_ctx),
        started_at=started_at,
        completed_at=completed_at or datetime.now(timezone.utc).isoformat(),
        resumed_from_checkpoint=resumed_from_checkpoint,
    )


def _classify_plan_completeness(r: RemediationPlan) -> ContentCompleteness:
    """Derive 4-level completeness (`complete`, `partial_content`, `summary_only`, `empty`) uniformly across new & historical plans."""
    has_sum = bool((r.summary or "").strip())
    has_snip = bool((r.secure_code_or_config_snippet or "").strip())
    has_steps = any(bool(str(s or "").strip()) for s in (r.verification_steps or []))
    if has_sum and has_snip and has_steps:
        return "complete"
    if not has_sum and not has_snip and not has_steps:
        return "empty"
    if has_sum and not has_snip and not has_steps:
        return "summary_only"
    return "partial_content"


def _infer_plan_generation_status(r: RemediationPlan) -> str:
    """Return explicit generation_status or infer safely for legacy reports lacking the field."""
    if r.generation_status:
        return r.generation_status
    if r.fallback_used or r.eval_count == 0:
        return "fallback_used"
    if not r.capec_ids and not r.validated_citations:
        return "partial_missing_fields"
    if r.llm_calls > 1:
        return "succeeded_after_retry"
    return "succeeded_first_try"


def _compute_telemetry(
    findings: list[VerifiedFinding],
) -> TelemetrySummary:
    total_calls = 0
    prompt_tok = 0
    eval_tok = 0
    dur_ms = 0.0
    ev_pass = 0
    ev_checked = 0
    downgraded = 0
    fp_reused = 0
    waf_app = 0
    waf_pass = 0
    waf_dyn_tested = 0
    waf_dyn_passed = 0
    retries = 0
    llm_tp = 0
    llm_fp = 0
    llm_unc = 0
    final_decided = 0
    final_unc = 0
    post_check_overrides = 0
    tech_errors = 0
    ev_discrepancies = 0
    adv_total = 0
    adv_capec = 0
    adv_rag = 0
    adv_full = 0
    adv_status_counts: Counter[str] = Counter()
    cvss_source_counts: Counter[str] = Counter()
    ev_hashes: set[str] = set()
    truncated_cnt = 0
    reuse_cross_title = 0
    rag_total_cites = 0
    rag_raw_cites = 0
    rag_cwe_aligned = 0
    rag_cwe_mismatch = 0
    kb_status_counts: Counter[str] = Counter()
    promoted_info_cnt = 0
    quote_repaired_cnt = 0
    conf_calibrated_cnt = 0
    quote_status_only_cnt = 0
    adv_complete_content = 0
    adv_partial_content = 0
    adv_summary_only = 0
    adv_empty_content = 0
    comp_counts: Counter[str] = Counter()
    adv_kb_graph_capec = 0
    capec_source_counts: Counter[str] = Counter()
    title_by_cid = {it.case.case_id: it.case.title for it in findings}

    for item in findings:
        v = item.verdict
        if item.case.promoted_from_zap_info or (item.case.raw_severity == "Info" and len(item.case.cwe_ids) > 0):
            promoted_info_cnt += 1
        if v.quote_repaired:
            quote_repaired_cnt += 1
        if v.confidence_calibrated:
            conf_calibrated_cnt += 1
        if item.case.evidence_hash:
            ev_hashes.add(item.case.evidence_hash)
        if item.case.raw_response_truncated:
            truncated_cnt += 1
        if item.risk.cvss_trace and item.risk.cvss_trace.vector_source:
            cvss_source_counts[item.risk.cvss_trace.vector_source] += 1
        if v.llm_verdict == "TP":
            llm_tp += 1
        elif v.llm_verdict == "FP":
            llm_fp += 1
        else:
            llm_unc += 1

        if v.final_verdict == "Uncertain":
            final_unc += 1
        else:
            final_decided += 1

        if v.llm_verdict != v.final_verdict:
            post_check_overrides += 1
        if v.has_technical_error:
            tech_errors += 1
        if item.replay_diff is not None and item.replay_diff.evidence_source == "live_replay":
            atk = item.replay_diff.attack_snapshot
            m_orig = re.match(r"HTTP/\d+(?:\.\d+)?[ \t]+([1-5]\d\d)\b", (item.case.raw_response or "").lstrip())
            if m_orig and not atk.error and 100 <= atk.status_code <= 599 and int(m_orig.group(1)) != atk.status_code:
                ev_discrepancies += 1

        if v.reused_from_case_id is not None:
            fp_reused += 1
            src_title = title_by_cid.get(v.reused_from_case_id)
            if src_title is not None and src_title != item.case.title:
                reuse_cross_title += 1
        elif v.model_name and not v.skipped_llm:
            # Repair starts another structured request, distinct from its schema retries.
            total_calls += len(v.attempt_telemetry) or (
                1 + max(0, v.schema_retries) + max(0, v.quote_repair_attempts)
            )
            prompt_tok += v.prompt_eval_count
            eval_tok += v.eval_count
            dur_ms += v.total_duration_ms or v.latency_ms
            retries += v.schema_retries

        if v.model_name and not v.skipped_llm:
            ev_checked += 1
            if v.evidence_quote_verified:
                ev_pass += 1
                q_role = classify_quote_evidentiary_role(
                    evidence_quote=v.evidence_quote,
                    evidence_quote_verified=v.evidence_quote_verified,
                    proof_class=v.proof_class,
                )
                if q_role == "generic_status_only":
                    quote_status_only_cnt += 1
        if v.downgraded_to_uncertain:
            downgraded += 1

        if item.remediation is not None:
            r = item.remediation
            adv_total += 1
            has_capec = bool(r.capec_ids)
            has_kb_graph_capec = bool(getattr(r, "kb_mapped_capec_ids", None))
            has_rag = bool(r.validated_citations)
            if has_capec:
                adv_capec += 1
            if has_kb_graph_capec and not has_capec:
                adv_kb_graph_capec += 1
            eff_capec_src = (
                "llm_cited"
                if has_capec
                else ("kb_graph_mapped" if has_kb_graph_capec else str(getattr(r, "capec_source", "unverified") or "unverified"))
            )
            capec_source_counts[eff_capec_src] += 1
            if has_rag:
                adv_rag += 1
            if has_capec and has_rag:
                adv_full += 1
            adv_status_counts[_infer_plan_generation_status(r)] += 1
            if not r.fallback_used:
                comp_cls = _classify_plan_completeness(r)
                comp_counts[comp_cls] += 1
                if comp_cls == "complete":
                    adv_complete_content += 1
                elif comp_cls == "partial_content":
                    adv_partial_content += 1
                elif comp_cls == "summary_only":
                    adv_summary_only += 1
                else:
                    adv_empty_content += 1
            else:
                comp_counts["fallback"] += 1
            rag_total_cites += len(r.validated_citations)
            rag_raw_cites += max(int(getattr(r, "raw_cited_count", 0) or 0), len(r.validated_citations))
            kb_status_counts[str(getattr(r, "kb_retrieval_status", "kb_grounded") or "kb_grounded")] += 1
            cited_cwes = {
                c.chunk_id.split("::")[1].upper()
                for c in r.validated_citations
                if c.source_kb == "CWE" and "::" in c.chunk_id
            }
            if cited_cwes and item.case.primary_cwe:
                if item.case.primary_cwe.upper() in cited_cwes:
                    rag_cwe_aligned += 1
                else:
                    rag_cwe_mismatch += 1

            total_calls += len(r.attempt_telemetry) or max(0, int(r.llm_calls))
            prompt_tok += r.prompt_eval_count
            eval_tok += r.eval_count
            dur_ms += r.total_duration_ms or r.latency_ms
            if r.waf_validation.applicable:
                waf_app += 1
                validation = r.waf_validation
                if (validation.waf_static_status == "PASSED" or
                        ("waf_static_status" not in validation.model_fields_set and validation.syntax_valid)):
                    waf_pass += 1
                dt = r.waf_validation.dynamic_test
                if dt is not None and dt.tested:
                    waf_dyn_tested += 1
                    if dt.passed:
                        waf_dyn_passed += 1

    total_n = len(findings)
    skipped_cnt = sum(i.verdict.skipped_llm for i in findings)
    return TelemetrySummary(
        total_llm_calls=total_calls,
        total_prompt_eval_count=prompt_tok,
        total_eval_count=eval_tok,
        total_duration_ms=round(dur_ms, 2),
        evidence_quote_pass_count=ev_pass,
        evidence_quote_total_checked=ev_checked,
        evidence_quote_pass_rate=round(ev_pass / ev_checked, 4) if ev_checked > 0 else 0.0,
        downgraded_to_uncertain_count=downgraded,
        independent_inference_count=max(0, total_n - fp_reused - skipped_cnt),
        fingerprint_reused_count=fp_reused,
        waf_applicable_count=waf_app,
        waf_passed_count=waf_pass,
        waf_pass_rate=round(waf_pass / waf_app, 4) if waf_app > 0 else 0.0,
        waf_dynamic_tested_count=waf_dyn_tested,
        waf_dynamic_passed_count=waf_dyn_passed,
        schema_retry_count=retries,
        llm_tp_count=llm_tp,
        llm_fp_count=llm_fp,
        llm_uncertain_count=llm_unc,
        post_check_override_count=post_check_overrides,
        post_check_override_rate=round(post_check_overrides / total_n, 4) if total_n > 0 else 0.0,
        technical_error_count=tech_errors,
        skipped_llm_count=skipped_cnt,
        evidence_discrepancy_count=ev_discrepancies,
        coverage=round(final_decided / total_n, 4) if total_n > 0 else 0.0,
        uncertain_rate=round(final_unc / total_n, 4) if total_n > 0 else 0.0,
        advisor_total_count=adv_total,
        advisor_capec_present_count=adv_capec,
        advisor_rag_citations_present_count=adv_rag,
        advisor_full_grounding_count=adv_full,
        advisor_capec_coverage=round(adv_capec / adv_total, 4) if adv_total > 0 else 0.0,
        advisor_rag_coverage=round(adv_rag / adv_total, 4) if adv_total > 0 else 0.0,
        advisor_status_breakdown=dict(sorted(adv_status_counts.items())),
        unique_evidence_hash_count=len(ev_hashes),
        truncated_raw_response_count=truncated_cnt,
        reuse_cross_title_count=reuse_cross_title,
        cvss_vector_source_breakdown=dict(sorted(cvss_source_counts.items())),
        rag_total_citations_count=rag_total_cites,
        rag_raw_citations_count=rag_raw_cites,
        rag_citation_validity_rate=round(rag_total_cites / rag_raw_cites, 4) if rag_raw_cites > 0 else None,
        rag_cwe_aligned_cases=rag_cwe_aligned,
        rag_cwe_mismatch_cases=rag_cwe_mismatch,
        kb_retrieval_status_breakdown=dict(sorted(kb_status_counts.items())),
        rag_relevance_status="UNVERIFIED_PENDING_HUMAN_REVIEW",
        rag_faithfulness_status="UNVERIFIED_PENDING_HUMAN_REVIEW",
        promoted_info_with_cwe_count=promoted_info_cnt,
        quote_repaired_count=quote_repaired_cnt,
        confidence_calibrated_count=conf_calibrated_cnt,
        evidence_quote_status_only_count=quote_status_only_cnt,
        advisor_complete_content_count=adv_complete_content,
        advisor_partial_content_count=adv_partial_content,
        advisor_summary_only_count=adv_summary_only,
        advisor_empty_content_count=adv_empty_content,
        advisor_content_completeness_breakdown=dict(sorted(comp_counts.items())),
        advisor_kb_graph_capec_count=adv_kb_graph_capec,
        advisor_capec_source_breakdown=dict(sorted(capec_source_counts.items())),
    )


def _compute_run_status(
    *,
    raw_case_count: int,
    total_verified_cases: int,
    telemetry: TelemetrySummary,
    findings: list[VerifiedFinding],
) -> tuple[RunStatus, list[str]]:
    """Compute overall run completion health (COMPLETED / COMPLETED_WITH_WARNINGS / FAILED)."""
    warnings: list[str] = []
    if total_verified_cases == 0 and raw_case_count > 0:
        return "FAILED", [f"0/{raw_case_count} case được thẩm định (toàn bộ bị loại hoặc lỗi)."]

    missing_replay = sum(1 for item in findings if item.replay_diff is None)
    replay_errors = sum(
        1
        for item in findings
        if item.replay_diff is not None
        and any(
            snap.error or not snap.status_code
            for snap in (item.replay_diff.attack_snapshot, item.replay_diff.baseline_snapshot)
        )
    )
    auth_blocked = sum(
        1 for item in findings if item.replay_diff is not None and item.replay_diff.auth_gate_blocked
    )
    if missing_replay:
        warnings.append(f"{missing_replay} case thiếu dữ liệu HTTP Replay.")
    if replay_errors:
        warnings.append(f"{replay_errors} case gặp lỗi mạng hoặc thiếu mã HTTP khi Replay.")
    if auth_blocked:
        warnings.append(f"{auth_blocked} case gặp cổng chặn xác thực (auth_gate_blocked).")
    if telemetry.post_check_override_count > 0:
        warnings.append(
            f"{telemetry.post_check_override_count} case bị hậu kiểm chuyển trạng thái so với phán quyết LLM ban đầu."
        )
    if telemetry.technical_error_count > 0:
        warnings.append(
            f"{telemetry.technical_error_count} case gặp lỗi kỹ thuật ở Pha 3 (tách riêng khỏi Uncertain chuyên môn)."
        )
    if telemetry.skipped_llm_count > 0:
        warnings.append(
            f"{telemetry.skipped_llm_count} case chủ động bỏ qua suy luận LLM (--skip-llm), không phải lỗi kỹ thuật."
        )
    if telemetry.evidence_discrepancy_count > 0:
        warnings.append(
            f"{telemetry.evidence_discrepancy_count} case có sai lệch mã HTTP giữa bản ghi quét gốc và Replay trực tiếp."
        )

    fb_cnt = telemetry.advisor_status_breakdown.get("fallback_used", 0)
    err_cnt = telemetry.advisor_status_breakdown.get("error_confirmed", 0)
    partial_cnt = telemetry.advisor_status_breakdown.get("partial_missing_fields", 0)
    if err_cnt:
        warnings.append(f"Pha 5 Advisor có {err_cnt} case gặp lỗi kết nối/timeout xác nhận (dùng dự phòng).")
    if fb_cnt:
        warnings.append(f"Pha 5 Advisor có {fb_cnt} case sử dụng kết quả dự phòng.")
    if partial_cnt:
        warnings.append(f"Pha 5 Advisor có {partial_cnt} case thiếu nội dung, CAPEC hiển thị hoặc trích dẫn RAG.")
    if telemetry.advisor_empty_content_count > 0:
        warnings.append(f"Pha 5 Advisor có {telemetry.advisor_empty_content_count} case trống cả 3 trường nội dung khuyến nghị.")
    if telemetry.advisor_summary_only_count > 0 or telemetry.advisor_partial_content_count > 0:
        inc_cnt = telemetry.advisor_summary_only_count + telemetry.advisor_partial_content_count
        warnings.append(
            f"Pha 5 Advisor có {inc_cnt} case chưa đủ trọn 3 phần nội dung "
            f"(summary_only={telemetry.advisor_summary_only_count}, partial={telemetry.advisor_partial_content_count})."
        )
    if telemetry.waf_applicable_count > telemetry.waf_passed_count:
        crs_cnt = telemetry.waf_applicable_count - telemetry.waf_passed_count
        warnings.append(f"WAF tĩnh: {crs_cnt}/{telemetry.waf_applicable_count} luật chuyển sang dự phòng OWASP CRS.")
    if telemetry.waf_dynamic_tested_count > telemetry.waf_dynamic_passed_count:
        dyn_fail = telemetry.waf_dynamic_tested_count - telemetry.waf_dynamic_passed_count
        warnings.append(f"WAF động: {dyn_fail}/{telemetry.waf_dynamic_tested_count} luật chưa đạt kiểm định sandbox.")
    if telemetry.rag_cwe_mismatch_cases > 0:
        warnings.append(f"RAG: {telemetry.rag_cwe_mismatch_cases} case có trích dẫn CWE khác CWE chính cần kiểm toán liên quan.")
    if telemetry.reuse_cross_title_count > 0:
        warnings.append(f"Fingerprint Reuse: {telemetry.reuse_cross_title_count} case tái sử dụng từ cảnh báo khác tiêu đề.")

    if warnings:
        return "COMPLETED_WITH_WARNINGS", warnings
    return "COMPLETED", []


def infer_report_diagnostics(report: WebVAReport) -> dict[str, Any]:
    """Derive unified telemetry & run-status diagnostics safely for both legacy and new reports."""
    all_items = (
        list(report.verified_tp_findings)
        + list(report.uncertain_findings)
        + list(report.suppressed_fp_findings)
    )
    computed_tel = _compute_telemetry(all_items)
    status, warnings = _compute_run_status(
        raw_case_count=report.summary.raw_case_count,
        total_verified_cases=report.summary.total_verified_cases,
        telemetry=computed_tel,
        findings=all_items,
    )
    return {
        "telemetry": computed_tel,
        "run_status": report.summary.run_status if report.summary.provenance else status,
        "run_status_warnings": (
            report.summary.run_status_warnings if report.summary.provenance else warnings
        ),
    }


def assemble_report(
    *,
    report_id: str,
    target_base_url: str,
    asset_profile: AssetProfile,
    granularity_mode: GranularityMode,
    prompt_strategy: PromptStrategy,
    llm_model: str,
    scan_sources: list[str],
    raw_alert_count: int,
    raw_case_count: int,
    dropped_out_of_scope_count: int,
    dropped_excluded_path_count: int,
    cases: list[VerificationCase],
    replay_diffs: dict[str, ReplayDiff],
    verdicts: dict[str, CaseVerdict],
    risks: dict[str, RiskAssessment],
    remediations: dict[str, RemediationPlan | None],
    duration_sec: float,
    informational_observations: list[VerificationCase] | None = None,
    run_id: str = "",
    dataset_id: str = "",
    project_id: str = "",
    project_revision: int = 0,
    timing: StageTimingSummary | None = None,
    provenance: RunProvenance | None = None,
) -> WebVAReport:
    """Assemble verified cases into two-tier WebVAReport with Telemetry & SARIF Informational Observations."""
    verified_tp: list[VerifiedFinding] = []
    uncertain: list[VerifiedFinding] = []
    suppressed_fp: list[VerifiedFinding] = []
    all_bundles: list[VerifiedFinding] = []

    ssvc_counter: Counter[str] = Counter()
    owasp_counter: Counter[str] = Counter()

    ordered_cases = sorted(
        cases,
        key=lambda c: (
            risks[c.case_id].priority_rank if c.case_id in risks else 999999,
            c.case_id,
        ),
    )

    for case in ordered_cases:
        verdict = verdicts[case.case_id].model_copy(deep=True)
        risk = risks[case.case_id]
        diff = replay_diffs.get(case.case_id)
        rem = None if risk.is_suppressed else remediations.get(case.case_id)

        # Sync Stage-5 Hybrid RAG citations & CAPEC/ATT&CK onto verdict for unified reporting
        if rem is not None:
            if not verdict.capec_ids and rem.capec_ids:
                verdict.capec_ids = list(rem.capec_ids)
            if not verdict.attack_techniques and rem.attack_techniques:
                verdict.attack_techniques = list(rem.attack_techniques)
            if not verdict.validated_citations and rem.validated_citations:
                verdict.validated_citations = list(rem.validated_citations)

        bundle = VerifiedFinding(
            case=case,
            replay_diff=diff,
            verdict=verdict,
            risk=risk,
            remediation=rem,
        )
        all_bundles.append(bundle)
        ssvc_counter[risk.ssvc_decision] += 1
        if not risk.is_suppressed:
            owasp_counter[case.owasp_category or "Unmapped"] += 1

        if verdict.final_verdict == "TP":
            verified_tp.append(bundle)
        elif verdict.final_verdict == "FP":
            suppressed_fp.append(bundle)
        else:
            uncertain.append(bundle)

    info_obs = list(informational_observations or [])
    telemetry = _compute_telemetry(all_bundles)
    resolved_dataset_id = (
        dataset_id
        or (ordered_cases[0].dataset_id if ordered_cases and ordered_cases[0].dataset_id else "")
        or (info_obs[0].dataset_id if info_obs and info_obs[0].dataset_id else "")
        or (provenance.dataset_id if provenance else "")
    )
    resolved_run_id = run_id or (provenance.run_id if provenance and provenance.run_id else "") or report_id
    run_status, run_warnings = _compute_run_status(
        raw_case_count=raw_case_count,
        total_verified_cases=len(ordered_cases),
        telemetry=telemetry,
        findings=all_bundles,
    )
    resolved_timing = timing
    if resolved_timing is not None and resolved_timing.total_llm_duration_sec <= 0.0 and telemetry.total_duration_ms > 0.0:
        resolved_timing = resolved_timing.model_copy(
            update={"total_llm_duration_sec": round(telemetry.total_duration_ms / 1000.0, 3)}
        )
    summary = RunSummary(
        project_id=project_id,
        project_revision=project_revision,
        report_id=report_id,
        run_id=resolved_run_id,
        dataset_id=resolved_dataset_id,
        target_base_url=target_base_url,
        asset_name=asset_profile.asset_name,
        granularity_mode=granularity_mode,
        prompt_strategy=prompt_strategy,
        llm_model=llm_model,
        scan_sources=scan_sources,
        raw_alert_count=raw_alert_count,
        raw_case_count=raw_case_count,
        dropped_out_of_scope_count=dropped_out_of_scope_count,
        dropped_excluded_path_count=dropped_excluded_path_count,
        informational_observations_count=len(info_obs),
        promoted_info_with_cwe_count=telemetry.promoted_info_with_cwe_count,
        total_verified_cases=len(ordered_cases),
        tp_count=len(verified_tp),
        fp_count=len(suppressed_fp),
        uncertain_count=len(uncertain),
        ssvc_distribution=dict(ssvc_counter),
        owasp_distribution=dict(owasp_counter),
        telemetry=telemetry,
        duration_sec=round(duration_sec, 3),
        run_status=run_status,
        run_status_warnings=run_warnings,
        timing=resolved_timing,
        provenance=provenance,
    )
    return WebVAReport(
        summary=summary,
        verified_tp_findings=verified_tp,
        uncertain_findings=uncertain,
        suppressed_fp_findings=suppressed_fp,
        informational_observations=info_obs,
    )


def export_report_bundle(report: WebVAReport, output_dir: str | Path) -> dict[str, Path]:
    """Export results.json, secret-redacted report.md, and XSS-safe secret-redacted report.html."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "results.json"
    md_path = out / "report.md"
    html_path = out / "report.html"

    safe_report = _redact_report_copy(report)
    json_path.write_text(safe_report.model_dump_json(indent=2), encoding="utf-8")

    md_env = Environment(loader=FileSystemLoader(str(_TEMPLATES_DIR)), autoescape=False)
    md_rendered = redact_secrets(md_env.get_template("report.md.j2").render(report=safe_report))
    md_path.write_text(md_rendered, encoding="utf-8")

    # Mandatory autoescape=True for HTML + secret redaction pass!
    html_env = Environment(loader=FileSystemLoader(str(_TEMPLATES_DIR)), autoescape=True)
    html_rendered = redact_secrets(html_env.get_template("report.html.j2").render(report=safe_report))
    html_path.write_text(html_rendered, encoding="utf-8")

    return {"json": json_path, "md": md_path, "html": html_path}
