"""Post-run QA only. No inference calls, HTTP bodies, credentials or label overrides."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from ..schemas import CaseVerdict, VerificationCase


def body_state(case: VerificationCase | None) -> str:
    if case is None:
        return "unknown"
    if case.raw_response_truncated:
        return "truncated"
    if case.method.upper() == "HEAD":
        return "not_applicable"
    if case.original_response_body_bytes is not None:
        return "present" if case.original_response_body_bytes > 0 else "absent"
    if case.original_response_body_length or case.stored_response_body_chars:
        return "present"
    return "unknown"


def source_state(v, index):
    if v.skipped_llm:
        return "skipped"
    if not v.reused_from_case_id:
        return "independent"
    seen = {v.case_id}
    parent = v.reused_from_case_id
    while parent:
        if parent in seen:
            return "cycle"
        seen.add(parent)
        origin = index.get(parent)
        if origin is None:
            return "missing_source"
        if origin.dataset_id and v.dataset_id and origin.dataset_id != v.dataset_id:
            return "different_dataset"
        if origin.skipped_llm or origin.has_technical_error:
            return "invalid_source"
        parent = origin.reused_from_case_id
    return "linked"


def quality_record(v: CaseVerdict, index, *, gt, case=None, dataset="", run_id="",
                   http_changed=None, role=None, group=""):
    """Record observed signals separately from the human assessment of causation."""
    if case and (case.case_id != v.case_id or
                 (case.evidence_hash and v.evidence_hash and case.evidence_hash != v.evidence_hash)):
        raise ValueError("Case and verdict evidence do not match")
    if len({s for s in (dataset, v.dataset_id, case.dataset_id if case else "") if s}) > 1:
        raise ValueError("Dataset mismatch")
    body = body_state(case)
    source = source_state(v, index)
    attempts = v.attempt_telemetry if source == "independent" else []
    reasons = []
    if v.confidence_calibrated:
        if http_changed:
            reasons.append("status_changed")
        if body == "truncated":
            reasons.append("truncated")
        if v.quote_repaired:
            reasons.append("quote_repaired")
        if not reasons:
            reasons.append("unknown")
    def count(key):
        return sum(bool(t[key]) for t in attempts) if attempts and all(key in t for t in attempts) else None

    def total(key):
        if attempts and all(isinstance(t.get(key), (int, float)) for t in attempts):
            return round(sum(t[key] for t in attempts), 3)
        return None

    outcome = ("skipped" if v.skipped_llm else "technical_error" if v.has_technical_error
               else "pending" if v.final_verdict == "Uncertain" else "match"
               if v.final_verdict == gt else "false_negative" if gt == "TP" else "false_positive")
    return dict(dataset_id=dataset or v.dataset_id, run_id=run_id, case_id=v.case_id,
                evidence_hash=v.evidence_hash or (case.evidence_hash if case else ""),
                ground_truth=gt, llm=v.llm_verdict, final=v.final_verdict, outcome=outcome,
                body_state=body, original_bytes=case.original_response_body_bytes if case else None,
                stored_chars=case.stored_response_body_chars if case and
                "stored_response_body_chars" in case.model_fields_set else None,
                http_status_changed=http_changed, consistency_group=group,
                source=source, reused_from=v.reused_from_case_id,
                llm_confidence=v.llm_confidence,
                final_confidence=v.confidence if "confidence" in v.model_fields_set else None,
                calibrated=v.confidence_calibrated, calibration_signals="|".join(reasons),
                quote_verified=v.evidence_quote_verified, quote_role=role or v.quote_evidentiary_role,
                relevance_review="pending" if v.evidence_quote_verified else "unverified",
                sufficiency_review="pending" if v.evidence_quote_verified else "unverified",
                attempt_count=len(attempts) or None,
                length_count=sum(t["done_reason"] == "length" for t in attempts)
                if attempts and all(t.get("done_reason") for t in attempts) else None,
                repeat_suspected_count=count("repetition_suspected"),
                thinking_exhaustion_signal=count("budget_exhausted_by_thinking"),
                thinking_chars=total("thinking_chars"), content_chars=total("content_chars"),
                model_ms=total("model_duration_ms"), queue_network_estimate_ms=total("network_or_queue_overhead_ms"),
                latency_ms=v.latency_ms if source == "independent" else None,
                input_tokens=v.prompt_eval_count if source == "independent" else None,
                output_tokens=v.eval_count if source == "independent" else None,
                criteria_review="pending", confirmed_cause="", hypothesis="")


def summarize(records):
    counts = Counter(r["outcome"] for r in records)
    summary = {"cases": len(records), "outcomes": dict(counts),
               "review_count": len(records) - counts["match"],
               "body_states": dict(Counter(r["body_state"] for r in records)),
               "source_states": dict(Counter(r["source"] for r in records)),
               "attempts_available": sum(r["attempt_count"] is not None for r in records)}
    for stage in ("llm", "final"):
        high = [r for r in records if r[stage + "_confidence"] == "High"
                and r[stage] in ("TP", "FP") and r["outcome"] not in ("technical_error", "skipped")]
        summary[stage + "_high"] = {"decided": len(high),
            "errors": sum(r[stage] != r["ground_truth"] for r in high),
            "reused": sum(bool(r["reused_from"]) for r in high)}
    return summary


def export_quality(path: Path, records, *, review_only=False):
    if not records:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        for r in records:
            if review_only and r["outcome"] == "match":
                continue
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(
                ("=", "+", "-", "@")) else v for k, v in r.items()})
