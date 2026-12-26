"""Quantitative evaluation module (4 configs, Equations 1.10-1.12, mixed-group comparison & FRR-TPR chart)."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..schemas import CaseComparisonRow, ConfigEvalMetrics, EvalReport, VerifiedFinding, WebVAReport
from ..redaction import redact_secrets, redact_structure
from ..verification.llm_verifier import classify_quote_evidentiary_role
from .phase3_quality import export_quality, quality_record, summarize


def _normalize_gt_label(raw: str) -> str:
    val = (raw or "").strip().upper()
    if val in {"TP", "TRUE", "TRUE_POSITIVE", "TRUE POSITIVE", "1", "VULNERABLE"}:
        return "TP"
    if val in {"FP", "FALSE", "FALSE_POSITIVE", "FALSE POSITIVE", "0", "BENIGN", "SAFE"}:
        return "FP"
    raise ValueError(f"Unsupported ground truth label: {raw!r} (expected TP or FP)")


def _normalize_4class_gt_label(raw: str) -> str | None:
    """Normalize 4-class Ground Truth label (TP / FP / UNCERTAIN / INFORMATIONAL) or None when blank."""
    val = (raw or "").strip().upper()
    if not val:
        return None
    if val in {"TP", "TRUE", "TRUE_POSITIVE", "TRUE POSITIVE", "1", "VULNERABLE"}:
        return "TP"
    if val in {"FP", "FALSE", "FALSE_POSITIVE", "FALSE POSITIVE", "0", "BENIGN", "SAFE"}:
        return "FP"
    if val in {"UNCERTAIN", "UNSURE", "AMBIGUOUS", "REVIEW"}:
        return "UNCERTAIN"
    if val in {"INFORMATIONAL", "INFO", "OUT_OF_SCOPE", "OOS"}:
        return "INFORMATIONAL"
    raise ValueError(
        f"Unsupported 4-class ground truth label: {raw!r} (expected TP, FP, Uncertain, Informational, or blank)"
    )


@dataclass
class GroundTruthLoadResult:
    """Parsed Ground Truth CSV supporting both strict ground_truth.csv and 4-class Blind Review CSV."""

    tp_fp_labels: dict[str, str] = field(default_factory=dict)
    evidence_hash_labels: dict[str, str] = field(default_factory=dict)
    uncertain_ids: list[str] = field(default_factory=list)
    informational_ids: list[str] = field(default_factory=list)
    unlabeled_count: int = 0
    total_rows_considered: int = 0
    datasets_available: list[str] = field(default_factory=list)
    review_status_breakdown: dict[str, int] = field(default_factory=dict)
    label_column: str = ""
    rows: list[dict[str, str]] = field(default_factory=list)


VALID_REVIEW_STATUSES: frozenset[str] = frozenset({"PENDING", "REVIEWED", "APPROVED", "UNCERTAIN"})


class ReviewScopeError(ValueError):
    """Structured integrity error raised when Ground Truth fails dataset/evidence/review checks."""

    def __init__(self, message: str, audit: dict | None = None) -> None:
        super().__init__(message)
        self.audit: dict = dict(audit or {})


class ReviewLabels(dict):
    """Retain source composite (dataset_id, case_id, evidence_hash, review_status) rows."""

    records: list
    composite_labels: dict[tuple[str, str], str]


def _build_review_audit(
    *,
    official: bool,
    total: int,
    decided: int,
    evaluated: int,
    counts: Counter[str],
) -> dict:
    """Build canonical 7-metric integrity & coverage audit dictionary."""
    safe_total = max(1, total)
    approved = int(counts["approved"])
    return {
        "mode": "OFFICIAL" if official else "PREVIEW",
        "total": total,
        "decided": decided,
        "approved": approved,
        "evaluated": evaluated,
        "ai_coverage": round(decided / safe_total, 4) if total > 0 else 0.0,
        "gt_coverage": round(approved / safe_total, 4) if total > 0 else 0.0,
        "evaluation_coverage": round(evaluated / safe_total, 4) if total > 0 else 0.0,
        "dataset_mismatch": int(counts["dataset_mismatch"]),
        "evidence_mismatch": int(counts["evidence_mismatch"]),
        "unmatched": int(counts["unmatched"]),
        "unmatched_cases": int(counts["unmatched"]),
        "pending": int(counts["pending"]),
        "pending_labels": int(counts["pending"]),
        "reviewed_labels": int(counts["reviewed"]),
        "uncertain_status_labels": int(counts["uncertain_status"]),
        "not_approved": int(counts["not_approved"]),
        "no_binary_label": int(counts["no_binary_label"]),
        "unlabeled_in_report": max(0, total - evaluated),
    }


def match_review(cases, labels, *, official=True, dataset="", decided_count: int | None = None):
    """Match one dataset strictly via composite (dataset_id, case_id) + evidence_hash + 4-state review_status.

    Canonical review_status values:
    - APPROVED  (+ human_reviewer + human_rationale + TP/FP): eligible for OFFICIAL & PREVIEW scoring.
    - REVIEWED  (preliminary review): excluded from OFFICIAL, allowed in PREVIEW only.
    - PENDING   (unreviewed): excluded from OFFICIAL, counted in pending_labels, allowed in PREVIEW only.
    - UNCERTAIN (inconclusive review): excluded from binary TP/FP scoring in both OFFICIAL and PREVIEW.
    """
    cases = list(cases)
    total = len(cases)
    decided = total if decided_count is None else int(decided_count)
    ids = {c.case_id: c for c in cases}
    if len(ids) != len(cases):
        raise ReviewScopeError("Trùng mã case trong báo cáo.")
    datasets = {c.dataset_id for c in cases if c.dataset_id}
    if dataset:
        datasets.add(dataset)
    if len(datasets) > 1:
        raise ReviewScopeError("Dataset mismatch: báo cáo chứa nhiều dataset.")
    ds = next(iter(datasets), "")
    current = bool(ds or any(c.evidence_hash for c in cases))
    if not current and any(c.case_id.startswith("CASE-") and len(c.case_id) == 15 for c in cases):
        raise ReviewScopeError("Thiếu định danh cho mẫu có mã theo nội dung.")
    if current and (not ds or any(not c.evidence_hash for c in cases)):
        raise ReviewScopeError("Báo cáo thiếu dataset_id hoặc evidence_hash. Không thể chấm an toàn.")
    if not isinstance(labels, ReviewLabels):
        if current or official:
            raise ReviewScopeError("Cần CSV có thông tin duyệt và định danh. Không dùng bảng nhãn rời.")
        labels = ReviewLabels(labels)
        labels.records = [(cid, val, "", "", "", "", "") for cid, val in labels.items()]
        labels.composite_labels = {("", cid): val for cid, val in labels.items()}

    counts: Counter[str] = Counter()
    accepted: dict[str, str] = {}
    seen_keys: set[tuple[str, str]] = set()
    for cid, label, src, digest, status, reviewer, reason in labels.records:
        comp_key = (src.lower(), cid)
        if comp_key in seen_keys:
            raise ReviewScopeError(f"Trùng khóa (dataset_id, case_id) = ({src or '-'}, {cid}).")
        seen_keys.add(comp_key)

        if src and ds and src.lower() != ds.lower():
            counts["dataset_mismatch"] += 1
            continue
        if current and (not src or not digest):
            raise ReviewScopeError("CSV phải có dataset_id và evidence_hash.")
        if not current and (src or digest or official):
            raise ReviewScopeError("Báo cáo thiếu định danh chỉ hỗ trợ chấm thử với nhãn cùng định dạng.")
        if cid not in ids:
            counts["unmatched"] += 1
            continue
        if current and ids[cid].evidence_hash != digest:
            counts["evidence_mismatch"] += 1
            continue
        if status not in (VALID_REVIEW_STATUSES | {""}):
            raise ReviewScopeError(
                f"Trạng thái duyệt không hợp lệ: {status!r} (chỉ chấp nhận PENDING, REVIEWED, APPROVED, UNCERTAIN)."
            )
        if status in {"PENDING", ""}:
            counts["pending"] += 1
        elif status == "REVIEWED":
            counts["reviewed"] += 1
        elif status == "UNCERTAIN":
            counts["uncertain_status"] += 1
            counts["no_binary_label"] += 1
            continue

        if label not in {"TP", "FP"}:
            counts["no_binary_label"] += 1
            continue

        verified = status == "APPROVED" and bool(reviewer and reason)
        if verified:
            counts["approved"] += 1
        elif official:
            counts["not_approved"] += 1
            continue
        accepted[cid] = label

    audit = _build_review_audit(
        official=official,
        total=total,
        decided=decided,
        evaluated=len(accepted),
        counts=counts,
    )
    if counts["dataset_mismatch"] or counts["evidence_mismatch"]:
        raise ReviewScopeError(
            f"Sai dataset_id: {counts['dataset_mismatch']}. Sai evidence_hash: {counts['evidence_mismatch']}. Dừng chấm.",
            audit=audit,
        )
    if not accepted:
        raise ReviewScopeError(
            f"Không có nhãn phù hợp. PENDING: {counts['pending']}. REVIEWED: {counts['reviewed']}. "
            f"UNCERTAIN: {counts['uncertain_status']}. Ngoài tập: {counts['unmatched']}. "
            "Chế độ chính thức chỉ tính TP/FP đã APPROVED, có người duyệt và căn cứ.",
            audit=audit,
        )
    return accepted, counts


def checked_report_labels(report, labels, *, official=True):
    if not isinstance(report, WebVAReport):
        report = WebVAReport.model_validate_json(Path(report).read_bytes())
    extract_predictions_from_report(report)
    items = [*report.verified_tp_findings, *report.uncertain_findings, *report.suppressed_fp_findings]
    decided = sum(i.verdict.final_verdict != "Uncertain" for i in items)
    return match_review(
        [i.case for i in items],
        labels,
        official=official,
        dataset=report.summary.dataset_id,
        decided_count=decided,
    )


def load_ground_truth_flexible(
    path: str | Path,
    *,
    dataset: str | None = None,
    allow_partial: bool = True,
) -> GroundTruthLoadResult:
    """Load Ground Truth from either standard ground_truth.csv or Blind Review CSV keyed by (dataset_id, case_id)."""
    gt_path = Path(path)
    result = GroundTruthLoadResult(tp_fp_labels=ReviewLabels())
    result.tp_fp_labels.records = []
    result.tp_fp_labels.composite_labels = {}
    seen_composite: set[tuple[str, str]] = set()
    datasets_seen: list[str] = []
    review_counts: Counter[str] = Counter()
    evh_conflicts: set[str] = set()
    evh_map: dict[str, str] = {}

    with gt_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {gt_path}")
        fields_lower = {f.strip().lower(): f for f in reader.fieldnames}
        if len(fields_lower) != len(reader.fieldnames):
            raise ValueError("CSV có cột trùng tên.")
        id_col = fields_lower.get("case_id") or fields_lower.get("id")
        label_col = (
            fields_lower.get("human_label")
            or fields_lower.get("ground_truth")
            or fields_lower.get("gt_label")
            or fields_lower.get("label")
        )
        ds_col = fields_lower.get("dataset_id") or fields_lower.get("dataset")
        evh_col = fields_lower.get("evidence_hash")
        status_col = fields_lower.get("review_status")
        if not id_col or not label_col:
            raise ValueError(
                f"CSV must contain 'case_id' and 'human_label'/'ground_truth'/'label'; found {reader.fieldnames}"
            )
        result.label_column = label_col
        ds_filter = (dataset or "").strip().lower()

        for row in reader:
            row_ds = (row.get(ds_col) or "").strip() if ds_col else ""
            if row_ds and row_ds not in datasets_seen:
                datasets_seen.append(row_ds)
            if ds_filter and ds_col and row_ds.lower() != ds_filter:
                continue

            cid = (row.get(id_col) or "").strip()
            if not cid:
                raise ValueError(f"Dòng {reader.line_num} thiếu mã case.")
            comp_key = (row_ds.lower(), cid)
            if comp_key in seen_composite:
                raise ValueError(
                    f"Dòng {reader.line_num} trùng khóa (dataset_id, case_id) = ({row_ds or '-'}, {cid})."
                )
            seen_composite.add(comp_key)
            result.total_rows_considered += 1
            result.rows.append(row)

            st_val = ""
            if status_col:
                st_val = (row.get(status_col) or "").strip().upper() or "PENDING"
                if st_val not in VALID_REVIEW_STATUSES:
                    raise ValueError(
                        f"Dòng {reader.line_num} có review_status không hợp lệ: {st_val!r} "
                        "(chỉ chấp nhận PENDING, REVIEWED, APPROVED, UNCERTAIN)."
                    )
                review_counts[st_val] += 1

            raw_lbl = (row.get(label_col) or "").strip()
            norm = _normalize_4class_gt_label(raw_lbl)
            if None in row:
                raise ValueError(f"Dòng {reader.line_num} thừa cột.")
            evh_val = (row.get(evh_col) or "").strip() if evh_col else ""
            reviewer_col = fields_lower.get("human_reviewer")
            rationale_col = fields_lower.get("human_rationale")
            result.tp_fp_labels.records.append(
                (
                    cid,
                    norm,
                    row_ds,
                    evh_val,
                    st_val,
                    (row.get(reviewer_col) or "").strip() if reviewer_col else "",
                    (row.get(rationale_col) or "").strip() if rationale_col else "",
                )
            )
            if norm is None:
                if not allow_partial:
                    raise ValueError(f"Dòng {reader.line_num} thiếu nhãn cho {cid}.")
                result.unlabeled_count += 1
                continue
            if norm == "UNCERTAIN" or st_val == "UNCERTAIN":
                result.uncertain_ids.append(cid)
                continue
            if norm == "INFORMATIONAL":
                result.informational_ids.append(cid)
                continue
            result.tp_fp_labels.composite_labels[(row_ds, cid)] = norm
            if cid not in result.tp_fp_labels:
                result.tp_fp_labels[cid] = norm

            if evh_val:
                if evh_val in evh_map and evh_map[evh_val] != norm:
                    evh_conflicts.add(evh_val)
                else:
                    evh_map[evh_val] = norm

    result.datasets_available = datasets_seen
    result.review_status_breakdown = dict(sorted(review_counts.items()))
    result.evidence_hash_labels = {k: v for k, v in evh_map.items() if k not in evh_conflicts}
    return result


def load_ground_truth_csv(path: str | Path) -> dict[str, str]:
    """Load strict case_id -> ('TP' | 'FP') mapping from a UTF-8 CSV file."""
    gt_path = Path(path)
    mapping: dict[str, str] = {}
    with gt_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {gt_path}")
        fields_lower = {f.strip().lower(): f for f in reader.fieldnames}
        id_col = fields_lower.get("case_id") or fields_lower.get("id")
        label_col = (
            fields_lower.get("ground_truth")
            or fields_lower.get("human_label")
            or fields_lower.get("gt_label")
            or fields_lower.get("label")
        )
        if not id_col or not label_col:
            raise ValueError(
                f"CSV must contain 'case_id' and 'ground_truth'/'human_label'/'label' columns; found {reader.fieldnames}"
            )
        for row in reader:
            cid = (row.get(id_col) or "").strip()
            raw_lbl = (row.get(label_col) or "").strip()
            if not cid or not raw_lbl:
                raise ValueError(f"Dòng {reader.line_num} thiếu mã case hoặc nhãn.")
            if cid in mapping:
                raise ValueError(f"Dòng {reader.line_num} trùng mã case {cid}.")
            mapping[cid] = _normalize_gt_label(raw_lbl)
    if not mapping:
        raise ValueError("Tệp nhãn không có dữ liệu.")
    return mapping


def load_ground_truth_rows(path: str | Path) -> list[dict[str, str]]:
    """Load full row metadata from ground_truth.csv (for mixed-group audit tables)."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def extract_informational_ids_from_report(report_or_path: WebVAReport | str | Path) -> set[str]:
    """Extract case_ids separated by the pre-verification non-CWE informational scope filter."""
    if isinstance(report_or_path, WebVAReport):
        report = report_or_path
    else:
        raw = json.loads(Path(report_or_path).read_text(encoding="utf-8"))
        report = WebVAReport.model_validate(raw)
    return {obs.case_id for obs in report.informational_observations}


def extract_predictions_from_report(report_or_path: WebVAReport | str | Path) -> dict[str, str]:
    """Extract case_id -> final_verdict ('TP' | 'FP' | 'Uncertain') from WebVAReport or results.json."""
    if isinstance(report_or_path, WebVAReport):
        report = report_or_path
    else:
        raw = json.loads(Path(report_or_path).read_text(encoding="utf-8"))
        report = WebVAReport.model_validate(raw)

    preds: dict[str, str] = {}
    for bucket in (
        report.verified_tp_findings,
        report.uncertain_findings,
        report.suppressed_fp_findings,
    ):
        for item in bucket:
            cid = item.case.case_id
            if cid in preds or cid != item.verdict.case_id:
                raise ValueError(f"Mã case trùng hoặc không khớp với kết quả: {cid}")
            preds[cid] = item.verdict.final_verdict
    info = [obs.case_id for obs in report.informational_observations]
    if len(set(info)) != len(info) or set(info).intersection(preds):
        raise ValueError("Mã case trong nhóm thông tin bị trùng.")
    return preds


def extract_llm_verdicts_from_report(report_or_path: WebVAReport | str | Path) -> dict[str, str]:
    """Extract case_id -> raw llm_verdict (before Post-Check) from WebVAReport or results.json."""
    if isinstance(report_or_path, WebVAReport):
        report = report_or_path
    else:
        raw = json.loads(Path(report_or_path).read_text(encoding="utf-8"))
        report = WebVAReport.model_validate(raw)

    preds: dict[str, str] = {}
    for bucket in (
        report.verified_tp_findings,
        report.uncertain_findings,
        report.suppressed_fp_findings,
    ):
        for item in bucket:
            cid = item.case.case_id
            if cid in preds or cid != item.verdict.case_id:
                raise ValueError(f"Mã case trùng hoặc không khớp với kết quả: {cid}")
            preds[cid] = item.verdict.llm_verdict
    return preds


def _classify_outcome(gt_label: str, verdict: str) -> Literal["Đúng", "Sai", "Chờ duyệt"]:
    v = (verdict or "").strip().upper()
    if v == "UNCERTAIN":
        return "Chờ duyệt"
    return "Đúng" if v == _normalize_gt_label(gt_label) else "Sai"


@dataclass
class OfflineReevalSummary:
    """Offline re-scoring bundle comparing Ground Truth against BOTH LLM raw verdict and Post-Check final verdict."""

    total_report_cases: int
    matched_labeled_count: int
    unlabeled_in_report_count: int
    gt_unmatched_count: int
    post_check_changed_in_report: int
    post_check_changed_in_matched: int
    metrics_before_post_check: ConfigEvalMetrics
    metrics_after_post_check: ConfigEvalMetrics
    audit: dict = field(default_factory=dict)
    comparison_rows: list[CaseComparisonRow] = field(default_factory=list)


def _audit_http_status(item: VerifiedFinding) -> dict:
    """Compare status lines only. A passive snapshot is not an independent observation."""
    match = re.match(r"HTTP/\d+(?:\.\d+)?[ \t]+([1-5]\d\d)\b", item.case.raw_response.lstrip())
    original = int(match[1]) if match else None
    diff = item.replay_diff
    replay = None
    if diff and diff.evidence_source == "live_replay":
        snap = diff.attack_snapshot
        if not snap.error and 100 <= snap.status_code <= 599:
            replay = snap.status_code
    return {
        "evidence_source": diff.evidence_source if diff else "unknown",
        "original_http_status": original,
        "replay_http_status": replay,
        "http_status_changed": original != replay if original and replay else None,
    }


def audit_saved_reasoning(item: VerifiedFinding) -> dict[str, str]:
    """Audit the saved record without labels. Never infer a replacement verdict."""
    v = item.verdict
    diff = item.replay_diff
    status = _audit_http_status(item)
    flags = []
    if v.skipped_llm:
        return {"reasoning_review": "Bỏ qua LLM", "reasoning_flags": "Không yêu cầu suy luận"}
    failure = v.has_technical_error
    if failure:
        flags.append("Lỗi kỹ thuật Pha 3")
    if diff and diff.evidence_source == "live_replay" and diff.attack_snapshot.error:
        flags.append("Lỗi thu phản hồi")
    technical = bool(flags)
    if status["http_status_changed"]:
        flags.append("Mã HTTP khác giữa hai lần ghi")
    if not item.case.raw_response.strip() and status["replay_http_status"] is None:
        flags.append("Thiếu phản hồi trong hồ sơ")
    if not failure:
        if not v.reasoning.strip():
            flags.append("Thiếu giải thích")
        if not v.evidence_quote.strip():
            flags.append("Thiếu trích dẫn")
        elif not v.evidence_quote_verified:
            flags.append("Trích dẫn chưa xác nhận")
        if v.llm_verdict == "Uncertain":
            flags.append("Mô hình chưa kết luận")
    if v.llm_verdict != v.final_verdict:
        flags.append("Hậu kiểm đổi kết quả")
    if technical:
        state = "Lỗi kỹ thuật"
    elif status["http_status_changed"]:
        state = "Cần đối chiếu nguồn"
    elif flags:
        state = "Cần rà soát"
    else:
        state = "Đủ trường, chưa thẩm định lập luận"
    return {"reasoning_review": state, "reasoning_flags": " · ".join(flags)}


def _comparison_text(value: str) -> str:
    text = redact_secrets(value).strip()
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def _propagated_error(row, by_id, stage):
    """Only attribute an error to reuse if its source made the same incorrect decision."""
    source = by_id.get(row.reused_from_case_id)
    return bool(source and source is not row and source.dataset_id == row.dataset_id
                and getattr(row, stage + "_outcome") == "Sai"
                and getattr(source, stage + "_outcome") == "Sai"
                and getattr(row, stage + "_verdict") == getattr(source, stage + "_verdict"))


def evaluate_report_against_ground_truth(
    report_or_path: WebVAReport | str | Path,
    ground_truth: Mapping[str, str],
    *,
    output_dir: str | Path | None = None,
    official: bool = True,
) -> OfflineReevalSummary:
    """Re-score a saved WebVAReport offline (0 LLM calls) before and after Post-Check with per-case audit rows."""
    if isinstance(report_or_path, WebVAReport):
        report = report_or_path
    else:
        raw = json.loads(Path(report_or_path).read_text(encoding="utf-8"))
        report = WebVAReport.model_validate(raw)

    all_items = (
        list(report.verified_tp_findings)
        + list(report.uncertain_findings)
        + list(report.suppressed_fp_findings)
    )
    if not all_items:
        raise ValueError("Báo cáo không có case nào để chấm điểm.")

    # Keep this review independent of both human labels and their rationales.
    reviews = {i.case.case_id: audit_saved_reasoning(i) for i in all_items}
    source_labels = ground_truth
    ground_truth, counts = checked_report_labels(report, source_labels, official=official)
    reasons = {
        (ds.lower(), cid, digest): reason
        for cid, _, ds, digest, _, _, reason in getattr(source_labels, "records", ())
    }
    total = len(all_items)
    decided = sum(i.verdict.final_verdict != "Uncertain" for i in all_items)
    audit = _build_review_audit(
        official=official,
        total=total,
        decided=decided,
        evaluated=len(ground_truth),
        counts=counts,
    )
    matched_gt: dict[str, str] = {}
    llm_preds: dict[str, str] = {}
    final_preds: dict[str, str] = {}
    rows: list[CaseComparisonRow] = []
    changed_in_report = 0
    changed_in_matched = 0

    for item in all_items:
        cid = item.case.case_id
        v = item.verdict
        changed = v.llm_verdict != v.final_verdict
        if changed:
            changed_in_report += 1
        if cid not in ground_truth:
            continue
        gt_norm = _normalize_gt_label(ground_truth[cid])
        matched_gt[cid] = gt_norm
        llm_preds[cid] = v.llm_verdict
        final_preds[cid] = v.final_verdict
        llm_outcome = _classify_outcome(gt_norm, v.llm_verdict)
        plan = item.remediation
        ds = item.case.dataset_id or report.summary.dataset_id
        status = _audit_http_status(item)
        notes = []
        if status["http_status_changed"]:
            notes.append("Mã HTTP thay đổi. Chưa xác định nguyên nhân.")
        if v.skipped_llm:
            notes.append("Chủ động bỏ qua LLM (--skip-llm), không phải lỗi kỹ thuật.")
        if llm_outcome == "Sai":
            initial_ok = v.initial_quote_verified
            if initial_ok is None and not v.quote_repair_attempts and not v.reused_from_case_id:
                initial_ok = v.evidence_quote_verified
            notes.append("LLM khác nhãn tay dù trích dẫn khớp ở lượt ban đầu." if initial_ok
                         else "LLM khác nhãn tay. Trích dẫn ban đầu chưa được xác nhận.")
        if v.repair_verdict is not None:
            notes.append(f"LLM ban đầu {v.llm_verdict} → sau lượt sửa trích dẫn {v.repair_verdict} → cuối {v.final_verdict}.")
        elif changed:
            notes.append(f"Hậu kiểm đổi {v.llm_verdict} thành {v.final_verdict}.")
        if v.final_verdict == "Uncertain":
            notes.append("Chưa có kết luận cuối.")
        if changed:
            changed_in_matched += 1
        q_role = classify_quote_evidentiary_role(
            evidence_quote=v.evidence_quote,
            evidence_quote_verified=v.evidence_quote_verified,
            proof_class=v.proof_class,
        )
        rows.append(
            CaseComparisonRow(
                case_id=_comparison_text(cid),
                dataset_id=_comparison_text(item.case.dataset_id or report.summary.dataset_id),
                evidence_hash=_comparison_text(item.case.evidence_hash),
                rule_id=_comparison_text(item.case.rule_id),
                title=_comparison_text(item.case.title),
                uri=_comparison_text(item.case.uri),
                ground_truth=gt_norm,
                llm_verdict=v.llm_verdict,
                final_verdict=v.final_verdict,
                post_check_changed=changed,
                override_reason=_comparison_text(v.evidence_quote_note) if changed else "",
                llm_outcome=llm_outcome,
                **status,
                **reviews[cid],
                human_rationale=_comparison_text(reasons.get((ds.lower(), cid, item.case.evidence_hash), "")),
                model_reasoning=_comparison_text(v.reasoning),
                review_note=_comparison_text(" ".join(notes)),
                confidence=v.confidence,
                llm_confidence=v.original_confidence,
                final_confidence=v.confidence,
                quote_verified=v.evidence_quote_verified,
                quote_evidentiary_role=q_role,
                quote_is_status_only=(q_role == "generic_status_only"),
                high_confidence_llm_error=llm_outcome == "Sai" and v.original_confidence == "High",
                verified_quote_llm_error=llm_outcome == "Sai" and v.evidence_quote_verified,
                reused_from_case_id=v.reused_from_case_id or "",
                verifier_input_tokens=v.prompt_eval_count,
                verifier_output_tokens=v.eval_count,
                advisor_input_tokens=plan.prompt_eval_count if plan else 0,
                advisor_output_tokens=plan.eval_count if plan else 0,
                final_outcome=_classify_outcome(gt_norm, v.final_verdict),
            )
        )

    if not matched_gt:
        raise ValueError("Không có mã case nào khớp giữa báo cáo và tệp Ground Truth.")

    audit["reasoning_review_all"] = dict(Counter(x["reasoning_review"] for x in reviews.values()))
    audit["matched_diagnostics"] = {
        "http_comparable": sum(r.http_status_changed is not None for r in rows),
        "http_status_changed": sum(r.http_status_changed is True for r in rows),
        "high_confidence_llm_errors": sum(r.high_confidence_llm_error for r in rows),
        "verified_quote_llm_errors": sum(r.verified_quote_llm_error for r in rows),
        "status_only_verified_quotes": sum(r.quote_is_status_only for r in rows),
        "quote_evidentiary_role_breakdown": dict(Counter(r.quote_evidentiary_role for r in rows)),
    }
    audit["http_comparison_breakdown"] = {
        "http_comparable": audit["matched_diagnostics"]["http_comparable"],
        "http_status_changed": audit["matched_diagnostics"]["http_status_changed"],
        "http_status_unchanged": sum(r.http_status_changed is False for r in rows),
        "http_not_comparable": sum(r.http_status_changed is None for r in rows),
    }
    conf_breakdown: dict[str, dict[str, float | int | None]] = {}
    skipped_ids = {_comparison_text(i.case.case_id) for i in all_items if i.verdict.skipped_llm}
    error_ids = {_comparison_text(i.case.case_id) for i in all_items if i.verdict.has_technical_error}
    decisions = [r for r in rows if r.llm_verdict in {"TP", "FP"}
                 and r.case_id not in skipped_ids and r.case_id not in error_ids]
    audit["matched_diagnostics"]["high_confidence_llm_errors"] = sum(r.high_confidence_llm_error for r in decisions)
    audit["confidence_excluded_count"] = len(rows) - len(decisions)
    for tier in ("High", "Medium", "Low"):
        tier_rows = [r for r in decisions if r.llm_confidence == tier]
        tier_err = sum(r.llm_outcome == "Sai" for r in tier_rows)
        conf_breakdown[tier] = {
            "total": len(tier_rows),
            "llm_errors": tier_err,
            "error_rate": round(tier_err / len(tier_rows), 4) if tier_rows else None,
        }
    high_tot = int(conf_breakdown["High"]["total"] or 0)
    vq_tot = sum(r.quote_verified for r in rows)
    http_comp = audit["matched_diagnostics"]["http_comparable"]
    audit["confidence_error_breakdown"] = conf_breakdown
    audit["missing_llm_confidence_count"] = sum(r.llm_confidence is None for r in rows)
    audit["upcev_rates"] = {
        "high_confidence_error_rate": round(audit["matched_diagnostics"]["high_confidence_llm_errors"] / high_tot, 4) if high_tot else None,
        "quote_verification_rate": round(vq_tot / len(rows), 4) if rows else None,
        "verified_quote_error_rate": round(audit["matched_diagnostics"]["verified_quote_llm_errors"] / vq_tot, 4) if vq_tot else None,
        "post_check_override_rate": round(changed_in_matched / len(rows), 4) if rows else None,
        "evidence_discrepancy_rate": round(audit["matched_diagnostics"]["http_status_changed"] / http_comp, 4) if http_comp else None,
        "uncertain_rate": round(sum(r.final_verdict == "Uncertain" for r in rows) / len(rows), 4) if rows else None,
        "technical_error_count": sum(i.verdict.has_technical_error for i in all_items),
        "skipped_llm_count": sum(i.verdict.skipped_llm for i in all_items),
    }

    # Detailed Post-Check impact breakdown (helped prevent error vs downgraded correct LLM decision)
    pc_wrong_to_unc = sum(r.post_check_changed and r.llm_outcome == "Sai" and r.final_outcome == "Chờ duyệt" for r in rows)
    pc_right_to_unc = sum(r.post_check_changed and r.llm_outcome == "Đúng" and r.final_outcome == "Chờ duyệt" for r in rows)
    pc_wrong_to_right = sum(r.post_check_changed and r.llm_outcome == "Sai" and r.final_outcome == "Đúng" for r in rows)
    pc_right_to_wrong = sum(r.post_check_changed and r.llm_outcome == "Đúng" and r.final_outcome == "Sai" for r in rows)
    pc_unc_to_right = sum(r.post_check_changed and r.llm_outcome == "Chờ duyệt" and r.final_outcome == "Đúng" for r in rows)
    pc_unc_to_wrong = sum(r.post_check_changed and r.llm_outcome == "Chờ duyệt" and r.final_outcome == "Sai" for r in rows)
    audit["post_check_impact"] = {
        "total_changed_in_report": changed_in_report,
        "total_changed_in_matched": changed_in_matched,
        "changed_wrong_to_uncertain": pc_wrong_to_unc,
        "changed_right_to_uncertain": pc_right_to_unc,
        "changed_wrong_to_right": pc_wrong_to_right,
        "changed_right_to_wrong": pc_right_to_wrong,
        "changed_uncertain_to_right": pc_unc_to_right,
        "changed_uncertain_to_wrong": pc_unc_to_wrong,
    }

    # Reuse audit: independent inferences vs reused verdicts, root vs propagated errors
    title_by_cid = {i.case.case_id: i.case.title for i in all_items}
    reused_all_cnt = sum(bool(i.verdict.reused_from_case_id) for i in all_items)
    skipped_all_cnt = sum(i.verdict.skipped_llm for i in all_items)
    indep_all_cnt = max(0, len(all_items) - reused_all_cnt - skipped_all_cnt)
    by_id = {r.case_id: r for r in rows}
    for row in rows:
        row.is_propagated_reuse_error = _propagated_error(row, by_id, "llm")
    reuse_links = [
        {
            "case_id": r.case_id,
            "reused_from_case_id": r.reused_from_case_id,
            "title": r.title,
            "source_title": title_by_cid.get(r.reused_from_case_id, ""),
            "same_title": r.title == title_by_cid.get(r.reused_from_case_id, ""),
            "ground_truth": r.ground_truth,
            "llm_verdict": r.llm_verdict,
            "final_verdict": r.final_verdict,
            "propagated_llm_error": r.is_propagated_reuse_error,
            "propagated_final_error": _propagated_error(r, by_id, "final"),
        }
        for r in rows
        if r.reused_from_case_id
    ]
    audit["reuse_error_breakdown"] = {
        "total_report_cases": len(all_items),
        "independent_inference_count": indep_all_cnt,
        "reused_count": reused_all_cnt,
        "skipped_llm_count": skipped_all_cnt,
        "reuse_cross_title_count": sum(not x["same_title"] for x in reuse_links),
        "matched_independent_count": sum(not r.reused_from_case_id and r.case_id not in skipped_ids for r in rows),
        "matched_reused_count": len(reuse_links),
        "root_llm_errors": sum(not r.reused_from_case_id and r.llm_outcome == "Sai" for r in rows),
        "propagated_reuse_llm_errors": sum(r.is_propagated_reuse_error for r in rows),
        "root_final_errors": sum(not r.reused_from_case_id and r.final_outcome == "Sai" for r in rows),
        "propagated_reuse_final_errors": sum(link["propagated_final_error"] for link in reuse_links),
        "all_reused_llm_errors": sum(bool(r.reused_from_case_id) and r.llm_outcome == "Sai" for r in rows),
        "all_reused_final_errors": sum(bool(r.reused_from_case_id) and r.final_outcome == "Sai" for r in rows),
        "reuse_links": reuse_links,
    }

    telemetry = report.summary.telemetry
    timing_obj = report.summary.timing
    item_by_cid = {i.case.case_id: i for i in all_items}
    rems_on_gt_tp = [
        item_by_cid[r.case_id].remediation
        for r in rows
        if r.ground_truth == "TP" and r.case_id in item_by_cid and item_by_cid[r.case_id].remediation is not None
    ]
    rems_on_gt_fp_cnt = sum(
        1
        for r in rows
        if r.ground_truth == "FP" and r.case_id in item_by_cid and item_by_cid[r.case_id].remediation is not None
    )
    rag_on_gt_tp_cnt = sum(1 for rem in rems_on_gt_tp if rem is not None and bool(rem.validated_citations))
    capec_on_gt_tp_cnt = sum(1 for rem in rems_on_gt_tp if rem is not None and bool(rem.capec_ids))
    audit["stage5_and_runtime_summary"] = {
        "advisor_total_count": telemetry.advisor_total_count,
        "advisor_capec_present_count": telemetry.advisor_capec_present_count,
        "advisor_capec_coverage": telemetry.advisor_capec_coverage,
        "advisor_kb_graph_capec_count": telemetry.advisor_kb_graph_capec_count,
        "advisor_capec_source_breakdown": telemetry.advisor_capec_source_breakdown,
        "advisor_rag_citations_present_count": telemetry.advisor_rag_citations_present_count,
        "advisor_rag_coverage": telemetry.advisor_rag_coverage,
        "advisor_complete_content_count": telemetry.advisor_complete_content_count,
        "advisor_partial_content_count": telemetry.advisor_partial_content_count,
        "advisor_summary_only_count": telemetry.advisor_summary_only_count,
        "advisor_empty_content_count": telemetry.advisor_empty_content_count,
        "advisor_content_completeness_breakdown": telemetry.advisor_content_completeness_breakdown,
        "remediations_on_gt_tp_count": len(rems_on_gt_tp),
        "rag_cited_on_gt_tp_count": rag_on_gt_tp_cnt,
        "rag_coverage_on_gt_tp": round(rag_on_gt_tp_cnt / len(rems_on_gt_tp), 4) if rems_on_gt_tp else None,
        "capec_on_gt_tp_count": capec_on_gt_tp_cnt,
        "unnecessary_remediations_on_gt_fp_count": rems_on_gt_fp_cnt,
        "rag_cwe_aligned_cases": telemetry.rag_cwe_aligned_cases,
        "rag_cwe_mismatch_cases": telemetry.rag_cwe_mismatch_cases,
        "rag_quality_dimensions": {
            "citation_coverage": telemetry.advisor_rag_coverage,
            "citation_validity_rate": telemetry.rag_citation_validity_rate,
            "citation_relevance": telemetry.rag_relevance_status,
            "citation_faithfulness": telemetry.rag_faithfulness_status,
            "kb_retrieval_status_breakdown": telemetry.kb_retrieval_status_breakdown,
        },
        "advisor_status_breakdown": telemetry.advisor_status_breakdown,
        "waf_applicable_count": telemetry.waf_applicable_count,
        "waf_passed_count": telemetry.waf_passed_count,
        "waf_dynamic_tested_count": telemetry.waf_dynamic_tested_count,
        "waf_dynamic_passed_count": telemetry.waf_dynamic_passed_count,
        "timing": timing_obj.model_dump() if timing_obj else {"end_to_end_wall_sec": report.summary.duration_sec},
    }

    # Consistency Audit across technically equivalent cases (read-only audit; NEVER auto-modifies verdicts!)
    eq_buckets: dict[tuple[str, str, str, str, int], list[VerifiedFinding]] = {}
    for item in all_items:
        rd = item.replay_diff
        ct_raw = (rd.response_content_type if rd else "") or ""
        media_type = ct_raw.split(";", 1)[0].strip().lower()
        st_code = rd.attack_snapshot.status_code if rd else 0
        eq_key = (
            item.case.rule_id,
            item.case.title,
            item.case.normalized_vuln_class,
            media_type,
            st_code,
        )
        eq_buckets.setdefault(eq_key, []).append(item)

    consistency_conflicts: list[dict[str, Any]] = []
    conflicting_llm_groups = 0
    conflicting_final_groups = 0
    multi_case_groups = 0
    mixed_gt_conflict_groups = 0
    post_check_only_conflict_groups = 0
    uniform_gt_llm_conflict_groups = 0
    for (rid, ttl, vcls, mtype, stc), grp in sorted(eq_buckets.items()):
        if len(grp) < 2:
            continue
        multi_case_groups += 1
        llm_set = {it.verdict.llm_verdict for it in grp}
        fin_set = {it.verdict.final_verdict for it in grp}
        has_llm_conflict = len(llm_set) > 1
        has_fin_conflict = len(fin_set) > 1
        if has_llm_conflict:
            conflicting_llm_groups += 1
        if has_fin_conflict:
            conflicting_final_groups += 1
        if has_llm_conflict or has_fin_conflict:
            gt_dist = Counter(matched_gt[it.case.case_id] for it in grp if it.case.case_id in matched_gt)
            if len(gt_dist) > 1:
                div_cat = "mixed_ground_truth"
                mixed_gt_conflict_groups += 1
            elif not has_llm_conflict and has_fin_conflict:
                div_cat = "post_check_only_divergence"
                post_check_only_conflict_groups += 1
            elif has_llm_conflict and len(gt_dist) == 1:
                div_cat = "llm_divergence_on_uniform_gt"
                uniform_gt_llm_conflict_groups += 1
            else:
                div_cat = "unlabeled_llm_divergence"
            consistency_conflicts.append(
                {
                    "rule_id": rid,
                    "title": ttl,
                    "vuln_class": vcls,
                    "media_type": mtype or "unknown",
                    "status_code": stc,
                    "case_count": len(grp),
                    "divergence_category": div_cat,
                    "ground_truth_distribution": dict(sorted(gt_dist.items())),
                    "llm_verdict_distribution": dict(sorted(Counter(it.verdict.llm_verdict for it in grp).items())),
                    "final_verdict_distribution": dict(sorted(Counter(it.verdict.final_verdict for it in grp).items())),
                    "cases": [
                        {
                            "case_id": _comparison_text(it.case.case_id),
                            "ground_truth": matched_gt.get(it.case.case_id, ""),
                            "normalized_path": _comparison_text(it.case.normalized_path),
                            "body_length": it.replay_diff.attack_snapshot.body_length if it.replay_diff else 0,
                            "llm_verdict": it.verdict.llm_verdict,
                            "final_verdict": it.verdict.final_verdict,
                            "llm_confidence": it.verdict.original_confidence or "",
                            "reused_from_case_id": it.verdict.reused_from_case_id or "",
                            "reasoning_excerpt": _comparison_text(it.verdict.reasoning)[:220],
                        }
                        for it in grp
                    ],
                }
            )
    audit["consistency_audit"] = {
        "note": "Kiểm toán chỉ đọc giữa các mẫu cùng điều kiện kỹ thuật cơ bản (rule_id, title, vuln_class, media_type, status_code). Không tự động thay đổi nhãn theo kết quả đa số; phân tách rõ nhóm có Ground Truth hỗn hợp, nhóm chỉ phân kỳ do hậu kiểm và nhóm LLM phân kỳ trên GT đồng nhất.",
        "total_equivalence_groups": len(eq_buckets),
        "multi_case_groups": multi_case_groups,
        "conflicting_llm_groups": conflicting_llm_groups,
        "conflicting_final_groups": conflicting_final_groups,
        "mixed_ground_truth_groups": mixed_gt_conflict_groups,
        "post_check_only_divergence_groups": post_check_only_conflict_groups,
        "llm_divergence_on_uniform_gt_groups": uniform_gt_llm_conflict_groups,
        "conflicts": consistency_conflicts,
    }
    categories = {case["case_id"]: group["divergence_category"]
                  for group in consistency_conflicts for case in group["cases"]}
    verdict_index = {i.case.case_id: i.verdict for i in all_items}
    quality_rows = [
        quality_record(
            i.verdict, verdict_index, gt=matched_gt[i.case.case_id], case=i.case,
            dataset=i.case.dataset_id or report.summary.dataset_id,
            run_id=report.summary.run_id or report.summary.report_id,
            http_changed=_audit_http_status(i)["http_status_changed"],
            role=classify_quote_evidentiary_role(
                evidence_quote=i.verdict.evidence_quote,
                evidence_quote_verified=i.verdict.evidence_quote_verified,
                proof_class=i.verdict.proof_class),
            group=categories.get(_comparison_text(i.case.case_id), ""),
        ) for i in all_items if i.case.case_id in matched_gt
    ]
    audit["phase3_quality"] = summarize(quality_rows)
    audit["report_tokens"] = {
        "input": telemetry.total_prompt_eval_count,
        "output": telemetry.total_eval_count,
        "total": telemetry.total_prompt_eval_count + telemetry.total_eval_count,
    }
    audit["methodology_transparency"] = {
        "total_report_cases": len(all_items),
        "unique_evidence_hash_count": telemetry.unique_evidence_hash_count or len({i.case.evidence_hash for i in all_items if i.case.evidence_hash}),
        "truncated_raw_response_count": telemetry.truncated_raw_response_count,
        "fingerprint_reused_count": telemetry.fingerprint_reused_count,
        "reuse_cross_title_count": telemetry.reuse_cross_title_count,
        "cvss_vector_source_breakdown": telemetry.cvss_vector_source_breakdown,
        "rag_cwe_aligned_cases": telemetry.rag_cwe_aligned_cases,
        "rag_cwe_mismatch_cases": telemetry.rag_cwe_mismatch_cases,
    }

    # Mixed Alert Group-Level Audit (groups containing BOTH GT TP and GT FP inside this dataset)
    grouped_rows: dict[tuple[str, str], list[CaseComparisonRow]] = {}
    for row in rows:
        it = item_by_cid.get(row.case_id)
        grp_id = it.case.alert_group_id if it is not None else ""
        if grp_id:
            grouped_rows.setdefault((row.dataset_id.casefold(), grp_id), []).append(row)

    mixed_groups: list[tuple[str, list[CaseComparisonRow]]] = [
        (grp_id, g_rows)
        for (_, grp_id), g_rows in sorted(grouped_rows.items())
        if {"TP", "FP"}.issubset({r.ground_truth for r in g_rows})
    ]

    def _summarize_mixed(attr: str) -> dict[str, Any]:
        total_g = len(mixed_groups)
        total_c = sum(len(gr) for _, gr in mixed_groups)
        if total_g == 0 or total_c == 0:
            return {
                "total_mixed_groups": 0,
                "total_mixed_cases": 0,
                "correct_cases": 0,
                "decided_cases": 0,
                "instance_accuracy": None,
                "exact_groups": 0,
                "exact_group_accuracy": None,
                "both_tp_fp_correct_groups": 0,
                "both_tp_fp_predicted_groups": 0,
                "group_coverage": None,
            }
        correct_c = 0
        decided_c = 0
        exact_g = 0
        both_correct_g = 0
        both_pred_g = 0
        for _, g_rows in mixed_groups:
            preds = [getattr(r, attr) for r in g_rows]
            decided_c += sum(p != "Uncertain" for p in preds)
            matches = [p == r.ground_truth for p, r in zip(preds, g_rows)]
            correct_c += sum(matches)
            if all(matches):
                exact_g += 1
            if {"TP", "FP"}.issubset(set(preds)):
                both_pred_g += 1
            tp_ok = any(r.ground_truth == "TP" and p == "TP" for p, r in zip(preds, g_rows))
            fp_ok = any(r.ground_truth == "FP" and p == "FP" for p, r in zip(preds, g_rows))
            if tp_ok and fp_ok:
                both_correct_g += 1
        return {
            "total_mixed_groups": total_g,
            "total_mixed_cases": total_c,
            "correct_cases": correct_c,
            "decided_cases": decided_c,
            "instance_accuracy": round(correct_c / total_c, 4),
            "exact_groups": exact_g,
            "exact_group_accuracy": round(exact_g / total_g, 4),
            "both_tp_fp_correct_groups": both_correct_g,
            "both_tp_fp_predicted_groups": both_pred_g,
            "group_coverage": round(decided_c / total_c, 4),
        }

    per_group_details = [
        {
            "alert_group_id": grp_id,
            "rule_id": g_rows[0].rule_id,
            "title": g_rows[0].title,
            "total_cases": len(g_rows),
            "gt_tp": sum(r.ground_truth == "TP" for r in g_rows),
            "gt_fp": sum(r.ground_truth == "FP" for r in g_rows),
            "llm_correct": sum(r.llm_verdict == r.ground_truth for r in g_rows),
            "final_correct": sum(r.final_verdict == r.ground_truth for r in g_rows),
            "final_uncertain": sum(r.final_verdict == "Uncertain" for r in g_rows),
        }
        for grp_id, g_rows in mixed_groups
    ]
    audit["mixed_alert_summary"] = {
        "total_mixed_groups": len(mixed_groups),
        "total_mixed_cases": sum(len(gr) for _, gr in mixed_groups),
        "before_post_check": _summarize_mixed("llm_verdict"),
        "after_post_check": _summarize_mixed("final_verdict"),
        "per_group": per_group_details,
    }
    before_metrics = compute_config_metrics("Trước hậu kiểm (LLM)", matched_gt, llm_preds)
    after_metrics = compute_config_metrics("Sau hậu kiểm (Final)", matched_gt, final_preds)
    summary = OfflineReevalSummary(
        total_report_cases=len(all_items),
        matched_labeled_count=len(matched_gt),
        unlabeled_in_report_count=len(all_items) - len(matched_gt),
        gt_unmatched_count=counts["unmatched"], audit=audit,
        post_check_changed_in_report=changed_in_report,
        post_check_changed_in_matched=changed_in_matched,
        metrics_before_post_check=before_metrics,
        metrics_after_post_check=after_metrics,
        comparison_rows=rows,
    )

    if output_dir is not None:
        out_dir = Path(output_dir) if official else Path(output_dir) / "preview"
        out_dir.mkdir(parents=True, exist_ok=True)
        export_eval_csv([before_metrics, after_metrics], out_dir / "post_check_metrics.csv")
        export_quality(out_dir / "phase3_quality.csv", quality_rows)
        export_quality(out_dir / "phase3_review.csv", quality_rows, review_only=True)
        missing_rows = [r for r in decisions if r.llm_confidence is None]
        missing_errs = sum(r.llm_outcome == "Sai" for r in missing_rows)
        missing_rate = round(missing_errs / len(missing_rows), 4) if missing_rows else None
        with (out_dir / "confidence_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["llm_confidence", "total", "llm_errors", "error_rate"])
            for tier, bucket in conf_breakdown.items():
                writer.writerow([tier, bucket["total"], bucket["llm_errors"], bucket["error_rate"]])
            writer.writerow(["N/A", len(missing_rows), missing_errs, missing_rate if missing_rate is not None else ""])
        with (out_dir / "reasoning_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["dataset_id", "case_id", "evidence_hash", "reasoning_review",
                             "reasoning_flags", "model_reasoning"])
            for item in all_items:
                case = item.case
                review = reviews[case.case_id]
                writer.writerow([_comparison_text(case.dataset_id or report.summary.dataset_id),
                                 _comparison_text(case.case_id), _comparison_text(case.evidence_hash),
                                 review["reasoning_review"], review["reasoning_flags"],
                                 _comparison_text(item.verdict.reasoning)])
        (out_dir / "review_scope.json").write_text(
            json.dumps(redact_structure(audit), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        comp_csv = out_dir / "case_comparison.csv"
        fieldnames = list(CaseComparisonRow.model_fields.keys())
        with comp_csv.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row.model_dump())

        def _md_pct(val: float | None) -> str:
            return f"{val * 100:.2f}%" if val is not None else "N/A"

        def _md_f4(val: float | None) -> str:
            return f"{val:.4f}" if val is not None else "N/A"

        rates = audit["upcev_rates"]
        md_lines = [
            f"# Báo cáo Chấm lại Ngoại tuyến — {report.summary.report_id}",
            "",
            f"- **Chế độ:** `{audit['mode']}` | **Dataset:** `{report.summary.dataset_id or 'N/A'}` | **Run ID:** `{report.summary.run_id or report.summary.report_id}`",
            f"- **Độ phủ:** AI Coverage `{_md_pct(audit['ai_coverage'])}` · GT Coverage `{_md_pct(audit['gt_coverage'])}` · Evaluation Coverage `{_md_pct(audit['evaluation_coverage'])}` ({len(matched_gt)}/{len(all_items)} case)",
            "",
            f"**Pha 3** · {audit['phase3_quality']['review_count']} ca cần rà soát. "
            f"{audit['phase3_quality']['attempts_available']}/{len(quality_rows)} ca có nhật ký từng lượt. "
            "Ô trống trong phase3_quality.csv biểu thị thiếu dữ liệu hoặc không áp dụng. "
            "Khớp trích dẫn chưa xác nhận bằng chứng đủ cho kết luận.",
            "",
            "## 1. So sánh Trước hậu kiểm (LLM) và Sau hậu kiểm (Final)",
            "",
            "| Giai đoạn | Khớp | TP | FP | TN | FN | FRR | TP-Loss | Precision | Recall (TPR) | Filtering F1 | Decided F1 | Coverage | Uncertain | Correct Decisions / Total |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in (before_metrics, after_metrics):
            md_lines.append(
                f"| {m.config_name} | {m.total_cases} | {m.tp} | {m.fp} | {m.tn} | {m.fn} | "
                f"{_md_pct(m.frr)} | {_md_pct(m.tp_loss)} | {_md_pct(m.precision)} | {_md_pct(m.tpr)} | "
                f"{_md_f4(m.f1)} | {_md_f4(m.decided_f1)} | {_md_pct(m.coverage)} | {_md_pct(m.uncertain_rate)} | "
                f"{m.correct_decisions_count}/{m.total_cases} ({_md_pct(m.correct_decisions_rate)}) |"
            )
        pc = audit["post_check_impact"]
        rb = audit["reuse_error_breakdown"]
        s5 = audit["stage5_and_runtime_summary"]
        tok = audit["report_tokens"]
        tm = s5.get("timing") or {}
        hcb = audit["http_comparison_breakdown"]
        md_lines.extend(
            [
                "",
                "## 2. Chỉ số Kiểm toán UPCEV, Hậu kiểm & Tái sử dụng kết quả",
                "",
                "| Chỉ số | Giá trị |",
                "| :--- | ---: |",
                f"| Quote Verification Rate (trong tập đối chiếu) | {_md_pct(rates['quote_verification_rate'])} |",
                f"| High Confidence Error Rate (theo `llm_confidence` gốc) | {_md_pct(rates['high_confidence_error_rate'])} |",
                f"| Verified Quote Error Rate | {_md_pct(rates['verified_quote_error_rate'])} |",
                f"| Evidence Discrepancy Rate (`http_status_changed`) | {_md_pct(rates['evidence_discrepancy_rate'])} (đổi mã: {hcb['http_status_changed']} · giữ nguyên: {hcb['http_status_unchanged']} · không đối chiếu được: {hcb['http_not_comparable']}) |",
                f"| Post-Check Override Rate | {_md_pct(rates['post_check_override_rate'])} ({pc['total_changed_in_matched']}/{len(rows)}) |",
                f"| Hậu kiểm chuyển kết luận SAI → Uncertain (ngăn sai) | {pc['changed_wrong_to_uncertain']} |",
                f"| Hậu kiểm chuyển kết luận ĐÚNG → Uncertain (hạ nhầm) | {pc['changed_right_to_uncertain']} |",
                f"| Suy luận độc lập / Tái sử dụng kết quả (toàn báo cáo) | {rb['independent_inference_count']} độc lập · {rb['reused_count']} tái sử dụng (khác tiêu đề: {rb['reuse_cross_title_count']}) |",
                f"| Lỗi LLM gốc / Lỗi lan truyền do tái sử dụng | {rb['root_llm_errors']} lỗi gốc · {rb['all_reused_llm_errors']} ca tái sử dụng sai, trong đó {rb['propagated_reuse_llm_errors']} ca trùng lỗi nguồn |",
                f"| Lỗi kỹ thuật Pha 3 / Chủ động bỏ qua LLM | {rates['technical_error_count']} lỗi kỹ thuật · {rates['skipped_llm_count']} bỏ qua LLM |",
                f"| Pha 5 CAPEC / RAG Citation Coverage (trên các khuyến nghị đã có) | CAPEC {_md_pct(s5['advisor_capec_coverage'])} ({s5['advisor_capec_present_count']}/{s5['advisor_total_count']}) · RAG {_md_pct(s5['advisor_rag_coverage'])} ({s5['advisor_rag_citations_present_count']}/{s5['advisor_total_count']}) |",
                f"| Pha 5 RAG trên lỗ hổng thật (`GT=TP`) / Khuyến nghị dư cho cảnh báo giả (`GT=FP`) | RAG trên GT=TP: {_md_pct(s5['rag_coverage_on_gt_tp'])} ({s5['rag_cited_on_gt_tp_count']}/{s5['remediations_on_gt_tp_count']}) · Khuyến nghị cho GT=FP: {s5['unnecessary_remediations_on_gt_fp_count']} |",
                f"| Tổng Token (Input / Output / Total) | {tok['input']:,} / {tok['output']:,} / {tok['total']:,} |",
                f"| Thời gian từng pha (Pha 1–2 / Pha 3 / Pha 4 / Pha 5 / End-to-End) | {tm.get('stage1_2_wall_sec', 0)}s / {tm.get('stage3_wall_sec', 0)}s / {tm.get('stage4_wall_sec', 0)}s / {tm.get('stage5_wall_sec', 0)}s / **{tm.get('end_to_end_wall_sec', report.summary.duration_sec)}s** |",
                "",
                "## 3. Phân bố Lỗi LLM ban đầu theo Độ tin cậy gốc (`confidence_error_breakdown`)",
                f"Chỉ tính quyết định TP/FP. Đã loại {audit['confidence_excluded_count']} ca chờ duyệt, bỏ qua hoặc lỗi kỹ thuật khỏi bảng này.",
                "",
                "| Độ tin cậy LLM gốc | Tổng ca | Số ca LLM sai | Tỷ lệ sai |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for tier, bucket in conf_breakdown.items():
            md_lines.append(f"| `{tier}` | {bucket['total']} | {bucket['llm_errors']} | {_md_pct(bucket['error_rate'])} |")
        if missing_rows:
            md_lines.append(
                f"| `Không rõ (mất dữ liệu gốc)` | {len(missing_rows)} | {missing_errs} | {_md_pct(missing_rate)} |"
            )

        mixed_sum = audit.get("mixed_alert_summary", {})
        if mixed_sum.get("total_mixed_groups", 0) > 0:
            md_lines.extend(
                [
                    "",
                    f"## 4. Đánh giá Nhóm Cảnh báo Hỗn hợp (Mixed Alert — {mixed_sum['total_mixed_groups']} nhóm / {mixed_sum['total_mixed_cases']} case)",
                    "",
                    "| Giai đoạn | Instance Accuracy | Exact Group Accuracy | Nhóm tách đúng ≥1 TP & ≥1 FP | Nhóm xuất hiện cả TP & FP | Group Coverage |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for stage_lbl, key in (
                ("Trước hậu kiểm (LLM)", "before_post_check"),
                ("Sau hậu kiểm (Final)", "after_post_check"),
            ):
                ms = mixed_sum[key]
                md_lines.append(
                    f"| {stage_lbl} | {_md_pct(ms['instance_accuracy'])} ({ms['correct_cases']}/{ms['total_mixed_cases']}) | "
                    f"{_md_pct(ms['exact_group_accuracy'])} ({ms['exact_groups']}/{ms['total_mixed_groups']}) | "
                    f"{ms['both_tp_fp_correct_groups']}/{ms['total_mixed_groups']} | "
                    f"{ms['both_tp_fp_predicted_groups']}/{ms['total_mixed_groups']} | "
                    f"{_md_pct(ms['group_coverage'])} |"
                )
            with (out_dir / "mixed_alert_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "alert_group_id",
                        "rule_id",
                        "title",
                        "total_cases",
                        "gt_tp",
                        "gt_fp",
                        "llm_correct",
                        "final_correct",
                        "final_uncertain",
                    ],
                )
                writer.writeheader()
                for g_row in mixed_sum.get("per_group", []):
                    writer.writerow(g_row)

        cons_aud = audit.get("consistency_audit", {})
        with (out_dir / "consistency_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "divergence_category",
                    "rule_id",
                    "title",
                    "vuln_class",
                    "media_type",
                    "status_code",
                    "case_id",
                    "ground_truth",
                    "normalized_path",
                    "body_length",
                    "llm_verdict",
                    "final_verdict",
                    "llm_confidence",
                    "reused_from_case_id",
                    "reasoning_excerpt",
                ]
            )
            for grp in cons_aud.get("conflicts", []):
                for c_item in grp.get("cases", []):
                    writer.writerow(
                        [
                            grp.get("divergence_category", ""),
                            grp["rule_id"],
                            grp["title"],
                            grp["vuln_class"],
                            grp["media_type"],
                            grp["status_code"],
                            c_item["case_id"],
                            c_item.get("ground_truth", ""),
                            c_item["normalized_path"],
                            c_item["body_length"],
                            c_item["llm_verdict"],
                            c_item["final_verdict"],
                            c_item["llm_confidence"],
                            c_item["reused_from_case_id"],
                            c_item["reasoning_excerpt"],
                        ]
                    )

        # Independent human review templates for RAG Citation Relevance & SSVC Expert Agreement
        with (out_dir / "rag_relevance_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "dataset_id",
                    "case_id",
                    "rule_id",
                    "title",
                    "primary_cwe",
                    "ground_truth",
                    "final_verdict",
                    "chunk_id",
                    "source_kb",
                    "section_title",
                    "retrieval_score",
                    "remediation_summary_excerpt",
                    "human_relevance_label",
                    "human_faithfulness_label",
                    "human_reviewer",
                    "review_note",
                ]
            )
            for item in all_items:
                rem = item.remediation
                if rem is None or not rem.validated_citations:
                    continue
                cid = item.case.case_id
                ds_val = item.case.dataset_id or report.summary.dataset_id
                for cite in rem.validated_citations:
                    writer.writerow(
                        [
                            _comparison_text(ds_val),
                            _comparison_text(cid),
                            _comparison_text(item.case.rule_id),
                            _comparison_text(item.case.title),
                            _comparison_text(item.case.primary_cwe or ""),
                            matched_gt.get(cid, ""),
                            item.verdict.final_verdict,
                            _comparison_text(cite.chunk_id),
                            cite.source_kb,
                            _comparison_text(cite.section_title),
                            cite.retrieval_score,
                            _comparison_text(rem.summary)[:260],
                            "",
                            "",
                            "",
                            "",
                        ]
                    )

        with (out_dir / "ssvc_expert_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "dataset_id",
                    "case_id",
                    "rule_id",
                    "title",
                    "primary_cwe",
                    "ground_truth",
                    "final_verdict",
                    "cvss_vector_source",
                    "cvss_base_score",
                    "cvss_env_score",
                    "ssvc_exploitation",
                    "ssvc_automatable",
                    "ssvc_technical_impact",
                    "ssvc_mission_wellbeing",
                    "system_ssvc_decision",
                    "expert_ssvc_decision",
                    "expert_agrees",
                    "human_reviewer",
                    "review_note",
                ]
            )
            for item in report.verified_tp_findings:
                cid = item.case.case_id
                ds_val = item.case.dataset_id or report.summary.dataset_id
                rsk = item.risk
                vec_src = rsk.cvss_trace.vector_source if rsk.cvss_trace else ""
                writer.writerow(
                    [
                        _comparison_text(ds_val),
                        _comparison_text(cid),
                        _comparison_text(item.case.rule_id),
                        _comparison_text(item.case.title),
                        _comparison_text(item.case.primary_cwe or ""),
                        matched_gt.get(cid, ""),
                        item.verdict.final_verdict,
                        vec_src,
                        rsk.cvss_base_score,
                        rsk.cvss_env_score,
                        rsk.ssvc_inputs.exploitation,
                        rsk.ssvc_inputs.automatable,
                        rsk.ssvc_inputs.technical_impact,
                        rsk.ssvc_inputs.mission_wellbeing,
                        rsk.ssvc_decision,
                        "",
                        "",
                        "",
                        "",
                    ]
                )

        md_lines.extend(
            [
                "",
                "## 5. Kiểm toán Tính nhất quán giữa các mẫu tương đồng (Chỉ đọc — không tự đổi nhãn)",
                "",
                (
                    f"- Tổng nhóm điều kiện kỹ thuật: `{cons_aud.get('total_equivalence_groups', 0)}` "
                    f"(nhóm ≥2 case: `{cons_aud.get('multi_case_groups', 0)}`) · "
                    f"Nhóm có xung đột LLM: **`{cons_aud.get('conflicting_llm_groups', 0)}`** · "
                    f"Nhóm có xung đột Final: **`{cons_aud.get('conflicting_final_groups', 0)}`** "
                    f"(GT hỗn hợp hợp lệ: `{cons_aud.get('mixed_ground_truth_groups', 0)}` · "
                    f"Chỉ phân kỳ hậu kiểm: `{cons_aud.get('post_check_only_divergence_groups', 0)}` · "
                    f"LLM phân kỳ trên GT đồng nhất: **`{cons_aud.get('llm_divergence_on_uniform_gt_groups', 0)}`**)"
                ),
            ]
        )
        if cons_aud.get("conflicts"):
            md_lines.extend(
                [
                    "",
                    "| Phân loại | Rule | Tiêu đề | Media Type | HTTP | Số ca | Phân bố GT | Phân bố LLM | Phân bố Final |",
                    "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |",
                ]
            )
            for grp in cons_aud["conflicts"]:
                md_lines.append(
                    f"| `{grp.get('divergence_category', '')}` | `{grp['rule_id']}` | {grp['title']} | "
                    f"`{grp['media_type']}` | {grp['status_code']} | {grp['case_count']} | "
                    f"`{grp.get('ground_truth_distribution', {})}` | `{grp['llm_verdict_distribution']}` | "
                    f"`{grp['final_verdict_distribution']}` |"
                )

        (out_dir / "offline_eval_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary


def compute_config_metrics(
    config_name: str,
    ground_truth: Mapping[str, str],
    predictions: Mapping[str, str],
) -> ConfigEvalMetrics:
    """Compute FRR, TP-Loss, TPR, Precision, F1 matching Chapter 1 Equations (1.10)-(1.12).

    Conservative VA cascade convention (Sun et al., 2026):
    - Predicted 'TP' or 'Uncertain' -> retained in analyst queue (y_i = 0, NOT filtered as FP).
    - Predicted 'FP'                -> suppressed (y_i = 1, filtered as FP).
    All evaluated cases require an explicit prediction, including the raw baseline.
    """
    if not ground_truth:
        raise ValueError("Không có case trong phạm vi tính điểm.")
    missing = set(ground_truth) - set(predictions)
    extra = set(predictions) - set(ground_truth)
    if missing or extra:
        raise ValueError(f"{config_name} thiếu {len(missing)} và thừa {len(extra)} mã case.")
    tp = fp = tn = fn = 0
    gt_tp = gt_fp = 0
    uncertain_cnt = 0
    dec_tp = dec_fp = dec_tn = dec_fn = 0

    for cid, gt_label in ground_truth.items():
        gt = _normalize_gt_label(gt_label)
        if gt == "TP":
            gt_tp += 1
        else:
            gt_fp += 1

        pred = (predictions[cid] or "").strip().upper()
        if pred not in {"TP", "FP", "UNCERTAIN"}:
            raise ValueError(f"{config_name} có dự đoán không hợp lệ cho {cid}.")
        is_suppressed = pred == "FP"
        if pred == "UNCERTAIN":
            uncertain_cnt += 1
        else:
            if gt == "TP":
                if pred == "TP":
                    dec_tp += 1
                else:
                    dec_fn += 1
            else:
                if pred == "TP":
                    dec_fp += 1
                else:
                    dec_tn += 1

        if gt == "TP":
            if is_suppressed:
                fn += 1
            else:
                tp += 1
        else:
            if is_suppressed:
                tn += 1
            else:
                fp += 1

    # Undefined denominators return None (displayed as N/A) instead of misleading 0.0
    # Equation (1.10): FRR = TN / (TN + FP)
    frr = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None
    # Equation (1.11): TP-Loss = FN / (TP + FN) and TPR = TP / (TP + FN)
    tp_loss = round(fn / (tp + fn), 4) if (tp + fn) > 0 else None
    tpr = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    # Equation (1.12): Precision & F1-score (Conservative Cascade)
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    f1 = (
        round(2.0 * (tp / (tp + fp)) * (tp / (tp + fn)) / ((tp / (tp + fp)) + (tp / (tp + fn))), 4)
        if (tp + fp) > 0 and (tp + fn) > 0 and tp > 0
        else (0.0 if (tp + fp) > 0 and (tp + fn) > 0 else None)
    )

    total = len(ground_truth)
    decided_cnt = total - uncertain_cnt
    coverage = round(decided_cnt / total, 4) if total > 0 else 0.0
    uncertain_rate = round(uncertain_cnt / total, 4) if total > 0 else 0.0
    dec_prec = round(dec_tp / (dec_tp + dec_fp), 4) if (dec_tp + dec_fp) > 0 else None
    dec_rec = round(dec_tp / (dec_tp + dec_fn), 4) if (dec_tp + dec_fn) > 0 else None
    dec_f1 = (
        round(2 * dec_tp / (2 * dec_tp + dec_fp + dec_fn), 4)
        if dec_prec is not None and dec_rec is not None else None
    )
    correct_dec_cnt = dec_tp + dec_tn
    correct_dec_rate = round(correct_dec_cnt / total, 4) if total > 0 else None

    return ConfigEvalMetrics(
        config_name=config_name,
        total_cases=total,
        gt_tp_count=gt_tp,
        gt_fp_count=gt_fp,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        frr=frr,
        tp_loss=tp_loss,
        tpr=tpr,
        precision=precision,
        f1=f1,
        uncertain_count=uncertain_cnt,
        decided_count=decided_cnt,
        coverage=coverage,
        uncertain_rate=uncertain_rate,
        decided_precision=dec_prec,
        decided_recall=dec_rec,
        decided_f1=dec_f1,
        correct_decisions_count=correct_dec_cnt,
        correct_decisions_rate=correct_dec_rate,
    )


def plot_frr_tpr_tradeoff(
    metrics_list: list[ConfigEvalMetrics],
    output_path: str | Path,
) -> Path:
    """Render FRR vs TPR trade-off scatter/line chart for the 4 benchmark configurations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=160)
    palette = ["#64748b", "#d97706", "#2563eb", "#059669"]
    markers = ["s", "^", "D", "o"]

    xs = [(m.frr or 0.0) * 100.0 for m in metrics_list]
    ys = [(m.tpr or 0.0) * 100.0 for m in metrics_list]

    if len(metrics_list) >= 2:
        ax.plot(xs, ys, linestyle="--", color="#94a3b8", linewidth=1.2, alpha=0.8, zorder=1)

    for idx, m in enumerate(metrics_list):
        x = (m.frr or 0.0) * 100.0
        y = (m.tpr or 0.0) * 100.0
        f1_lbl = f"{m.f1:.3f}" if m.f1 is not None else "N/A"
        frr_lbl = f"{m.frr * 100.0:.1f}%" if m.frr is not None else "N/A"
        tpr_lbl = f"{m.tpr * 100.0:.1f}%" if m.tpr is not None else "N/A"
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        ax.scatter(
            [x],
            [y],
            s=115,
            color=color,
            marker=marker,
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
            label=f"{m.config_name} (F1={f1_lbl})",
        )
        y_offsets = [-24, 12, -38, 24]
        offset_y = y_offsets[idx % len(y_offsets)] if y > 85.0 else (10 + (idx % 3) * 14)
        offset_x = -8 if x > 78.0 else 8
        ha = "right" if x > 78.0 else "left"
        ax.annotate(
            f"{m.config_name}\n(FRR={frr_lbl}, TPR={tpr_lbl})",
            xy=(x, y),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=8.5,
            ha=ha,
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": color, "alpha": 0.92},
        )

    ax.scatter([100.0], [100.0], s=140, marker="*", color="#16a34a", zorder=4, label="Ideal (100%, 100%)")
    ax.set_xlim(-5, 108)
    ax.set_ylim(-5, 108)
    ax.set_xlabel("False Positive Reduction Rate — FRR (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Positive Retention Rate — TPR / Recall (%)", fontsize=10, fontweight="bold")
    ax.set_title("WebVA-Agents (UPCEV): FRR vs. TPR Trade-off (4 Configurations)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def export_eval_csv(metrics_list: list[ConfigEvalMetrics], csv_path: str | Path) -> Path:
    """Export quantitative comparison metrics to CSV."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config_name",
        "total_cases",
        "gt_tp_count",
        "gt_fp_count",
        "tp",
        "fp",
        "tn",
        "fn",
        "frr",
        "tp_loss",
        "tpr",
        "precision",
        "f1",
        "uncertain_count",
        "decided_count",
        "coverage",
        "uncertain_rate",
        "decided_precision",
        "decided_recall",
        "decided_f1",
        "correct_decisions_count",
        "correct_decisions_rate",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics_list:
            row = {k: ("N/A" if v is None else v) for k, v in m.model_dump().items()}
            writer.writerow(row)
    return out


def _lookup_config_prediction(
    preds: Mapping[object, str],
    *,
    dataset_id: str,
    case_id: str,
    evidence_hash: str,
) -> str:
    """Resolve prediction via composite (dataset_id, case_id, evidence_hash) or (dataset_id, case_id) before plain case_id."""
    ds_raw = (dataset_id or "").strip()
    ds_low = ds_raw.casefold()
    evh = (evidence_hash or "").strip()
    for key in (
        (ds_raw, case_id, evh),
        (ds_low, case_id, evh),
        (ds_raw, case_id),
        (ds_low, case_id),
    ):
        if key in preds:
            return preds[key]
    return preds.get(case_id, "N/A")


def export_mixed_groups_comparison(
    gt_rows: list[dict[str, str]],
    config_runs: Mapping[str, Mapping[object, str]],
    csv_path: str | Path,
    *,
    dataset_id: str = "",
) -> Path | None:
    """Export case-by-case comparison across configs specifically for Mixed TP/FP Alert groups.

    Guards against cross-dataset case_id collisions by isolating dataset scope and supporting
    composite keys `(dataset_id, case_id)` / `(dataset_id, case_id, evidence_hash)`.
    """
    # Recompute after scope filtering. Stored flags can predate manual corrections.
    scope = (dataset_id or "").strip().casefold()
    labels: dict[tuple[str, str], set[str]] = {}
    eligible: list[tuple[tuple[str, str], dict[str, str], str]] = []
    seen_row_keys: set[tuple[str, str]] = set()
    datasets_seen: set[str] = set()

    for r in gt_rows:
        group = (r.get("alert_group_id") or "").strip()
        cid = (r.get("case_id") or "").strip()
        row_ds = (r.get("dataset_id") or "").strip()
        row_ds_low = row_ds.casefold()
        if not group or not cid:
            continue
        if scope and row_ds_low != scope:
            continue
        if "review_status" in r and (
            (r.get("review_status") or "").strip().upper() != "APPROVED"
            or not (r.get("human_reviewer") or "").strip()
            or not (r.get("human_rationale") or "").strip()
        ):
            continue
        raw = r.get("human_label") if "human_label" in r else (
            r.get("ground_truth") or r.get("gt_label") or r.get("label")
        )
        try:
            label = _normalize_gt_label(raw or "")
        except ValueError:
            continue
        comp_key = (row_ds_low, cid)
        if comp_key in seen_row_keys:
            raise ValueError(f"Trùng khóa (dataset_id, case_id) = ({row_ds or '-'}, {cid}) trong bảng Mixed Alert.")
        seen_row_keys.add(comp_key)
        datasets_seen.add(row_ds_low)
        key = (row_ds_low, group)
        labels.setdefault(key, set()).add(label)
        eligible.append((key, r, label))

    mixed_rows = [(r, label) for key, r, label in eligible if len(labels[key]) == 2]
    if not mixed_rows:
        return None

    has_plain_str_preds = any(
        any(isinstance(k, str) for k in run_map.keys())
        for run_map in config_runs.values()
    )
    if has_plain_str_preds and len(datasets_seen) > 1:
        raise ValueError(
            "Không thể đối chiếu Mixed Alert trên nhiều dataset khi dự đoán chỉ đánh khóa theo case_id; "
            "cần truyền dataset_id hoặc dùng khóa tổng hợp (dataset_id, case_id[, evidence_hash])."
        )

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_names = list(config_runs.keys())
    fieldnames = [
        "dataset_id",
        "evidence_hash",
        "alert_group_id",
        "rule_id",
        "title",
        "case_id",
        "uri",
        "ground_truth",
        *cfg_names,
    ]
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r, label in mixed_rows:
            cid = (r.get("case_id") or "").strip()
            row_ds = (r.get("dataset_id") or "").strip()
            row_evh = (r.get("evidence_hash") or "").strip()
            row_out: dict[str, str] = {
                "dataset_id": _comparison_text(row_ds),
                "evidence_hash": _comparison_text(row_evh),
                "alert_group_id": _comparison_text(r.get("alert_group_id", "")),
                "rule_id": _comparison_text(r.get("rule_id", "")),
                "title": _comparison_text(r.get("title", "")),
                "case_id": _comparison_text(cid),
                "uri": _comparison_text(r.get("uri", "")),
                "ground_truth": label,
            }
            for cname in cfg_names:
                row_out[cname] = _lookup_config_prediction(
                    config_runs[cname],
                    dataset_id=row_ds,
                    case_id=cid,
                    evidence_hash=row_evh,
                )
            writer.writerow(row_out)
    return out


def select_mixed_scope(rows, labels, dataset_id=""):
    """Never join predictions keyed only by case across datasets; verify composite (dataset_id, case_id, evidence_hash)."""
    scope = (dataset_id or "").strip().casefold()
    expected_evh: dict[tuple[str, str], str] = {}
    if isinstance(labels, ReviewLabels):
        for cid_r, _, ds_r, evh_r, _, _, _ in getattr(labels, "records", ()):
            if evh_r:
                expected_evh[(ds_r.strip().casefold(), cid_r.strip())] = evh_r.strip()

    selected = []
    keys = set()
    datasets = set()
    for row in rows:
        cid = (row.get("case_id") or "").strip()
        ds = (row.get("dataset_id") or "").strip().casefold()
        evh = (row.get("evidence_hash") or "").strip()
        if cid not in labels or (scope and ds != scope):
            continue
        if (ds, cid) in expected_evh and evh and expected_evh[(ds, cid)] != evh:
            raise ValueError(f"Sai lệch evidence_hash cho ({ds or '-'}, {cid}) khi lọc Mixed Alert.")
        datasets.add(ds)
        if len(datasets) > 1 or (ds, cid) in keys:
            raise ValueError("Cần chọn một dataset và mỗi case chỉ được xuất hiện một lần.")
        keys.add((ds, cid))
        selected.append(row)
    if scope and len(selected) != len(labels):
        raise ValueError("Thiếu case trong dataset đã chọn.")
    return selected


def evaluate_configurations(
    ground_truth: Mapping[str, str],
    config_runs: Mapping[str, Mapping[str, str]],
    *,
    output_dir: str | Path | None = None,
    ground_truth_path: str = "",
    dataset_id: str = "",
    include_raw_baseline: bool = True,
    excluded_informational_ids: list[str] | set[str] | None = None,
    full_ground_truth: Mapping[str, str] | None = None,
) -> EvalReport:
    """Evaluate 4 benchmark configurations against Ground Truth with full excluded-info provenance."""
    excl_ids = sorted({cid for cid in (excluded_informational_ids or []) if cid})
    excl_set = set(excl_ids)
    gt_ref = full_ground_truth if full_ground_truth is not None else ground_truth
    excl_breakdown: dict[str, int] = {}
    if excl_ids:
        tp_ex = sum(1 for cid in excl_ids if cid in gt_ref and _normalize_gt_label(gt_ref[cid]) == "TP")
        fp_ex = sum(1 for cid in excl_ids if cid in gt_ref and _normalize_gt_label(gt_ref[cid]) == "FP")
        excl_breakdown = {"TP": tp_ex, "FP": fp_ex}

    eval_gt = {cid: lbl for cid, lbl in ground_truth.items() if cid not in excl_set}

    metrics_list: list[ConfigEvalMetrics] = []
    if include_raw_baseline and "DAST thô" not in config_runs:
        raw_preds = {cid: "TP" for cid in eval_gt}
        metrics_list.append(compute_config_metrics("DAST thô", eval_gt, raw_preds))

    for name, preds in config_runs.items():
        metrics_list.append(compute_config_metrics(name, eval_gt, preds))

    plot_file: str | None = None
    mixed_file: str | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        export_eval_csv(metrics_list, out_dir / "eval_metrics.csv")
        png = plot_frr_tpr_tradeoff(metrics_list, out_dir / "frr_tpr_tradeoff.png")
        plot_file = str(png)

        if ground_truth_path and Path(ground_truth_path).exists():
            gt_rows = load_ground_truth_rows(ground_truth_path)
            gt_subset = select_mixed_scope(gt_rows, eval_gt, dataset_id)
            m_path = export_mixed_groups_comparison(
                gt_subset, config_runs, out_dir / "mixed_groups_comparison.csv", dataset_id=dataset_id
            )
            if m_path is not None:
                mixed_file = str(m_path)

        eval_report = EvalReport(
            ground_truth_path=ground_truth_path,
            excluded_informational_count=len(excl_ids),
            excluded_informational_ids=excl_ids,
            excluded_informational_gt_breakdown=excl_breakdown,
            configs=metrics_list,
            plot_path=plot_file,
            mixed_groups_csv_path=mixed_file,
        )
        (out_dir / "eval_report.json").write_text(
            eval_report.model_dump_json(indent=2), encoding="utf-8"
        )
        return eval_report

    return EvalReport(
        ground_truth_path=ground_truth_path,
        excluded_informational_count=len(excl_ids),
        excluded_informational_ids=excl_ids,
        excluded_informational_gt_breakdown=excl_breakdown,
        configs=metrics_list,
        plot_path=plot_file,
        mixed_groups_csv_path=mixed_file,
    )
