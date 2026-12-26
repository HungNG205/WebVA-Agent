"""Non-destructive, full-provenance checkpointing & historical run preservation for Stage 3 & Stage 5."""

from __future__ import annotations

import hashlib
import json
import shutil
from uuid import uuid4
from pathlib import Path
from typing import Any

from . import __version__
from .config import AssetProfile, OllamaConfig, RagConfig, RemediationConfig
from .redaction import redact_secrets, redact_structure
from .schemas import (
    CaseVerdict,
    GranularityMode,
    PromptStrategy,
    RemediationPlan,
    ReplayDiff,
    RiskAssessment,
    TargetCanary,
    VerificationCase,
)


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reserve_session(root: Path, resume_session: str | None = None) -> Path:
    """Never infer resume from matching inputs. Claim an empty output directory atomically."""
    root = root.resolve()
    marker = root / ".webva-session"
    if resume_session is not None:
        if (not resume_session or marker.is_symlink() or not marker.is_file()
                or marker.read_text(encoding="ascii").strip() != resume_session):
            raise ValueError("Session ID does not match this output directory")
        return root
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        root = root / ("session_" + uuid4().hex)
        root.mkdir()
    with (root / ".webva-session").open("x", encoding="ascii") as stream:
        stream.write(uuid4().hex)
    return root


def compute_asset_profile_sha256(asset_profile: AssetProfile) -> str:
    """Compute deterministic SHA-256 over the full AssetProfile affecting Stage 4 & Stage 5."""
    return _sha256_json(asset_profile.model_dump(mode="json"))


def compute_evidence_corpus_sha256(
    cases: list[VerificationCase],
    replay_diffs: dict[str, ReplayDiff],
    target_canaries: dict[str, TargetCanary] | None = None,
) -> str:
    """Compute deterministic SHA-256 of the actual Case + ReplayDiff + TargetCanary evidence entering LLM stages.

    Uses redacted text digests so live in-memory diffs and reloaded redacted cache diffs yield identical hashes,
    while any change in HTTP status, body content, timing confirmation, reflection, or auth context invalidates reuse.
    """
    case_entries = []
    for c in sorted(cases, key=lambda x: (x.dataset_id, x.case_id)):
        rd = replay_diffs.get(c.case_id)
        if rd is None:
            rd_entry: dict[str, Any] | None = None
        else:
            atk = rd.attack_snapshot
            base = rd.baseline_snapshot
            win_atk_h = hashlib.sha256(redact_secrets(rd.context_window_atk or atk.cleaned_body).encode("utf-8")).hexdigest()[:16]
            win_base_h = hashlib.sha256(redact_secrets(rd.context_window_base or base.cleaned_body).encode("utf-8")).hexdigest()[:16]
            rd_entry = {
                "src": rd.evidence_source,
                "st_a": atk.status_code,
                "st_b": base.status_code,
                "len_a": atk.body_length,
                "len_b": base.body_length,
                "err_a": bool(atk.error),
                "err_b": bool(base.error),
                "time_ok": bool(rd.timing_anomaly_confirmed),
                "refl": bool(rd.raw_reflection),
                "auth_ctx": rd.replay_auth_context,
                "auth_gate": bool(rd.auth_gate_blocked),
                "win_a": win_atk_h,
                "win_b": win_base_h,
            }
        case_entries.append(
            {
                "ds": c.dataset_id,
                "cid": c.case_id,
                "evh": c.evidence_hash,
                "trunc": bool(c.raw_response_truncated),
                "rd": rd_entry,
            }
        )
    canary_entries = [
        {
            "origin": k,
            "st": v.status_code,
            "len": v.body_length,
            "ct": v.content_type,
        }
        for k, v in sorted((target_canaries or {}).items())
    ]
    return _sha256_json({"cases": case_entries, "canaries": canary_entries})


def compute_stage3_4_tp_inputs_sha256(
    tp_cases: list[VerificationCase],
    verdicts: dict[str, CaseVerdict],
    risks: dict[str, RiskAssessment],
) -> str:
    """Compute SHA-256 of the verified TP findings and risk decisions entering Stage-5 Advisor."""
    items = []
    for c in sorted(tp_cases, key=lambda x: x.case_id):
        v = verdicts[c.case_id]
        r = risks[c.case_id]
        items.append(
            {
                "cid": c.case_id,
                "fv": v.final_verdict,
                "rc": hashlib.sha256(redact_secrets(v.root_cause or v.reasoning[:260]).encode("utf-8")).hexdigest()[:16],
                "ssvc": r.ssvc_decision,
                "env": r.cvss_env_score,
            }
        )
    return _sha256_json(items)


def build_stage3_checkpoint_meta(
    *,
    slug: str,
    dataset_id: str,
    granularity: GranularityMode,
    strategy: PromptStrategy,
    input_sha256: str,
    evidence_sha256: str,
    prompt_sha256: str,
    ollama_cfg: OllamaConfig,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Build complete compatibility contract for Stage-3 verdict checkpoints."""
    meta: dict[str, Any] = {
        "schema_v": 2,
        "code_version": __version__,
        "slug": slug,
        "dataset_id": dataset_id,
        "granularity": granularity,
        "strategy": strategy,
        "input_sha256": input_sha256,
        "evidence_sha256": evidence_sha256,
        "prompt_sha256": prompt_sha256,
        "model": ollama_cfg.model,
        "think": bool(ollama_cfg.think),
        "temperature": float(ollama_cfg.temperature),
        "seed": ollama_cfg.seed,
        "num_ctx": int(ollama_cfg.num_ctx),
        "verifier_max_output_tokens": int(ollama_cfg.verifier_max_output_tokens),
        "max_schema_retries": int(ollama_cfg.max_schema_retries),
        "max_quote_repair_retries": int(getattr(ollama_cfg, "max_quote_repair_retries", 0)),
        "enable_fingerprint_reuse": bool(getattr(ollama_cfg, "enable_fingerprint_reuse", True)),
        "strict_reuse_same_path": bool(getattr(ollama_cfg, "strict_reuse_same_path", True)),
        "max_cases": max_cases,
    }
    if getattr(ollama_cfg, "verifier_repeat_penalty", None) is not None:
        meta["verifier_repeat_penalty"] = float(ollama_cfg.verifier_repeat_penalty)  # type: ignore[arg-type]
    return meta


def build_stage5_checkpoint_meta(
    *,
    slug: str,
    dataset_id: str,
    input_sha256: str,
    evidence_sha256: str,
    prompt_sha256: str,
    advisor_prompt_sha256: str,
    kb_version: str,
    asset_profile: AssetProfile,
    project_id: str,
    project_revision: int,
    ollama_cfg: OllamaConfig,
    rag_cfg: RagConfig,
    rem_cfg: RemediationConfig,
    stage3_4_tp_inputs_sha256: str,
    waf_dynamic_active: bool,
) -> dict[str, Any]:
    """Build complete compatibility contract for Stage-5 remediation checkpoints."""
    meta: dict[str, Any] = {
        "schema_v": 2,
        "code_version": __version__,
        "slug": slug,
        "dataset_id": dataset_id,
        "input_sha256": input_sha256,
        "evidence_sha256": evidence_sha256,
        "prompt_sha256": prompt_sha256,
        "advisor_prompt_sha256": advisor_prompt_sha256,
        "kb_version": kb_version,
        "asset_profile_sha256": compute_asset_profile_sha256(asset_profile),
        "project_id": project_id,
        "project_revision": int(project_revision),
        "stage3_4_tp_inputs_sha256": stage3_4_tp_inputs_sha256,
        "model": ollama_cfg.model,
        "embedding_model": ollama_cfg.embedding_model,
        "temperature": float(ollama_cfg.temperature),
        "seed": ollama_cfg.seed,
        "num_ctx": int(ollama_cfg.num_ctx),
        "advisor_max_output_tokens": int(ollama_cfg.advisor_max_output_tokens),
        "max_schema_retries": int(ollama_cfg.max_schema_retries),
        "rag_config": rag_cfg.model_dump(mode="json"),
        "remediation_config": {
            "waf_rule_id_start": rem_cfg.waf_rule_id_start,
            "waf_rule_id_end": rem_cfg.waf_rule_id_end,
            "waf_default_safe_mode": bool(rem_cfg.waf_default_safe_mode),
            "max_waf_retries": int(rem_cfg.max_waf_retries),
            "waf_dynamic_verification": bool(rem_cfg.waf_dynamic_verification),
            "waf_dynamic_active": bool(waf_dynamic_active),
        },
    }
    if getattr(ollama_cfg, "advisor_repeat_penalty", None) is not None:
        meta["advisor_repeat_penalty"] = float(ollama_cfg.advisor_repeat_penalty)  # type: ignore[arg-type]
    return meta


def resolve_versioned_checkpoint_paths(
    ckpt_dir: Path,
    *,
    prefix: str,
    kind: str,
    expected_meta: dict[str, Any],
) -> tuple[Path, Path, str]:
    """Resolve non-destructive checkpoint paths keyed by 12-char metadata digest.

    NEVER deletes or overwrites prior checkpoint files when configuration, prompt, evidence,
    or asset profile changes. Reuses a legacy un-suffixed checkpoint ONLY if its saved metadata
    equals `expected_meta` 100%.
    """
    safe_meta = redact_structure(expected_meta)
    compat_key = _sha256_json(safe_meta)[:12]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    legacy_ckpt = ckpt_dir / f"{prefix}_{kind}.jsonl"
    legacy_meta = ckpt_dir / (f"{prefix}_meta.json" if kind == "verdicts" else f"{prefix}_{kind}_meta.json")
    if legacy_ckpt.is_file() and legacy_meta.is_file():
        try:
            saved_legacy = json.loads(legacy_meta.read_text(encoding="utf-8"))
        except Exception:
            saved_legacy = None
        if saved_legacy == safe_meta:
            return legacy_ckpt, legacy_meta, compat_key

    versioned_ckpt = ckpt_dir / f"{prefix}_{compat_key}_{kind}.jsonl"
    versioned_meta = ckpt_dir / f"{prefix}_{compat_key}_{kind}_meta.json"
    if not versioned_meta.is_file():
        versioned_meta.write_text(json.dumps(safe_meta, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return versioned_ckpt, versioned_meta, compat_key


def load_verdict_checkpoint(path: Path) -> dict[str, CaseVerdict]:
    """Load non-error CaseVerdict records from a version-matched JSONL checkpoint."""
    out: dict[str, CaseVerdict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            v = CaseVerdict.model_validate(obj["verdict"])
            if not v.has_technical_error:
                out[str(obj["key"])] = v
        except Exception:
            continue
    return out


def load_remediation_checkpoint(path: Path) -> dict[str, RemediationPlan | None]:
    """Load non-error RemediationPlan records from a version-matched JSONL checkpoint."""
    out: dict[str, RemediationPlan | None] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            raw_plan = obj.get("plan")
            if raw_plan is None:
                out[str(obj["case_id"])] = None
            else:
                plan = RemediationPlan.model_validate(raw_plan)
                if plan.generation_status != "error_confirmed":
                    out[str(obj["case_id"])] = plan
        except Exception:
            continue
    return out


def archive_existing_report_bundle(out_dir: Path, incoming_run_id: str) -> Path | None:
    """Preserve any pre-existing results.json/report.md/report.html in `out_dir/runs_archive/<old_run_id>/` before writing a new run."""
    existing_json = out_dir / "results.json"
    if not existing_json.is_file():
        return None
    try:
        raw = json.loads(existing_json.read_text(encoding="utf-8"))
        summary = raw.get("summary") or {}
        old_run_id = str(summary.get("run_id") or summary.get("report_id") or "").strip()
    except Exception:
        old_run_id = ""
    if not old_run_id:
        old_run_id = "legacy_" + hashlib.sha256(existing_json.read_bytes()).hexdigest()[:10]
    if old_run_id == incoming_run_id:
        return None
    safe_folder_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in old_run_id)
    archive_dir = out_dir / "runs_archive" / safe_folder_name
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("results.json", "report.md", "report.html"):
        src = out_dir / fname
        dst = archive_dir / fname
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
    return archive_dir


def persist_immutable_run_copy(out_dir: Path, run_id: str) -> Path:
    """Ensure every completed run has an immutable per-run directory copy for permanent multi-run history."""
    curr_json = out_dir / "results.json"
    # If out_dir is already a dedicated per-run folder under `.../runs/<uuid_or_run_id>`, no extra copy needed
    if out_dir.parent.name == "runs" and out_dir.name not in {"case_cev", "case_baseline", "alert_level"}:
        return curr_json.resolve()
    safe_folder_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in run_id)
    archive_dir = out_dir / "runs_archive" / safe_folder_name
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("results.json", "report.md", "report.html"):
        src = out_dir / fname
        if src.is_file():
            shutil.copy2(src, archive_dir / fname)
    return (archive_dir / "results.json").resolve()
