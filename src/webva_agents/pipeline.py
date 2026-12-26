"""End-to-end WebVA-Agents UPCEV + RAG-1 pipeline orchestrator."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .checkpointing import (
    reserve_session,
    archive_existing_report_bundle,
    build_stage3_checkpoint_meta,
    build_stage5_checkpoint_meta,
    compute_asset_profile_sha256,
    compute_evidence_corpus_sha256,
    compute_stage3_4_tp_inputs_sha256,
    load_remediation_checkpoint,
    load_verdict_checkpoint,
    persist_immutable_run_copy,
    resolve_versioned_checkpoint_paths,
)
from .config import WebVAConfig
from .ingestion import DisaggregationStats, ZapParser, derive_dataset_id, disaggregate_alerts_to_cases
from .projects import Registry
from .rag import HybridRetriever
from .redaction import redact_remediation_copy, redact_verdict_copy
from .remediation import ModSecurityDynamicTester, RemediationAdvisor
from .remediation.advisor import get_advisor_prompt_fingerprint
from .reporting import (
    assemble_report,
    build_run_provenance,
    compute_files_sha256,
    export_report_bundle,
    generate_run_id,
)
from .risk import CisaSsvcClassifier
from .schemas import (
    CaseVerdict,
    GranularityMode,
    PromptStrategy,
    RemediationPlan,
    ReplayDiff,
    StageTimingSummary,
    TargetCanary,
    VerificationCase,
    WebVAReport,
)
from .verification import (
    CaseLLMVerifier,
    LocalHttpReplayer,
    OllamaClient,
    get_prompt_fingerprint,
    load_canary_cache,
    load_replay_cache,
)

ProgressCallback = Callable[[int, int, str], None]


def discover_scan_files(scan_inputs: list[str | Path]) -> list[Path]:
    """Expand file/directory arguments into sorted ZAP scan paths via parser detection."""
    zap = ZapParser()
    found: list[Path] = []
    for raw in scan_inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() == ".json":
                    if zap.can_parse(child):
                        found.append(child)
        elif p.is_file():
            if not zap.can_parse(p):
                raise ValueError(f"Chỉ hỗ trợ báo cáo OWASP ZAP JSON: {p.name}")
            found.append(p)
        else:
            raise FileNotFoundError(f"Scan input path does not exist: {p}")
    return found


def resolve_index_dir(raw_index_dir: str | Path) -> Path:
    """Resolve Hybrid RAG index directory across CWD or package project root."""
    cand = Path(raw_index_dir)
    if cand.exists():
        return cand
    pkg_root = Path(__file__).resolve().parents[2]
    alt = pkg_root / raw_index_dir
    if alt.exists():
        return alt
    return cand


def _resolve_canary_cache_path(
    replay_cache_file: Path,
    canary_cache_path: str | Path | None = None,
) -> Path:
    """Resolve sidecar target_canary.json path beside replay_cache.json."""
    if canary_cache_path is not None:
        return Path(canary_cache_path)
    return replay_cache_file.parent / "target_canary.json"


class WebVAPipeline:
    """UPCEV + RAG-1 Pipeline: Ingestion (SARIF Split) -> Replay -> RAG-Free UPCEV Verifier -> CVSS/SSVC -> Stage-5 RAG Advisor -> Report."""

    def __init__(self, config: WebVAConfig | None = None) -> None:
        self.config = config or WebVAConfig()

    @staticmethod
    def _emit(cb: ProgressCallback | None, step: int, total: int, msg: str) -> None:
        if cb is not None:
            cb(step, total, msg)

    def ingest_cases(
        self,
        scan_inputs: list[str | Path],
    ) -> tuple[list[VerificationCase], DisaggregationStats, list[str]]:
        """Parse ZAP logs, disaggregate to atomic Cases, and apply scope & path filters."""
        files = discover_scan_files(scan_inputs)
        if not files:
            raise ValueError("Không tìm thấy báo cáo OWASP ZAP JSON.")
        cases, stats = disaggregate_alerts_to_cases(files, self.config.target)
        # Downstream tables are keyed by case_id. Never silently overwrite a second input.
        ids = [c.case_id for c in (*cases, *stats.informational_observations)]
        if len(ids) != len(set(ids)):
            raise ValueError("Trùng case_id trong đầu vào. Hãy tách các tập log trước khi đánh giá.")
        sources = sorted({c.source_tool for c in cases}) or ["owasp_zap"]
        return cases, stats, sources

    def replay_only(
        self,
        scan_inputs: list[str | Path],
        *,
        cache_path: str | Path | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[list[VerificationCase], dict[str, ReplayDiff]]:
        """Execute local HTTP Replay for actionable Cases and persist replay_cache.json."""
        self._emit(progress_cb, 1, 2, "Phân rã log DAST thành các Case độc lập...")
        cases, _, _ = self.ingest_cases(scan_inputs)
        target_cache = Path(cache_path or self.config.replay.cache_path)
        if target_cache.exists() or _resolve_canary_cache_path(target_cache).exists():
            raise FileExistsError("Choose an empty cache location to preserve previous evidence")

        self._emit(progress_cb, 2, 2, f"Thực thi Local HTTP Replay cho {len(cases)} Case...")
        with LocalHttpReplayer(
            target_config=self.config.target,
            replay_config=self.config.replay,
        ) as replayer:
            diffs = replayer.replay_all(cases, cache_path=target_cache, use_cache=True)
            replayer.probe_canaries_for_cases(
                cases,
                cache_path=_resolve_canary_cache_path(target_cache),
                use_cache=True,
            )
        return cases, diffs

    def run(
        self,
        scan_inputs: list[str | Path],
        output_dir: str | Path,
        *,
        granularity_mode: GranularityMode = "case_level",
        prompt_strategy: PromptStrategy = "cev_prompt",
        replay_cache_path: str | Path | None = None,
        canary_cache_path: str | Path | None = None,
        skip_replay: bool = False,
        skip_llm: bool = False,
        skip_remediation: bool = False,
        enable_checkpoints: bool = True,
        resume_session: str | None = None,
        project_id: str = "",
        project_revision: int = 0,
        registry_root: str | Path | None = None,
        max_cases: int | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[WebVAReport, dict[str, Path]]:
        """Run full 5-stage WebVA-Agents UPCEV + RAG-1 pipeline and export results.json, report.md, report.html."""
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        out_dir = reserve_session(Path(output_dir), resume_session)
        if not skip_replay or resume_session is not None:
            # A fresh run never reads seed files, even if a stale UI value is present.
            replay_cache_path = canary_cache_path = None

        # Stage 1: Ingestion, Disaggregation & SARIF 2.1.0 Informational Partitioning
        self._emit(progress_cb, 1, 5, "Bước 1/5: Phân rã log ZAP (Alert -> Case) & tách SARIF Informational...")
        scan_files = discover_scan_files(scan_inputs)
        dataset_id = derive_dataset_id(scan_files)
        cases, stats, scan_sources = self.ingest_cases(scan_files)
        if max_cases is not None and max_cases > 0:
            cases = cases[:max_cases]

        # Stage 2: Local HTTP Replay (or load replay_cache.json)
        self._emit(
            progress_cb,
            2,
            5,
            f"Bước 2/5: Đối chiếu HTTP Replay (R_atk vs R_base) cho {len(cases)} Case...",
        )
        read_cache_file = Path(replay_cache_path) if replay_cache_path else (out_dir / "replay_cache.json")
        read_canary_file = _resolve_canary_cache_path(read_cache_file, canary_cache_path)
        write_cache_file = out_dir / "replay_cache.json"
        write_canary_file = out_dir / "target_canary.json"
        replay_diffs: dict[str, ReplayDiff] = {}
        target_canaries: dict[str, TargetCanary] = {}
        if read_cache_file.exists():
            replay_diffs = load_replay_cache(
                read_cache_file,
                cases=cases,
                target_config=self.config.target,
                replay_config=self.config.replay,
            )
        if read_canary_file.exists():
            target_canaries = load_canary_cache(read_canary_file)

        if not skip_replay and self.config.replay.enabled and cases:
            with LocalHttpReplayer(
                target_config=self.config.target,
                replay_config=self.config.replay,
            ) as replayer:
                replay_diffs = replayer.replay_all(
                    cases,
                    cache_path=read_cache_file,
                    write_cache_path=write_cache_file,
                    use_cache=True,
                )
                target_canaries = replayer.probe_canaries_for_cases(
                    cases,
                    cache_path=read_canary_file,
                    write_cache_path=write_canary_file,
                    use_cache=True,
                )
        stage1_2_wall = time.perf_counter() - t0

        # Stage 3: RAG-Free UPCEV LLM Verification (+ Response Fingerprint Reuse in case_level)
        self._emit(
            progress_cb,
            3,
            5,
            f"Bước 3/5: Thẩm định UPCEV thuần bằng chứng HTTP ({granularity_mode} / {prompt_strategy})...",
        )
        verdicts: dict[str, CaseVerdict] = {}
        remediations: dict[str, RemediationPlan | None] = {}
        risks = {}
        stage3_wall = 0.0
        stage4_wall = 0.0
        stage5_wall = 0.0

        ollama = OllamaClient(self.config.ollama)
        retriever: HybridRetriever | None = None
        dynamic_tester: ModSecurityDynamicTester | None = None
        from .reporting.assembler import compute_kb_version

        idx_dir = resolve_index_dir(self.config.rag.index_dir)
        kb_ver = compute_kb_version(idx_dir)
        input_sha = compute_files_sha256(scan_files)
        evidence_sha = compute_evidence_corpus_sha256(cases, replay_diffs, target_canaries)
        asset_sha = compute_asset_profile_sha256(self.config.asset_profile)
        config_slug = f"{granularity_mode}_{prompt_strategy}"
        ckpt_dir = out_dir / "checkpoints"
        ckpt_lock = threading.Lock()
        resumed_s3 = False
        resumed_s5 = False
        prior_llm_ms = 0.0
        s3_ckpt_key = ""
        s5_ckpt_key = ""

        try:
            t_s3 = time.perf_counter()
            if skip_llm:
                for case in cases:
                    verdicts[case.case_id] = CaseVerdict(
                        case_id=case.case_id,
                        dataset_id=case.dataset_id,
                        evidence_hash=case.evidence_hash,
                        alert_group_id=case.alert_group_id,
                        granularity_mode=granularity_mode,
                        prompt_strategy=prompt_strategy,
                        llm_verdict="Uncertain",
                        final_verdict="Uncertain",
                        confidence="Low",
                        llm_confidence=None,
                        evidence_quote="",
                        evidence_quote_verified=False,
                        evidence_quote_note="Skipped LLM (--skip-llm).",
                        technical_error=None,
                        uncertain_category="skipped",
                        reasoning="Bỏ qua suy luận LLM (--skip-llm); giữ trạng thái Uncertain chờ kiểm chứng.",
                        model_name="skip-llm",
                    )
            else:
                v_ckpt = ckpt_dir / f"{config_slug}_verdicts.jsonl"
                pre_v: dict[str, CaseVerdict] = {}
                if enable_checkpoints:
                    s3_meta = build_stage3_checkpoint_meta(
                        slug=config_slug,
                        dataset_id=dataset_id,
                        granularity=granularity_mode,
                        strategy=prompt_strategy,
                        input_sha256=input_sha,
                        evidence_sha256=evidence_sha,
                        prompt_sha256=get_prompt_fingerprint(prompt_strategy),
                        ollama_cfg=self.config.ollama,
                        max_cases=max_cases,
                    )
                    v_ckpt, _, s3_ckpt_key = resolve_versioned_checkpoint_paths(
                        ckpt_dir, prefix=config_slug, kind="verdicts", expected_meta=s3_meta
                    )
                    pre_v = load_verdict_checkpoint(v_ckpt)
                    resumed_s3 = bool(len(pre_v) > 0)
                    prior_llm_ms += sum((vv.total_duration_ms or vv.latency_ms) for vv in pre_v.values() if vv.reused_from_case_id is None)

                def _on_v(key: str, v: CaseVerdict) -> None:
                    if not enable_checkpoints:
                        return
                    safe_v = redact_verdict_copy(v)
                    with ckpt_lock:
                        v_ckpt.parent.mkdir(parents=True, exist_ok=True)
                        with v_ckpt.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({"key": key, "verdict": safe_v.model_dump(mode="json")}, ensure_ascii=False) + "\n")
                            fh.flush()

                verifier = CaseLLMVerifier(ollama_client=ollama)
                verdicts = verifier.verify_batch(
                    cases,
                    replay_diffs=replay_diffs,
                    strategy=prompt_strategy,
                    granularity_mode=granularity_mode,
                    max_workers=self.config.ollama.concurrency,
                    preloaded_verdicts=pre_v,
                    on_verdict=_on_v if enable_checkpoints else None,
                    target_canaries=target_canaries,
                )
            stage3_wall = time.perf_counter() - t_s3

            # Stage 4: CVSS v3.1 Environmental & CISA SSVC v2.0 Risk Prioritization
            self._emit(progress_cb, 4, 5, "Bước 4/5: Tính CVSS v3.1 Environmental & CISA SSVC v2.0...")
            t_s4 = time.perf_counter()
            classifier = CisaSsvcClassifier()
            risks = classifier.assess_and_rank(
                cases=cases,
                verdicts=verdicts,
                asset_profile=self.config.asset_profile,
            )
            stage4_wall = time.perf_counter() - t_s4

            # Stage 5: Hybrid RAG Context Enrichment & Remediation Advisor ONLY for Config 4 verified TP Cases
            self._emit(progress_cb, 5, 5, "Bước 5/5: Chạy Hybrid RAG làm giàu ngữ cảnh, đề xuất vá & luật WAF cho Case TP...")
            t_s5 = time.perf_counter()
            is_flagship = granularity_mode == "case_level" and prompt_strategy == "cev_prompt"
            if not skip_llm and not skip_remediation and is_flagship:
                tp_cases = [
                    c for c in cases if verdicts[c.case_id].final_verdict == "TP" and not risks[c.case_id].is_suppressed
                ]
                if tp_cases and self.config.remediation.waf_dynamic_verification:
                    cand_tester = ModSecurityDynamicTester(
                        sandbox_url=self.config.remediation.waf_sandbox_url,
                        rules_path=self.config.remediation.waf_sandbox_rules_path,
                        container_name=self.config.remediation.waf_sandbox_container,
                        block_status=self.config.remediation.waf_sandbox_block_status,
                    )
                    if cand_tester.is_available():
                        dynamic_tester = cand_tester
                    else:
                        cand_tester.close()

                r_ckpt = ckpt_dir / f"{config_slug}_remediations.jsonl"
                pre_r: dict[str, RemediationPlan | None] = {}
                if enable_checkpoints:
                    tp_inputs_sha = compute_stage3_4_tp_inputs_sha256(tp_cases, verdicts, risks)
                    s5_meta = build_stage5_checkpoint_meta(
                        slug=config_slug,
                        dataset_id=dataset_id,
                        input_sha256=input_sha,
                        evidence_sha256=evidence_sha,
                        prompt_sha256=get_prompt_fingerprint(prompt_strategy),
                        advisor_prompt_sha256=get_advisor_prompt_fingerprint(),
                        kb_version=kb_ver,
                        asset_profile=self.config.asset_profile,
                        project_id=project_id,
                        project_revision=project_revision,
                        ollama_cfg=self.config.ollama,
                        rag_cfg=self.config.rag,
                        rem_cfg=self.config.remediation,
                        stage3_4_tp_inputs_sha256=tp_inputs_sha,
                        waf_dynamic_active=dynamic_tester is not None,
                    )
                    r_ckpt, _, s5_ckpt_key = resolve_versioned_checkpoint_paths(
                        ckpt_dir, prefix=config_slug, kind="remediations", expected_meta=s5_meta
                    )
                    pre_r = load_remediation_checkpoint(r_ckpt)
                    resumed_s5 = bool(len(pre_r) > 0)
                    prior_llm_ms += sum(((pp.total_duration_ms or pp.latency_ms) if pp else 0.0) for pp in pre_r.values())

                def _on_r(cid: str, plan: RemediationPlan | None) -> None:
                    if not enable_checkpoints:
                        return
                    safe_p = redact_remediation_copy(plan)
                    with ckpt_lock:
                        r_ckpt.parent.mkdir(parents=True, exist_ok=True)
                        with r_ckpt.open("a", encoding="utf-8") as fh:
                            fh.write(
                                json.dumps(
                                    {"case_id": cid, "plan": None if safe_p is None else safe_p.model_dump(mode="json")},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            fh.flush()

                if tp_cases:
                    if (idx_dir / "kb_metadata.sqlite").exists():
                        embed_fn = (lambda q: ollama.embed([q])[0]) if ollama.is_available() else None
                        retriever = HybridRetriever(idx_dir, config=self.config.rag, embed_query_fn=embed_fn)

                    advisor = RemediationAdvisor(
                        ollama_client=ollama,
                        retriever=retriever,
                        config=self.config.remediation,
                        rag_top_k=self.config.rag.remediation_top_k,
                        dynamic_tester=dynamic_tester,
                    )
                    remediations = advisor.generate_batch(
                        tp_cases,
                        verdicts=verdicts,
                        risks=risks,
                        asset_profile=self.config.asset_profile,
                        max_workers=self.config.ollama.concurrency,
                        preloaded_plans=pre_r,
                        on_plan=_on_r if enable_checkpoints else None,
                        replay_diffs=replay_diffs,
                        auth_headers=self.config.target.auth_headers,
                        cookies=self.config.target.cookies,
                    )
            stage5_wall = time.perf_counter() - t_s5
        finally:
            if dynamic_tester is not None:
                dynamic_tester.close()
            if retriever is not None:
                retriever.close()
            ollama.close()

        completed_at = datetime.now(timezone.utc).isoformat()
        end_to_end_wall = time.perf_counter() - t0
        resumed_any = resumed_s3 or resumed_s5
        total_llm_ms = sum((vv.total_duration_ms or vv.latency_ms) for vv in verdicts.values() if vv.reused_from_case_id is None and not vv.skipped_llm)
        total_llm_ms += sum(((pp.total_duration_ms or pp.latency_ms) if pp else 0.0) for pp in remediations.values())
        prior_sec = round(prior_llm_ms / 1000.0, 3)
        tot_llm_sec = round(total_llm_ms / 1000.0, 3)
        curr_llm_sec = round(max(0.0, tot_llm_sec - prior_sec), 3)
        run_id = generate_run_id(dataset_id, config_slug, started_at)
        report_id = f"WEBVA-{dataset_id.upper()}-{config_slug.upper()}"
        timing = StageTimingSummary(
            stage1_2_wall_sec=round(stage1_2_wall, 3),
            stage3_wall_sec=round(stage3_wall, 3),
            stage4_wall_sec=round(stage4_wall, 3),
            stage5_wall_sec=round(stage5_wall, 3),
            end_to_end_wall_sec=round(end_to_end_wall, 3),
            total_llm_duration_sec=tot_llm_sec,
            current_session_llm_duration_sec=curr_llm_sec,
            prior_checkpoint_llm_duration_sec=prior_sec,
            resumed_from_checkpoint=resumed_any,
        )
        provenance = build_run_provenance(
            run_id=run_id,
            dataset_id=dataset_id,
            config=self.config,
            input_paths=scan_files,
            prompt_sha256=get_prompt_fingerprint(prompt_strategy),
            started_at=started_at,
            completed_at=completed_at,
            resumed_from_checkpoint=resumed_any,
            kb_version=kb_ver,
            evidence_sha256=evidence_sha,
            asset_profile_sha256=asset_sha,
            stage3_checkpoint_key=s3_ckpt_key,
            stage5_checkpoint_key=s5_ckpt_key,
        )
        report = assemble_report(
            report_id=report_id,
            run_id=run_id,
            dataset_id=dataset_id,
            project_id=project_id,
            project_revision=project_revision,
            target_base_url=self.config.target.target_base_url,
            asset_profile=self.config.asset_profile,
            granularity_mode=granularity_mode,
            prompt_strategy=prompt_strategy,
            llm_model="skip-llm" if skip_llm else self.config.ollama.model,
            scan_sources=scan_sources,
            raw_alert_count=stats.raw_alert_count,
            raw_case_count=stats.raw_case_count,
            dropped_out_of_scope_count=stats.dropped_out_of_scope_count,
            dropped_excluded_path_count=stats.dropped_excluded_path_count,
            informational_observations=stats.informational_observations,
            cases=cases,
            replay_diffs=replay_diffs,
            verdicts=verdicts,
            risks=risks,
            remediations=remediations,
            duration_sec=end_to_end_wall,
            timing=timing,
            provenance=provenance,
        )
        archive_existing_report_bundle(out_dir, run_id)
        artifacts = export_report_bundle(report, out_dir)
        immutable_report_path = persist_immutable_run_copy(out_dir, run_id)
        if project_id:
            reg_dir = Path(registry_root) if registry_root is not None else next(
                (p for p in (out_dir.resolve(), *out_dir.resolve().parents) if p.name.lower() == "output"),
                out_dir.resolve(),
            )
            Registry(reg_dir).register_run(
                run_id=report.summary.run_id,
                project_id=project_id,
                project_revision=project_revision,
                dataset_id=report.summary.dataset_id,
                report_path=immutable_report_path,
                run_status=report.summary.run_status,
                started_at=started_at,
                completed_at=completed_at,
            )
        return report, artifacts
