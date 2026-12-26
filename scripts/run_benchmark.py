"""Target-agnostic 4-configuration resumable UPCEV + RAG-1 benchmark runner (OWASP ZAP JSON)."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from webva_agents.checkpointing import (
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
from webva_agents.cli import apply_cli_auth_overrides
from webva_agents.config import WebVAConfig, load_config
from webva_agents.ingestion import derive_dataset_id, group_cases_by_alert
from webva_agents.pipeline import WebVAPipeline, discover_scan_files, resolve_index_dir
from webva_agents.projects import Project, Registry
from webva_agents.rag import HybridRetriever
from webva_agents.redaction import redact_remediation_copy, redact_secrets, redact_verdict_copy
from webva_agents.remediation import (
    ModSecurityDynamicTester,
    RemediationAdvisor,
    get_advisor_prompt_fingerprint,
)
from webva_agents.reporting.evaluator import match_review, load_ground_truth_flexible
from webva_agents.reporting import (
    assemble_report,
    build_run_provenance,
    compute_files_sha256,
    compute_kb_version,
    evaluate_configurations,
    export_report_bundle,
    extract_predictions_from_report,
    generate_run_id,
    load_ground_truth_csv,
)
from webva_agents.risk import CisaSsvcClassifier
from webva_agents.schemas import (
    CaseVerdict,
    GranularityMode,
    PromptStrategy,
    RemediationPlan,
    ReplayDiff,
    StageTimingSummary,
    TargetCanary,
    VerificationCase,
)
from webva_agents.verification import (
    CaseLLMVerifier,
    LocalHttpReplayer,
    OllamaClient,
    load_canary_cache,
    load_replay_cache,
)
from webva_agents.verification.llm_verifier import get_prompt_fingerprint

ALL_CONFIG_SPECS: list[tuple[str, str, GranularityMode, PromptStrategy]] = [
    ("alert_level", "Alert-Level", "alert_level", "baseline"),
    ("case_baseline", "Case-Level Baseline", "case_level", "baseline"),
    ("case_cev", "Case-Level + CEV-Prompt", "case_level", "cev_prompt"),
]


def _load_verdict_ckpt(path: Path) -> dict[str, CaseVerdict]:
    out: dict[str, CaseVerdict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            out[obj["key"]] = CaseVerdict.model_validate(obj["verdict"])
        except Exception:
            continue
    return out


_CKPT_WRITE_LOCK = threading.Lock()


def _append_verdict_ckpt(path: Path, key: str, verdict: CaseVerdict) -> None:
    safe_v = redact_verdict_copy(verdict)
    with _CKPT_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"key": key, "verdict": safe_v.model_dump(mode="json")}, ensure_ascii=False)
                + "\n"
            )
            fh.flush()


def _load_rem_ckpt(path: Path) -> dict[str, RemediationPlan | None]:
    out: dict[str, RemediationPlan | None] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            plan_raw = obj["plan"]
            out[obj["case_id"]] = None if plan_raw is None else RemediationPlan.model_validate(plan_raw)
        except Exception:
            continue
    return out


def _append_rem_ckpt(path: Path, case_id: str, plan: RemediationPlan | None) -> None:
    safe_p = redact_remediation_copy(plan)
    with _CKPT_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"case_id": case_id, "plan": None if safe_p is None else safe_p.model_dump(mode="json")},
                    ensure_ascii=False,
                )
                + "\n"
            )
            fh.flush()


def _resolve_or_register_project(
    cfg: WebVAConfig,
    *,
    base_out: Path,
    registry_root: Path | None = None,
    project_id: str | None = None,
) -> tuple[str, int]:
    """Ensure every benchmark run is bound to a versioned Project profile in projects.sqlite3."""
    if registry_root is not None:
        reg_dir = registry_root
    else:
        resolved = base_out.resolve()
        reg_dir = next((p for p in (resolved, *resolved.parents) if p.name.lower() == "output"), resolved)
    registry = Registry(reg_dir)
    projects, _ = registry.read()

    if project_id:
        existing = projects.get(project_id.strip())
        if existing is None:
            raise ValueError(f"Không tìm thấy project_id='{project_id}' trong {registry.path}.")
        return existing.project_id, existing.revision

    target_norm = (cfg.target.target_base_url or "").strip().rstrip("/")
    asset_name = (cfg.asset_profile.asset_name or "").strip()
    for proj in projects.values():
        if proj.asset.asset_name.strip() == asset_name and proj.target.strip().rstrip("/") == target_norm:
            if proj.asset != cfg.asset_profile:
                proj = registry.save(proj.model_copy(update={"asset": cfg.asset_profile}))
            return proj.project_id, proj.revision

    created = registry.save(
        Project(
            asset=cfg.asset_profile,
            target=target_norm,
            hosts="\n".join(cfg.target.allowed_hosts),
            exclusions="\n".join(cfg.target.excluded_paths),
        )
    )
    return created.project_id, created.revision


def run_verification_config(
    *,
    slug: str,
    label: str,
    dataset_id: str,
    granularity: GranularityMode,
    strategy: PromptStrategy,
    cases: list[VerificationCase],
    diffs: dict[str, ReplayDiff],
    verifier: CaseLLMVerifier,
    ckpt_dir: Path,
    input_sha256: str,
    evidence_sha256: str,
    target_canaries: dict[str, TargetCanary] | None = None,
) -> tuple[dict[str, CaseVerdict], float, bool, str, float]:
    """Run one RAG-free LLM verification config via CaseLLMVerifier.verify_batch() with non-destructive checkpoints."""
    s3_meta = build_stage3_checkpoint_meta(
        slug=slug,
        dataset_id=dataset_id,
        granularity=granularity,
        strategy=strategy,
        input_sha256=input_sha256,
        evidence_sha256=evidence_sha256,
        prompt_sha256=get_prompt_fingerprint(strategy),
        ollama_cfg=verifier.ollama.config,
    )
    ckpt_path, _, ckpt_key = resolve_versioned_checkpoint_paths(
        ckpt_dir, prefix=slug, kind="verdicts", expected_meta=s3_meta
    )
    cached = load_verdict_checkpoint(ckpt_path)
    prior_ms = sum((vv.total_duration_ms or vv.latency_ms) for vv in cached.values() if vv.reused_from_case_id is None)
    t_start = time.perf_counter()

    case_by_id = {c.case_id: c for c in cases}
    groups = group_cases_by_alert(cases) if granularity == "alert_level" else None
    total_units = len(groups) if groups is not None else len(cases)
    header_unit = (
        f"Alert-Level ({total_units} Alert groups -> {len(cases)} Cases; cached={len(cached)})"
        if granularity == "alert_level"
        else f"Case-Level ({total_units} Cases; cached={len(cached)})"
    )
    print(f"\n=== [{label}] {header_unit} [ckpt={ckpt_key}] ===", flush=True)

    counters = {"done": len(cached), "fresh": 0}

    def _on_verdict(key: str, v: CaseVerdict) -> None:
        _append_verdict_ckpt(ckpt_path, key, v)
        counters["done"] += 1
        idx = counters["done"]
        if v.reused_from_case_id is not None:
            c_obj = case_by_id.get(v.case_id)
            path_tag = redact_secrets(f"{c_obj.rule_id} {c_obj.normalized_path}") if c_obj else v.case_id
            print(
                f"  [{slug}] [{idx:02d}/{total_units}] {v.case_id} ({path_tag}) -> "
                f"{v.final_verdict} [REUSED from {v.reused_from_case_id}, 0.0s]",
                flush=True,
            )
            return
        counters["fresh"] += 1
        if granularity == "alert_level" and groups is not None:
            members = groups.get(key, [])
            rep = members[0] if members else None
            rule_tag = rep.rule_id if rep else key
            print(
                f"  [{slug}] [{idx:02d}/{total_units}] {key} ({rule_tag}, n={len(members)}) -> "
                f"{v.final_verdict} (q_ok={v.evidence_quote_verified}, "
                f"tok={v.prompt_eval_count}/{v.eval_count}, ret={v.schema_retries}, {v.latency_ms/1000:.1f}s)",
                flush=True,
            )
        else:
            c_obj = case_by_id.get(v.case_id)
            path_tag = redact_secrets(f"{c_obj.rule_id} {c_obj.normalized_path}") if c_obj else v.case_id
            print(
                f"  [{slug}] [{idx:02d}/{total_units}] {v.case_id} ({path_tag}) -> "
                f"{v.final_verdict} (llm={v.llm_verdict}, q_ok={v.evidence_quote_verified}, "
                f"tok={v.prompt_eval_count}/{v.eval_count}, ret={v.schema_retries}, {v.latency_ms/1000:.1f}s)",
                flush=True,
            )

    verdicts = verifier.verify_batch(
        cases,
        replay_diffs=diffs,
        strategy=strategy,
        granularity_mode=granularity,
        preloaded_verdicts=cached,
        on_verdict=_on_verdict,
        max_workers=verifier.ollama.config.concurrency,
        target_canaries=target_canaries,
    )

    wall = time.perf_counter() - t_start
    total_llm_sec = sum(v.latency_ms / 1000.0 for v in verdicts.values())
    reused_count = sum(1 for v in verdicts.values() if v.reused_from_case_id is not None)
    tp_c = sum(1 for v in verdicts.values() if v.final_verdict == "TP")
    fp_c = sum(1 for v in verdicts.values() if v.final_verdict == "FP")
    unc_c = sum(1 for v in verdicts.values() if v.final_verdict == "Uncertain")
    print(
        f"--- Finished [{label}] wall={wall:.1f}s (llm_sum={total_llm_sec:.1f}s, workers={verifier.ollama.config.concurrency}) "
        f"| fresh_calls={counters['fresh']}, reused={reused_count} | TP={tp_c}, FP={fp_c}, Unc={unc_c} ---",
        flush=True,
    )
    return verdicts, wall, bool(len(cached) > 0), ckpt_key, prior_ms


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Target-agnostic 4-configuration WebVA-Agents benchmark runner")
    p.add_argument("-i", "--input", dest="inputs", nargs="+", required=True, help="ZAP JSON file(s) or directory.")
    p.add_argument("-c", "--config", required=True, help="Target YAML config (e.g. configs/juice_shop.yaml or configs/dvwa.yaml).")
    p.add_argument("-o", "--output", required=True, help="Benchmark output directory (holds replay_cache, checkpoints, runs, eval).")
    p.add_argument("--ground-truth", default=None, help="Optional labeled ground_truth.csv to compute FRR/TPR/F1 and chart.")
    p.add_argument(
        "--config-mode",
        choices=["alert_level", "case_baseline", "case_cev", "all"],
        default="all",
        help="Which LLM configuration(s) to execute.",
    )
    p.add_argument("--resume-session", help="Exact ID from the output .webva-session file")
    p.add_argument("--replay-cache", default=None, help="External replay_cache.json only for offline import with --skip-replay.")
    p.add_argument("--canary-cache", default=None, help="External target_canary.json only for offline import with --skip-replay.")
    p.add_argument(
        "--auth-header",
        dest="auth_headers",
        action="append",
        default=[],
        help="Runtime auth header override formatted as 'Header: value' (repeatable).",
    )
    p.add_argument("--cookie", default=None, help="Runtime Cookie header override ('k1=v1; k2=v2').")
    p.add_argument("--auth-file", default=None, help="Optional JSON file containing runtime auth headers/cookies.")
    p.add_argument("--skip-replay", action="store_true", help="Skip live HTTP replay and use existing cache only.")
    p.add_argument("--ollama-url", default=None, help="Optional override for Ollama base_url.")
    p.add_argument("--concurrency", type=int, default=None, help="Override Ollama parallel worker count.")
    p.add_argument("--verifier-max-tokens", type=int, default=None, help="Override verifier_max_output_tokens across YAML.")
    p.add_argument("--advisor-max-tokens", type=int, default=None, help="Override advisor_max_output_tokens across YAML.")
    p.add_argument("--advisor-repeat-penalty", type=float, default=None, help="Override advisor_repeat_penalty for A/B testing.")
    p.add_argument("--run-tag", default=None, help="Optional version tag to isolate outputs into runs_<tag>/ without overwriting prior runs.")
    p.add_argument("--registry-root", default=None, help="Directory holding projects.sqlite3 (auto-detected from output/ when omitted).")
    p.add_argument("--project-id", default=None, help="Optional existing project_id in projects.sqlite3 to attach this run to.")
    p.add_argument("--eval-only", action="store_true", help="Skip LLM calls and compute eval tables from saved runs.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    t_all = time.perf_counter()
    cfg = load_config(args.config)
    apply_cli_auth_overrides(
        cfg.target,
        auth_headers=args.auth_headers,
        cookie_str=args.cookie,
        auth_file=args.auth_file,
    )
    if args.ollama_url:
        cfg.ollama.base_url = args.ollama_url.rstrip("/")
    if args.concurrency is not None:
        cfg.ollama.concurrency = max(1, args.concurrency)
    if args.verifier_max_tokens is not None:
        cfg.ollama.verifier_max_output_tokens = max(128, int(args.verifier_max_tokens))
    if args.advisor_max_tokens is not None:
        cfg.ollama.advisor_max_output_tokens = max(128, int(args.advisor_max_tokens))
    if args.advisor_repeat_penalty is not None:
        cfg.ollama.advisor_repeat_penalty = float(args.advisor_repeat_penalty)

    base_out = Path(args.output)
    if not args.eval_only:
        base_out = reserve_session(base_out, args.resume_session)
        if not args.skip_replay or args.resume_session is not None:
            args.replay_cache = args.canary_cache = None
        print(f"Session output: {base_out}", flush=True)
    tag_suffix = f"_{args.run_tag.strip()}" if args.run_tag and args.run_tag.strip() else ""
    ckpt_dir = base_out / f"checkpoints{tag_suffix}"
    runs_dir = base_out / f"runs{tag_suffix}"
    eval_dir = base_out / f"eval{tag_suffix}"
    for d in (base_out, ckpt_dir, runs_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_stage12_start = time.perf_counter()
    pipeline = WebVAPipeline(cfg)
    scan_files = discover_scan_files(args.inputs)
    dataset_id = derive_dataset_id(scan_files)
    input_sha256 = compute_files_sha256(scan_files)
    idx_dir = resolve_index_dir(cfg.rag.index_dir)
    kb_version = compute_kb_version(idx_dir)
    advisor_prompt_sha = get_advisor_prompt_fingerprint()
    project_id, project_revision = _resolve_or_register_project(
        cfg,
        base_out=base_out,
        registry_root=Path(args.registry_root) if args.registry_root else None,
        project_id=args.project_id,
    )
    cases, stats, scan_sources = pipeline.ingest_cases(scan_files)
    all_ids = [c.case_id for c in [*cases, *stats.informational_observations]]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Trùng case_id trong đầu vào. Hãy tách các tập log trước khi đánh giá.")
    if args.ground_truth:
        gt_path = Path(args.ground_truth)
        labels = load_ground_truth_flexible(gt_path).tp_fp_labels
        full_gt, counts = match_review(cases, labels, dataset=dataset_id)
        if counts["unmatched"]:
            raise ValueError("Có mã case nằm ngoài tập chấm.")
        missing = {c.case_id for c in cases} - set(full_gt)
        extra = set(full_gt) - set(all_ids)
        if missing or extra:
            raise ValueError(f"Ground truth thiếu {len(missing)} case cần chấm và thừa {len(extra)} case ngoài tập.")

    read_cache = Path(args.replay_cache) if args.replay_cache else (base_out / "replay_cache.json")
    write_cache = base_out / "replay_cache.json"
    read_canary = Path(args.canary_cache) if args.canary_cache else (base_out / "target_canary.json")
    write_canary = base_out / "target_canary.json"

    diffs = (
        load_replay_cache(read_cache, cases=cases, target_config=cfg.target, replay_config=cfg.replay)
        if read_cache.exists()
        else {}
    )
    target_canaries = load_canary_cache(read_canary) if read_canary.exists() else {}

    if not args.eval_only and not args.skip_replay and cfg.replay.enabled and cases:
        with LocalHttpReplayer(target_config=cfg.target, replay_config=cfg.replay) as replayer:
            diffs = replayer.replay_all(
                cases,
                cache_path=read_cache,
                write_cache_path=write_cache,
                use_cache=True,
            )
            target_canaries = replayer.probe_canaries_for_cases(
                cases,
                cache_path=read_canary,
                write_cache_path=write_canary,
                use_cache=True,
            )
    stage1_2_wall = time.perf_counter() - t_stage12_start

    print(
        f"[WebVA Benchmark] target={cfg.asset_profile.asset_name} | actionable={len(cases)} "
        f"| info={stats.informational_observations_count} | oos={stats.dropped_out_of_scope_count} "
        f"| ollama={cfg.ollama.base_url} | mode={args.config_mode} | eval_only={args.eval_only}",
        flush=True,
    )

    selected_specs = (
        ALL_CONFIG_SPECS
        if args.config_mode == "all"
        else [s for s in ALL_CONFIG_SPECS if s[0] == args.config_mode]
    )

    if not args.eval_only:
        ollama = OllamaClient(cfg.ollama)
        retriever: HybridRetriever | None = None
        verifier = CaseLLMVerifier(ollama_client=ollama)
        classifier = CisaSsvcClassifier()
        evidence_sha256 = compute_evidence_corpus_sha256(cases, diffs, target_canaries)
        asset_sha256 = compute_asset_profile_sha256(cfg.asset_profile)

        try:
            for slug, label, gran, strat in selected_specs:
                cfg_started_at = datetime.now(timezone.utc).isoformat()
                verdicts, stage3_wall, resumed_s3, s3_ckpt_key, prior_s3_ms = run_verification_config(
                    slug=slug,
                    label=label,
                    dataset_id=dataset_id,
                    granularity=gran,
                    strategy=strat,
                    cases=cases,
                    diffs=diffs,
                    verifier=verifier,
                    ckpt_dir=ckpt_dir,
                    input_sha256=input_sha256,
                    evidence_sha256=evidence_sha256,
                    target_canaries=target_canaries,
                )

                t_s4 = time.perf_counter()
                risks = classifier.assess_and_rank(
                    cases=cases,
                    verdicts=verdicts,
                    asset_profile=cfg.asset_profile,
                )
                stage4_wall = time.perf_counter() - t_s4

                remediations: dict[str, RemediationPlan | None] = {}
                stage5_wall = 0.0
                resumed_s5 = False
                s5_ckpt_key = ""
                prior_s5_ms = 0.0
                if slug == "case_cev":
                    tp_cases = [
                        c for c in cases if verdicts[c.case_id].final_verdict == "TP" and not risks[c.case_id].is_suppressed
                    ]
                    dynamic_tester: ModSecurityDynamicTester | None = None
                    if tp_cases and cfg.remediation.waf_dynamic_verification:
                        cand_tester = ModSecurityDynamicTester(
                            sandbox_url=cfg.remediation.waf_sandbox_url,
                            rules_path=cfg.remediation.waf_sandbox_rules_path,
                            container_name=cfg.remediation.waf_sandbox_container,
                            block_status=cfg.remediation.waf_sandbox_block_status,
                        )
                        if cand_tester.is_available():
                            dynamic_tester = cand_tester
                        else:
                            cand_tester.close()
                    tp_inputs_sha = compute_stage3_4_tp_inputs_sha256(tp_cases, verdicts, risks)
                    s5_meta = build_stage5_checkpoint_meta(
                        slug=slug,
                        dataset_id=dataset_id,
                        input_sha256=input_sha256,
                        evidence_sha256=evidence_sha256,
                        prompt_sha256=get_prompt_fingerprint("cev_prompt"),
                        advisor_prompt_sha256=advisor_prompt_sha,
                        kb_version=kb_version,
                        asset_profile=cfg.asset_profile,
                        project_id=project_id,
                        project_revision=project_revision,
                        ollama_cfg=cfg.ollama,
                        rag_cfg=cfg.rag,
                        rem_cfg=cfg.remediation,
                        stage3_4_tp_inputs_sha256=tp_inputs_sha,
                        waf_dynamic_active=dynamic_tester is not None,
                    )
                    rem_ckpt, _, s5_ckpt_key = resolve_versioned_checkpoint_paths(
                        ckpt_dir, prefix="case_cev", kind="remediations", expected_meta=s5_meta
                    )
                    rem_cached = load_remediation_checkpoint(rem_ckpt)
                    resumed_s5 = bool(len(rem_cached) > 0)
                    prior_s5_ms = sum(((pp.total_duration_ms or pp.latency_ms) if pp else 0.0) for pp in rem_cached.values())
                    if tp_cases:
                        if retriever is None and (idx_dir / "kb_metadata.sqlite").exists():
                            embed_fn = (lambda q: ollama.embed([q])[0]) if ollama.is_available() else None
                            retriever = HybridRetriever(
                                idx_dir,
                                config=cfg.rag,
                                embed_query_fn=embed_fn,
                            )
                        advisor = RemediationAdvisor(
                            ollama_client=ollama,
                            retriever=retriever,
                            config=cfg.remediation,
                            rag_top_k=cfg.rag.remediation_top_k,
                            dynamic_tester=dynamic_tester,
                        )
                        print(
                            f"\n=== [Stage-5 Hybrid RAG Advisor + ModSecurity WAF] {len(tp_cases)} verified TP Cases (cached={len(rem_cached)}, workers={cfg.ollama.concurrency}, dynamic_waf={dynamic_tester is not None}) ===",
                            flush=True,
                        )
                        adv_done = {"n": len(rem_cached)}

                        def _on_plan(cid: str, plan: RemediationPlan | None) -> None:
                            _append_rem_ckpt(rem_ckpt, cid, plan)
                            adv_done["n"] += 1
                            waf_tag = ""
                            if plan and plan.waf_validation.applicable:
                                wv = plan.waf_validation
                                dyn_s = ""
                                if wv.dynamic_test and wv.dynamic_test.tested:
                                    dyn_s = f"/DYN:{'PASS' if wv.dynamic_test.passed else 'FAIL'}"
                                waf_tag = (
                                    f" | WAF={'VALID #' + str(wv.allocated_rule_id) + dyn_s if wv.syntax_valid else 'CRS:' + str(wv.fallback_crs_category)}"
                                )
                            print(
                                f"  [advisor] [{adv_done['n']:02d}/{len(tp_cases)}] {cid} ({risks[cid].ssvc_decision})"
                                f"{waf_tag} ({(plan.latency_ms if plan else 0)/1000:.1f}s)",
                                flush=True,
                            )

                        t_adv = time.perf_counter()
                        try:
                            remediations = advisor.generate_batch(
                                tp_cases,
                                verdicts=verdicts,
                                risks=risks,
                                asset_profile=cfg.asset_profile,
                                max_workers=cfg.ollama.concurrency,
                                preloaded_plans=rem_cached,
                                on_plan=_on_plan,
                                replay_diffs=diffs,
                                auth_headers=cfg.target.auth_headers,
                                cookies=cfg.target.cookies,
                            )
                        finally:
                            if dynamic_tester is not None:
                                dynamic_tester.close()
                        stage5_wall = time.perf_counter() - t_adv
                        print(
                            f"--- Finished [Stage-5 Advisor] wall={stage5_wall:.1f}s ---",
                            flush=True,
                        )

                resumed_any = resumed_s3 or resumed_s5
                end_to_end_wall = stage1_2_wall + stage3_wall + stage4_wall + stage5_wall
                cfg_completed_at = datetime.now(timezone.utc).isoformat()
                run_id = generate_run_id(dataset_id, slug, cfg_started_at)
                total_llm_ms = sum((vv.total_duration_ms or vv.latency_ms) for vv in verdicts.values() if vv.reused_from_case_id is None and not vv.skipped_llm)
                total_llm_ms += sum(((pp.total_duration_ms or pp.latency_ms) if pp else 0.0) for pp in remediations.values())
                prior_sec = round((prior_s3_ms + prior_s5_ms) / 1000.0, 3)
                tot_llm_sec = round(total_llm_ms / 1000.0, 3)
                curr_llm_sec = round(max(0.0, tot_llm_sec - prior_sec), 3)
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
                    config=cfg,
                    input_paths=scan_files,
                    prompt_sha256=get_prompt_fingerprint(strat),
                    advisor_prompt_sha256=advisor_prompt_sha,
                    kb_version=kb_version,
                    started_at=cfg_started_at,
                    completed_at=cfg_completed_at,
                    resumed_from_checkpoint=resumed_any,
                    evidence_sha256=evidence_sha256,
                    asset_profile_sha256=asset_sha256,
                    stage3_checkpoint_key=s3_ckpt_key,
                    stage5_checkpoint_key=s5_ckpt_key,
                )
                report = assemble_report(
                    report_id=f"WEBVA-{base_out.name.upper()}-{slug.upper()}",
                    run_id=run_id,
                    dataset_id=dataset_id,
                    project_id=project_id,
                    project_revision=project_revision,
                    target_base_url=cfg.target.target_base_url,
                    asset_profile=cfg.asset_profile,
                    granularity_mode=gran,
                    prompt_strategy=strat,
                    llm_model=cfg.ollama.model,
                    scan_sources=scan_sources,
                    raw_alert_count=stats.raw_alert_count,
                    raw_case_count=stats.raw_case_count,
                    dropped_out_of_scope_count=stats.dropped_out_of_scope_count,
                    dropped_excluded_path_count=stats.dropped_excluded_path_count,
                    informational_observations=stats.informational_observations,
                    cases=cases,
                    replay_diffs=diffs,
                    verdicts=verdicts,
                    risks=risks,
                    remediations=remediations,
                    duration_sec=end_to_end_wall,
                    timing=timing,
                    provenance=provenance,
                )
                run_out_dir = runs_dir / slug
                archive_existing_report_bundle(run_out_dir, run_id)
                export_report_bundle(report, run_out_dir)
                immutable_report_path = persist_immutable_run_copy(run_out_dir, run_id)
                if project_id:
                    reg_dir = Path(args.registry_root) if args.registry_root else next(
                        (p for p in (base_out.resolve(), *base_out.resolve().parents) if p.name.lower() == "output"),
                        base_out.resolve(),
                    )
                    Registry(reg_dir).register_run(
                        run_id=report.summary.run_id,
                        project_id=project_id,
                        project_revision=project_revision,
                        dataset_id=report.summary.dataset_id,
                        report_path=immutable_report_path,
                        run_status=report.summary.run_status,
                        started_at=cfg_started_at,
                        completed_at=cfg_completed_at,
                    )
        finally:
            if retriever is not None:
                retriever.close()
            ollama.close()

    if args.ground_truth:
        gt = {c.case_id: full_gt[c.case_id] for c in cases}
        config_predictions: dict[str, dict[str, str]] = {}
        for slug, label, _, _ in selected_specs:
            res_json = runs_dir / slug / "results.json"
            if res_json.exists():
                config_predictions[label] = extract_predictions_from_report(res_json)

        if config_predictions:
            excl_ids = [obs.case_id for obs in stats.informational_observations]
            eval_report = evaluate_configurations(
                ground_truth=gt,
                config_runs=config_predictions,
                output_dir=eval_dir,
                ground_truth_path=str(gt_path),
                dataset_id=dataset_id,
                include_raw_baseline=True,
                excluded_informational_ids=excl_ids,
                full_ground_truth=full_gt,
            )
            def _pct(val: float | None) -> str:
                return f"{val * 100:>7.2f}%" if val is not None else f"{'N/A':>8}"

            def _f4(val: float | None) -> str:
                return f"{val:>8.4f}" if val is not None else f"{'N/A':>8}"

            print(f"\n================ BENCHMARK EVALUATION ({len(gt)} ACTIONABLE CASES) ================", flush=True)
            print(f"{'Config':<26} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4} {'FRR':>8} {'TP-Loss':>8} {'TPR':>8} {'Prec':>8} {'F1':>8} {'Cov':>8} {'Dec-F1':>8}", flush=True)
            print("-" * 112, flush=True)
            for m in eval_report.configs:
                print(
                    f"{m.config_name:<26} {m.tp:>4} {m.fp:>4} {m.tn:>4} {m.fn:>4} "
                    f"{_pct(m.frr)} {_pct(m.tp_loss)} {_pct(m.tpr)} {_pct(m.precision)} {_f4(m.f1)} "
                    f"{_pct(m.coverage)} {_f4(m.decided_f1)}",
                    flush=True,
                )

    print(f"\nDONE in {(time.perf_counter() - t_all)/60.0:.2f} minutes.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
