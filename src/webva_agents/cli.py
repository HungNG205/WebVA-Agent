"""CLI entry point `webva-agents` supporting run, replay, eval, and ui subcommands (UPCEV + RAG-1)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

from .config import TargetConfig, load_config
from .pipeline import WebVAPipeline
from .reporting.evaluator import checked_report_labels
from .schemas import WebVAReport
from .reporting import (
    evaluate_configurations,
    evaluate_report_against_ground_truth,
    extract_predictions_from_report,
    load_ground_truth_csv,
    load_ground_truth_flexible,
)
from .reporting.evaluator import extract_informational_ids_from_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="webva-agents",
        description="WebVA-Agents: Case-Level DAST Verification, Hybrid RAG & Remediation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run DAST verification pipeline (default: Config 4 Case-Level + CEV-Prompt).")
    p_run.add_argument(
        "-i",
        "--input",
        dest="inputs",
        nargs="+",
        required=True,
        help="ZAP JSON file(s) or directory containing them.",
    )
    p_run.add_argument("-o", "--output", default="output/run_latest", help="Output report directory.")
    p_run.add_argument("-c", "--config", default=None, help="Path to config.yaml.")
    p_run.add_argument(
        "--granularity",
        choices=["case_level", "alert_level"],
        default="case_level",
        help="Verification granularity mode (default: case_level).",
    )
    p_run.add_argument(
        "--strategy",
        choices=["cev_prompt", "baseline"],
        default="cev_prompt",
        help="Prompt verification strategy (default: cev_prompt).",
    )
    p_run.add_argument("--resume-session", help="Exact ID from the output .webva-session file")
    p_run.add_argument("--replay-cache", default=None, help="Offline input with --skip-replay. Ignored for a fresh online run.")
    p_run.add_argument("--canary-cache", default=None, help="Offline input with --skip-replay. Ignored for a fresh online run.")
    p_run.add_argument("--skip-replay", action="store_true", help="Skip live HTTP replay.")
    p_run.add_argument("--skip-llm", action="store_true", help="Skip Ollama LLM calls (offline audit mode).")
    p_run.add_argument("--skip-remediation", action="store_true", help="Skip Stage 5 Hybrid RAG remediation.")
    p_run.add_argument("--max-cases", type=int, default=None, help="Cap number of Cases processed.")
    p_run.add_argument("--target-url", default=None, help="Override target_base_url from config.")
    p_run.add_argument(
        "--auth-header",
        dest="auth_headers",
        action="append",
        default=[],
        help="Runtime auth header override formatted as 'Header: value' (repeatable; never saved to YAML).",
    )
    p_run.add_argument(
        "--cookie",
        default=None,
        help="Runtime Cookie header override formatted as 'k1=v1; k2=v2' (never saved to YAML).",
    )
    p_run.add_argument(
        "--auth-file",
        default=None,
        help="Optional JSON file containing runtime auth headers/cookies.",
    )
    p_run.add_argument("--ollama-url", default=None, help="Override Ollama base_url from config.")
    p_run.add_argument("--model", default=None, help="Override Ollama model (e.g. qwen3:8b).")
    p_run.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override Ollama parallel worker count (1=sequential, >=2=concurrent).",
    )

    p_rep = sub.add_parser("replay", help="Execute local HTTP Replay for actionable Cases and persist replay_cache.json.")
    p_rep.add_argument("-i", "--input", dest="inputs", nargs="+", required=True)
    p_rep.add_argument("--cache", default="output/replay_cache.json", help="Output replay_cache.json path.")
    p_rep.add_argument("-c", "--config", default=None, help="Path to config.yaml.")
    p_rep.add_argument("--target-url", default=None, help="Override target_base_url.")
    p_rep.add_argument(
        "--auth-header",
        dest="auth_headers",
        action="append",
        default=[],
        help="Runtime auth header override formatted as 'Header: value' (repeatable).",
    )
    p_rep.add_argument(
        "--cookie",
        default=None,
        help="Runtime Cookie header override formatted as 'k1=v1; k2=v2'.",
    )
    p_rep.add_argument(
        "--auth-file",
        default=None,
        help="Optional JSON file containing runtime auth headers/cookies.",
    )

    p_eval = sub.add_parser(
        "eval",
        help="Compute FRR, TP-Loss, TPR, Precision, F1 across 4 configurations or re-score a saved report offline before/after Post-Check.",
    )
    p_eval.add_argument("--preview", action="store_true", help="Offline only: include draft labels, never official.")
    p_eval.add_argument("--ground-truth", required=True, help="Path to ground_truth.csv or Blind Review CSV (human_label).")
    p_eval.add_argument(
        "--run",
        dest="runs",
        action="append",
        default=[],
        help="Configuration mapping formatted as 'ConfigName=path/to/results.json' (repeatable).",
    )
    p_eval.add_argument(
        "--offline-report",
        default=None,
        help="Re-score a single saved results.json offline (Before vs After Post-Check + per-case comparison CSV).",
    )
    p_eval.add_argument(
        "--dataset",
        default=None,
        help="Optional dataset_id filter when using a multi-dataset Blind Review CSV.",
    )
    p_eval.add_argument("-o", "--output", default="output/eval", help="Output directory for CSV & PNG.")

    p_ui = sub.add_parser("ui", help="Launch 4-tab Streamlit Web UI at http://localhost:8501.")
    p_ui.add_argument("--port", type=int, default=8501, help="Streamlit server port (default: 8501).")
    p_ui.add_argument("--address", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")

    return parser


def _sync_allowed_hosts_for_target_url(target_cfg: TargetConfig, target_url: str) -> None:
    """Update target_base_url and sync allowed_hosts so --target-url never drops in-scope cases."""
    clean_url = target_url.strip()
    target_cfg.target_base_url = clean_url
    parts = urlsplit(clean_url)
    host = (parts.netloc or "").lower()
    if not host:
        return
    if host.endswith(":80") and parts.scheme.lower() == "http":
        host = host[:-3]
    elif host.endswith(":443") and parts.scheme.lower() == "https":
        host = host[:-4]
    existing_lower = {h.strip().lower() for h in target_cfg.allowed_hosts}
    if host in existing_lower:
        return
    derived: list[str] = [host]
    hostname = (parts.hostname or "").lower()
    if hostname in {"127.0.0.1", "localhost"}:
        port_suffix = (
            f":{parts.port}"
            if parts.port and not (
                (parts.scheme.lower() == "http" and parts.port == 80)
                or (parts.scheme.lower() == "https" and parts.port == 443)
            )
            else ""
        )
        for alias in (f"127.0.0.1{port_suffix}", f"localhost{port_suffix}"):
            if alias not in derived:
                derived.append(alias)
    target_cfg.allowed_hosts = derived


def _parse_cookie_string(raw: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for seg in (raw or "").split(";"):
        if "=" not in seg:
            continue
        k, v = seg.split("=", 1)
        if k.strip():
            cookies[k.strip()] = v.strip()
    return cookies


def apply_cli_auth_overrides(
    target_cfg: TargetConfig,
    *,
    auth_headers: Sequence[str] | None = None,
    cookie_str: str | None = None,
    auth_file: str | Path | None = None,
) -> None:
    """Apply runtime auth headers/cookies in-memory without mutating YAML configs."""
    if auth_file:
        raw = json.loads(Path(auth_file).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Auth file must be a JSON object: {auth_file}")
        if "auth_headers" in raw or "cookies" in raw:
            for k, v in (raw.get("auth_headers") or {}).items():
                if str(k).strip() and str(v).strip():
                    target_cfg.auth_headers[str(k).strip()] = str(v).strip()
            raw_cookies = raw.get("cookies")
            if isinstance(raw_cookies, dict):
                for k, v in raw_cookies.items():
                    if str(k).strip():
                        target_cfg.cookies[str(k).strip()] = str(v).strip()
            elif isinstance(raw_cookies, str):
                target_cfg.cookies.update(_parse_cookie_string(raw_cookies))
        else:
            for k, v in raw.items():
                ks, vs = str(k).strip(), str(v).strip()
                if not ks or not vs:
                    continue
                if ks.lower() == "cookie":
                    target_cfg.cookies.update(_parse_cookie_string(vs))
                else:
                    target_cfg.auth_headers[ks] = vs

    for item in auth_headers or []:
        if ":" not in item:
            raise ValueError(f"Invalid --auth-header (expected 'Name: value'): {item!r}")
        k, v = item.split(":", 1)
        ks, vs = k.strip(), v.strip()
        if ks.lower() == "cookie":
            target_cfg.cookies.update(_parse_cookie_string(vs))
        elif ks:
            target_cfg.auth_headers[ks] = vs

    if cookie_str:
        target_cfg.cookies.update(_parse_cookie_string(cookie_str))


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.target_url:
        _sync_allowed_hosts_for_target_url(cfg.target, args.target_url)
    apply_cli_auth_overrides(
        cfg.target,
        auth_headers=args.auth_headers,
        cookie_str=args.cookie,
        auth_file=args.auth_file,
    )
    if args.ollama_url:
        cfg.ollama.base_url = args.ollama_url.rstrip("/")
    if args.model:
        cfg.ollama.model = args.model
    if args.concurrency is not None:
        cfg.ollama.concurrency = max(1, args.concurrency)

    def _progress(step: int, total: int, msg: str) -> None:
        print(f"[{step}/{total}] {msg}", flush=True)

    pipeline = WebVAPipeline(cfg)
    report, artifacts = pipeline.run(
        scan_inputs=args.inputs,
        output_dir=args.output,
        granularity_mode=args.granularity,
        prompt_strategy=args.strategy,
        resume_session=args.resume_session,
        replay_cache_path=args.replay_cache,
        canary_cache_path=args.canary_cache,
        skip_replay=args.skip_replay,
        skip_llm=args.skip_llm,
        skip_remediation=args.skip_remediation,
        max_cases=args.max_cases,
        progress_cb=_progress,
    )
    s = report.summary
    t = s.telemetry
    print(
        f"\n[DONE] Report {s.report_id}: {s.total_verified_cases} actionable Cases "
        f"(TP={s.tp_count}, Uncertain={s.uncertain_count}, Suppressed FP={s.fp_count}, "
        f"SARIF info={s.informational_observations_count}, reused={t.fingerprint_reused_count}) "
        f"in {s.duration_sec:.2f}s"
    )
    for fmt, path in artifacts.items():
        print(f"  - {fmt}: {path}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.target_url:
        _sync_allowed_hosts_for_target_url(cfg.target, args.target_url)
    apply_cli_auth_overrides(
        cfg.target,
        auth_headers=args.auth_headers,
        cookie_str=args.cookie,
        auth_file=args.auth_file,
    )
    pipeline = WebVAPipeline(cfg)
    cases, diffs = pipeline.replay_only(args.inputs, cache_path=args.cache)
    print(f"[DONE] Replayed {len(cases)} Cases -> {len(diffs)} entries saved to {args.cache}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    def _pct(val: float | None) -> str:
        return f"{val * 100:>7.1f}%" if val is not None else f"{'N/A':>8}"

    def _f4(val: float | None) -> str:
        return f"{val:>8.4f}" if val is not None else f"{'N/A':>8}"

    if args.offline_report:
        gt_loaded = load_ground_truth_flexible(
            args.ground_truth,
            dataset=args.dataset,
            allow_partial=True,
        )
        reeval = evaluate_report_against_ground_truth(
            args.offline_report,
            gt_loaded.tp_fp_labels, official=not args.preview,
            output_dir=args.output,
        )
        print(
            f"\n[OFFLINE RE-EVAL · {reeval.audit['mode']}] "
            f"AI Cov={reeval.audit['ai_coverage']*100:.1f}% | "
            f"GT Cov={reeval.audit['gt_coverage']*100:.1f}% | "
            f"Eval Cov={reeval.audit['evaluation_coverage']*100:.1f}% | "
            f"Dataset mismatch={reeval.audit['dataset_mismatch']} | "
            f"Evidence mismatch={reeval.audit['evidence_mismatch']} | "
            f"Unmatched={reeval.audit['unmatched_cases']} | "
            f"Pending={reeval.audit['pending_labels']} | "
            f"Reviewed={reeval.audit['reviewed_labels']} | "
            f"Uncertain status={reeval.audit['uncertain_status_labels']}"
        )
        print(json.dumps(reeval.audit, ensure_ascii=False))
        print(
            f"[MATCHED] {reeval.matched_labeled_count}/{reeval.total_report_cases} "
            f"(unlabeled={reeval.unlabeled_in_report_count}, post_check_changed={reeval.post_check_changed_in_matched})"
        )
        print(f"{'Stage':<26} {'FRR':>8} {'TP-Loss':>8} {'TPR':>8} {'Prec':>8} {'F1':>8} {'Cov':>8} {'Dec-F1':>8}")
        print("-" * 90)
        for m in (reeval.metrics_before_post_check, reeval.metrics_after_post_check):
            print(
                f"{m.config_name:<26} {_pct(m.frr)} {_pct(m.tp_loss)} "
                f"{_pct(m.tpr)} {_pct(m.precision)} {_f4(m.f1)} {_pct(m.coverage)} {_f4(m.decided_f1)}"
            )
        rates = reeval.audit.get("upcev_rates", {})
        conf_bd = reeval.audit.get("confidence_error_breakdown", {})
        print(
            f"\n[UPCEV DIAGNOSTICS] "
            f"High-Conf Err={_pct(rates.get('high_confidence_error_rate')).strip()} | "
            f"Verified-Quote Err={_pct(rates.get('verified_quote_error_rate')).strip()} | "
            f"Evidence Discrepancy={_pct(rates.get('evidence_discrepancy_rate')).strip()} | "
            f"Post-Check Override={_pct(rates.get('post_check_override_rate')).strip()} | "
            f"Tech Errors={rates.get('technical_error_count', 0)} | "
            f"Skipped LLM={rates.get('skipped_llm_count', 0)}"
        )
        print("[CONFIDENCE BREAKDOWN (LLM gốc)]")
        for tier in ("High", "Medium", "Low"):
            b = conf_bd.get(tier, {})
            print(f"  - {tier:<6}: total={b.get('total', 0)}, llm_errors={b.get('llm_errors', 0)}, error_rate={_pct(b.get('error_rate')).strip()}")
        miss_cnt = reeval.audit.get("missing_llm_confidence_count", 0)
        if miss_cnt:
            print(f"  - N/A   : total={miss_cnt} (thiếu độ tin cậy LLM gốc, không tự suy đoán)")
        audit_dir = Path(args.output) / "preview" if args.preview else args.output
        print(
            f"\nSaved offline audit tables in {audit_dir} "
            "(reasoning_review.csv, case_comparison.csv, post_check_metrics.csv, confidence_metrics.csv, offline_eval_summary.md)"
        )
        return 0

    if not args.runs:
        raise ValueError("Provide at least one --run 'Name=path/to/results.json' or --offline-report <results.json>.")

    if args.preview:
        raise ValueError("--preview chỉ dành cho --offline-report.")
    labels = load_ground_truth_flexible(args.ground_truth, dataset=args.dataset).tp_fp_labels
    gt = {}
    config_runs: dict[str, dict[str, str]] = {}
    info_ids: set[str] = set()
    resolved_datasets: set[str] = set()
    for spec in args.runs:
        if "=" not in spec:
            raise ValueError(f"Invalid --run argument (expected 'Name=path/to/results.json'): {spec}")
        name, path_str = spec.split("=", 1)
        p = path_str.strip()
        rep_obj = WebVAReport.model_validate_json(Path(p).read_bytes())
        if rep_obj.summary.dataset_id:
            resolved_datasets.add(rep_obj.summary.dataset_id)
        validated, counts = checked_report_labels(rep_obj, labels)
        if counts["unmatched"] or (gt and gt != validated):
            raise ValueError("Báo cáo và nhãn khác phạm vi.")
        gt = validated
        if name.strip() in config_runs:
            raise ValueError("Trùng tên cấu hình.")
        config_runs[name.strip()] = extract_predictions_from_report(rep_obj)
        if set(config_runs[name.strip()]) != set(gt):
            raise ValueError("So sánh nhiều cấu hình cần đủ nhãn đã duyệt.")
        info_ids.update(extract_informational_ids_from_report(rep_obj))
    if len(resolved_datasets) > 1:
        raise ValueError("Các báo cáo --run thuộc nhiều dataset khác nhau; không thể gộp đánh giá.")
    resolved_ds = args.dataset or next(iter(resolved_datasets), "")

    eval_rep = evaluate_configurations(
        ground_truth=gt,
        config_runs=config_runs,
        output_dir=args.output,
        ground_truth_path=str(args.ground_truth),
        dataset_id=resolved_ds,
        excluded_informational_ids=sorted(info_ids),
        full_ground_truth=gt,
    )

    print(f"\n{'Config':<26} {'FRR':>8} {'TP-Loss':>8} {'TPR':>8} {'Prec':>8} {'F1':>8} {'Cov':>8} {'Dec-F1':>8}")
    print("-" * 90)
    for m in eval_rep.configs:
        print(
            f"{m.config_name:<26} {_pct(m.frr)} {_pct(m.tp_loss)} "
            f"{_pct(m.tpr)} {_pct(m.precision)} {_f4(m.f1)} {_pct(m.coverage)} {_f4(m.decided_f1)}"
        )
    if eval_rep.plot_path:
        print(f"\nSaved evaluation artifacts in {args.output} (chart: {eval_rep.plot_path})")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        str(args.address),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    print(f"Launching WebVA-Agents Streamlit UI: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "eval":
        try:
            return _cmd_eval(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "ui":
        return _cmd_ui(args)
    return 1
