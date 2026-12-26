"""Automated local lab session bootstrapper + HTTP Replay + Canary + GT Template + optional Pipeline/Benchmark runner.

Automatically fetches a fresh live auth session from local Docker Juice Shop (:3000) and/or DVWA (:8081),
injects it strictly in-memory (NEVER mutating configs/*.yaml), runs Selective HTTP Replay + Canary Soft-404
calibration, exports an unlabeled Ground Truth template CSV, and optionally chains directly into full
WebVAPipeline.run() or 4-config benchmark execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from webva_agents.checkpointing import reserve_session
from webva_agents.config import load_config
from webva_agents.ingestion import disaggregate_alerts_to_cases, is_informational_observation
from webva_agents.pipeline import WebVAPipeline, discover_scan_files
from webva_agents.reporting import redact_secrets
from webva_agents.verification import (
    LocalHttpReplayer,
    assert_local_replay_url,
    build_objective_evidence_packet,
)

WEBVA_ROOT = Path(__file__).resolve().parents[1]
LAB_COMPOSE = WEBVA_ROOT / "lab" / "docker-compose.lab.yml"

_USER_TOKEN_RE = re.compile(
    r"name=['\"]user_token['\"][^>]*value=['\"]([a-fA-F0-9]+)['\"]|"
    r"value=['\"]([a-fA-F0-9]+)['\"][^>]*name=['\"]user_token['\"]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TargetSpec:
    slug: str
    config_rel: str
    docker_service: str
    auth_log_rel: str
    unauth_log_rel: str
    health_path: str


TARGET_SPECS: dict[str, TargetSpec] = {
    "juice": TargetSpec(
        slug="juice",
        config_rel="configs/juice_shop.yaml",
        docker_service="juice-shop",
        auth_log_rel="data/zap_logs/juice/zap-auth.json",
        unauth_log_rel="data/zap_logs/juice/zap-unauth.json",
        health_path="/rest/admin/application-version",
    ),
    "dvwa": TargetSpec(
        slug="dvwa",
        config_rel="configs/dvwa.yaml",
        docker_service="dvwa",
        auth_log_rel="data/zap_logs/dvwa/zap-auth.json",
        unauth_log_rel="data/zap_logs/dvwa/zap-unauth.json",
        health_path="/login.php",
    ),
}


def _extract_dvwa_token(html_text: str) -> str:
    m = _USER_TOKEN_RE.search(html_text or "")
    if not m:
        return ""
    return (m.group(1) or m.group(2) or "").strip()


def _wait_for_service(base_url: str, health_path: str, timeout_sec: float = 90.0) -> None:
    url = assert_local_replay_url(base_url.rstrip("/") + health_path)
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=3.0, follow_redirects=False)
            if r.status_code > 0 and r.status_code < 500:
                return
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    raise RuntimeError(f"Lab service {url} did not become ready within {timeout_sec:.0f}s ({last_err}).")


def start_docker_services(target_slugs: list[str]) -> None:
    services = [TARGET_SPECS[s].docker_service for s in target_slugs]
    cmd = ["docker", "compose", "-f", str(LAB_COMPOSE), "up", "-d", *services]
    print(f"[Docker] Starting services: {' '.join(services)} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
        raise RuntimeError(f"Failed to start Docker lab services: {err}")


def fetch_juice_shop_session(
    base_url: str = "http://127.0.0.1:3000",
    *,
    email: str = "webva.lab.tester@juice-sh.op",
    password: str = "WebvaLabPassword123!",
) -> tuple[dict[str, str], dict[str, str], str]:
    """Authenticate (auto-registering if fresh container) against local OWASP Juice Shop."""
    base = assert_local_replay_url(base_url).rstrip("/")
    with httpx.Client(base_url=base, timeout=15.0, follow_redirects=False) as client:
        ver_resp = client.get("/rest/admin/application-version")
        ver_resp.raise_for_status()
        app_ver = str((ver_resp.json() or {}).get("version") or "unknown")

        login_resp = client.post("/rest/user/login", json={"email": email, "password": password})
        if login_resp.status_code != 200:
            client.post(
                "/api/Users",
                json={
                    "email": email,
                    "password": password,
                    "passwordRepeat": password,
                    "securityQuestion": {"id": 1},
                    "securityAnswer": "webva_lab",
                },
            )
            login_resp = client.post("/rest/user/login", json={"email": email, "password": password})
        login_resp.raise_for_status()
        token = str(((login_resp.json() or {}).get("authentication") or {}).get("token") or "").strip()
        if not token:
            raise RuntimeError("Juice Shop login succeeded without returning a JWT token.")
        return {"Authorization": f"Bearer {token}"}, {"token": token}, f"Juice Shop v{app_ver}"


def fetch_dvwa_session(
    base_url: str = "http://127.0.0.1:8081",
    *,
    username: str = "admin",
    password: str = "password",
    security_level: str = "low",
) -> tuple[dict[str, str], dict[str, str], str]:
    """Initialize DB if fresh container, authenticate against local DVWA, and set security level."""
    base = assert_local_replay_url(base_url).rstrip("/")
    with httpx.Client(base_url=base, timeout=15.0, follow_redirects=True) as client:
        r_login = client.get("/login.php")
        if r_login.status_code != 200:
            raise RuntimeError(f"DVWA /login.php returned HTTP {r_login.status_code}")

        # Auto-initialize DVWA database on a fresh container when redirected to setup.php
        if "setup.php" in str(r_login.url).lower() or "create_db" in r_login.text.lower():
            r_setup = client.get("/setup.php")
            setup_tok = _extract_dvwa_token(r_setup.text)
            setup_form = {"create_db": "Create / Reset Database"}
            if setup_tok:
                setup_form["user_token"] = setup_tok
            client.post("/setup.php", data=setup_form)
            time.sleep(1.0)
            r_login = client.get("/login.php")

        login_tok = _extract_dvwa_token(r_login.text)
        login_form = {"username": username, "password": password, "Login": "Login"}
        if login_tok:
            login_form["user_token"] = login_tok
        r_after = client.post("/login.php", data=login_form)

        # Handle fresh container DB init OR password mutated by earlier CSRF vulnerability replay
        if "setup.php" in str(r_after.url).lower() or "login.php" in str(r_after.url).lower():
            r_setup = client.get("/setup.php")
            setup_tok = _extract_dvwa_token(r_setup.text)
            setup_form = {"create_db": "Create / Reset Database"}
            if setup_tok:
                setup_form["user_token"] = setup_tok
            client.post("/setup.php", data=setup_form)
            time.sleep(1.5)
            r_login = client.get("/login.php")
            login_tok = _extract_dvwa_token(r_login.text)
            login_form = {"username": username, "password": password, "Login": "Login"}
            if login_tok:
                login_form["user_token"] = login_tok
            r_after = client.post("/login.php", data=login_form)

        if "login.php" in str(r_after.url).lower():
            raise RuntimeError("DVWA login failed (stayed on login.php); check DB/credentials.")

        # Set DVWA security level (default: low) to match zap-auth.json scan context
        r_sec = client.get("/security.php")
        sec_tok = _extract_dvwa_token(r_sec.text)
        sec_form = {"security": security_level, "seclev_submit": "Submit"}
        if sec_tok:
            sec_form["user_token"] = sec_tok
        client.post("/security.php", data=sec_form)

        # Verify authenticated session reaches protected vulnerability page without login redirect
        r_check = client.get("/vulnerabilities/sqli/", follow_redirects=False)
        if r_check.status_code in {301, 302, 303, 307, 308} and "login.php" in r_check.headers.get("location", "").lower():
            raise RuntimeError("DVWA authenticated session check failed (redirected to login.php).")

        phpsessid = client.cookies.get("PHPSESSID", "").strip()
        if not phpsessid:
            raise RuntimeError("DVWA login succeeded but PHPSESSID cookie was not captured.")
        return {}, {"PHPSESSID": phpsessid, "security": security_level}, f"DVWA (security={security_level})"


def fetch_fresh_session(slug: str, base_url: str) -> tuple[dict[str, str], dict[str, str], str]:
    if slug == "juice":
        return fetch_juice_shop_session(base_url)
    if slug == "dvwa":
        return fetch_dvwa_session(base_url)
    raise ValueError(f"Unsupported lab target slug: {slug}")


def _write_gt_template(
    *,
    cases,
    diffs=None,
    canaries=None,
    out_csv: Path,
    dataset_id: str = "",
    scan_mode: str = "unknown",
    include_pipeline_hints: bool = False,
) -> Path:
    """Write strictly blind Ground Truth review CSV (zero Replay/Canary inference columns by default).

    Required review columns: human_label (TP/FP/Uncertain/Informational), human_rationale,
    human_reviewer, review_status (PENDING / REVIEWED / APPROVED / UNCERTAIN; only APPROVED
    with reviewer and rationale enters OFFICIAL scoring).
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset_id",
        "case_id",
        "evidence_hash",
        "bucket",
        "alert_group_id",
        "rule_id",
        "raw_severity",
        "primary_cwe",
        "vuln_class",
        "title",
        "method",
        "uri",
        "param_name",
        "attack_payload",
        "scanner_evidence",
        "scan_mode",
        "request_has_session_header",
        "human_label",
        "human_rationale",
        "human_reviewer",
        "review_status",
    ]
    if include_pipeline_hints:
        fieldnames.extend(
            [
                "evidence_source",
                "atk_status",
                "base_status",
                "length_delta",
                "elapsed_ms_delta",
                "timing_anomaly_confirmed",
                "raw_reflection",
                "matches_canary_soft404",
            ]
        )
    diffs = diffs or {}
    canaries = canaries or {}
    rows: list[dict[str, str]] = []
    for c in cases:
        ds = dataset_id or c.dataset_id or ""
        row: dict[str, str] = {
            "dataset_id": ds,
            "case_id": c.case_id,
            "evidence_hash": c.evidence_hash,
            "bucket": "informational" if is_informational_observation(c) else "actionable",
            "alert_group_id": c.alert_group_id,
            "rule_id": c.rule_id,
            "raw_severity": c.raw_severity,
            "primary_cwe": c.primary_cwe or "",
            "vuln_class": c.normalized_vuln_class,
            "title": c.title,
            "method": c.method,
            "uri": redact_secrets(c.uri),
            "param_name": c.param_name,
            "attack_payload": redact_secrets(c.attack_payload[:200]),
            "scanner_evidence": redact_secrets(c.scanner_evidence[:240]),
            "scan_mode": scan_mode,
            "request_has_session_header": str(bool(c.original_auth_present)),
            "human_label": "",
            "human_rationale": "",
            "human_reviewer": "",
            "review_status": "PENDING",
        }
        if include_pipeline_hints:
            d = diffs.get(c.case_id)
            pkt = build_objective_evidence_packet(c, d, target_canaries=canaries)
            row["evidence_source"] = d.evidence_source if d else ""
            row["atk_status"] = str(d.attack_snapshot.status_code) if d else ""
            row["base_status"] = str(d.baseline_snapshot.status_code) if d else ""
            row["length_delta"] = str(d.length_delta) if d else ""
            row["elapsed_ms_delta"] = str(d.elapsed_ms_delta) if d else ""
            row["timing_anomaly_confirmed"] = str(d.timing_anomaly_confirmed) if d else "False"
            row["raw_reflection"] = str(d.raw_reflection) if d else "False"
            row["matches_canary_soft404"] = str(pkt.http_context.matches_nonexistent_fallback)
        rows.append(row)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto-fetch fresh local lab sessions (Juice Shop / DVWA), run Replay + Canary + GT template, and optionally run Pipeline or Benchmark."
    )
    p.add_argument(
        "--target",
        choices=["juice", "dvwa", "all"],
        default="all",
        help="Target lab application(s) (default: all).",
    )
    p.add_argument(
        "--mode",
        choices=["auth", "unauth", "both"],
        default="both",
        help="Which ZAP log split(s) to process (default: both).",
    )
    p.add_argument(
        "--up",
        action="store_true",
        help="Automatically run `docker compose -f lab/docker-compose.lab.yml up -d` before fetching sessions.",
    )
    p.add_argument(
        "--force-replay",
        action="store_true",
        help="Ignore any existing replay_cache.json / target_canary.json and replay everything freshly.",
    )
    p.add_argument(
        "--no-export-gt",
        action="store_true",
        help="Skip exporting unlabeled blind review CSV.",
    )
    p.add_argument(
        "--export-gt-only",
        action="store_true",
        help="Export strictly blind Ground Truth review CSV(s) offline without Docker or HTTP Replay.",
    )
    p.add_argument(
        "--gt-out-dir",
        default=None,
        help="Optional directory for exported blind review CSVs (writes <dataset_id>_blind_review.csv).",
    )
    p.add_argument(
        "--save-auth-json",
        action="store_true",
        help="Optionally write the fetched session JSON into output/<dataset>/live_auth.json for manual CLI reuse.",
    )
    p.add_argument(
        "--run-pipeline",
        action="store_true",
        help="After replay, immediately execute WebVAPipeline.run() (Case-Level + CEV-Prompt) using the fresh session.",
    )
    p.add_argument(
        "--run-benchmark",
        action="store_true",
        help="After replay, immediately invoke scripts/run_benchmark.py reusing the fresh cache.",
    )
    p.add_argument("--config-mode", choices=["alert_level", "case_baseline", "case_cev", "all"], default="all")
    p.add_argument("--ollama-url", default=None, help="Optional Ollama base_url override (for --run-pipeline / --run-benchmark).")
    p.add_argument("--concurrency", type=int, default=None, help="Optional Ollama concurrency override.")
    p.add_argument("--skip-llm", action="store_true", help="Pass --skip-llm when using --run-pipeline.")
    p.add_argument("--output-root", default=str(WEBVA_ROOT / "output"), help="Root output directory (default: webva_agents/output).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    target_slugs = ["juice", "dvwa"] if args.target == "all" else [args.target]
    modes = ["auth", "unauth"] if args.mode == "both" else [args.mode]
    out_root = Path(args.output_root)

    if args.export_gt_only:
        gt_dir = Path(args.gt_out_dir) if args.gt_out_dir else (out_root / "blind_review")
        gt_dir.mkdir(parents=True, exist_ok=True)
        for slug in target_slugs:
            spec = TARGET_SPECS[slug]
            cfg = load_config(WEBVA_ROOT / spec.config_rel)
            for mode in modes:
                log_path = WEBVA_ROOT / (spec.auth_log_rel if mode == "auth" else spec.unauth_log_rel)
                if not log_path.exists():
                    raise FileNotFoundError(f"Missing ZAP log: {log_path}")
                ds_id = f"{slug}_{mode}"
                files = discover_scan_files([log_path])
                cases, stats = disaggregate_alerts_to_cases(files, cfg.target, dataset_id=ds_id)
                out_csv = gt_dir / f"{ds_id}_blind_review.csv"
                _write_gt_template(
                    cases=cases,
                    out_csv=out_csv,
                    dataset_id=ds_id,
                    scan_mode=mode,
                    include_pipeline_hints=False,
                )
                print(
                    f"[BLIND CSV] {ds_id}: {len(cases)} actionable (excluded info={stats.informational_observations_count}) -> {out_csv}",
                    flush=True,
                )
        return 0

    if args.up:
        start_docker_services(target_slugs)

    # Pre-check health & acquire fresh sessions once per target (only when auth mode is requested)
    live_sessions: dict[str, tuple[dict[str, str], dict[str, str], str]] = {}
    for slug in target_slugs:
        spec = TARGET_SPECS[slug]
        cfg = load_config(WEBVA_ROOT / spec.config_rel)
        print(f"[{slug}] Checking local lab readiness at {cfg.target.target_base_url} ...", flush=True)
        _wait_for_service(cfg.target.target_base_url, spec.health_path, timeout_sec=90.0 if args.up else 10.0)
        if "auth" in modes:
            auth_h, auth_c, info_label = fetch_fresh_session(slug, cfg.target.target_base_url)
            live_sessions[slug] = (auth_h, auth_c, info_label)
            masked_preview = redact_secrets(
                ", ".join(
                    [*(f"{k}: {v}" for k, v in auth_h.items()), *(f"Cookie: {k}={v}" for k, v in auth_c.items())]
                )
            )
            print(f"[{slug}] Acquired fresh live session ({info_label}): {masked_preview}", flush=True)

    for slug in target_slugs:
        spec = TARGET_SPECS[slug]
        cfg_path = WEBVA_ROOT / spec.config_rel

        for mode in modes:
            log_path = WEBVA_ROOT / (spec.auth_log_rel if mode == "auth" else spec.unauth_log_rel)
            if not log_path.exists():
                raise FileNotFoundError(f"Missing ZAP log: {log_path}")

            dataset_dir = reserve_session(out_root / f"{slug}_{mode}")
            print(f"Session output: {dataset_dir}", flush=True)
            cache_path = dataset_dir / "replay_cache.json"
            canary_path = dataset_dir / "target_canary.json"

            cfg = load_config(cfg_path)
            if args.ollama_url:
                cfg.ollama.base_url = args.ollama_url.rstrip("/")
            if args.concurrency is not None:
                cfg.ollama.concurrency = max(1, args.concurrency)

            # Inject fresh auth strictly in-memory for auth runs; guarantee clean empty auth for unauth runs
            if mode == "auth":
                auth_h, auth_c, _ = live_sessions[slug]
                cfg.target.auth_headers = dict(auth_h)
                cfg.target.cookies = dict(auth_c)
                if args.save_auth_json:
                    auth_json_path = dataset_dir / "live_auth.json"
                    auth_json_path.write_text(
                        json.dumps({"auth_headers": auth_h, "cookies": auth_c}, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
            else:
                cfg.target.auth_headers = {}
                cfg.target.cookies = {}

            t0 = time.perf_counter()
            files = discover_scan_files([log_path])
            cases, stats = disaggregate_alerts_to_cases(files, cfg.target)
            with LocalHttpReplayer(target_config=cfg.target, replay_config=cfg.replay) as replayer:
                diffs = replayer.replay_all(
                    cases,
                    cache_path=cache_path,
                    use_cache=not args.force_replay,
                )
                canaries = replayer.probe_canaries_for_cases(
                    cases,
                    cache_path=canary_path,
                    use_cache=not args.force_replay,
                )
            elapsed = time.perf_counter() - t0

            sel_passive = sum(1 for d in diffs.values() if d.evidence_source == "zap_original_passive")
            live_cnt = sum(1 for d in diffs.values() if d.evidence_source != "zap_original_passive")
            auth_blocked = sum(1 for d in diffs.values() if d.auth_gate_blocked)
            err_cnt = sum(1 for d in diffs.values() if d.attack_snapshot.error is not None)
            timing_cnt = sum(1 for d in diffs.values() if d.timing_anomaly_confirmed)
            canary_summary = ", ".join(f"{o}->{c.status_code}" for o, c in canaries.items())

            print(
                f"\n[DONE REPLAY] {slug}_{mode}: actionable={len(cases)} (info={stats.informational_observations_count}, "
                f"oos={stats.dropped_out_of_scope_count}) | selective_passive={sel_passive}, live={live_cnt} | "
                f"auth_gate_blocked={auth_blocked}, errors={err_cnt}, timing_confirmed={timing_cnt} | "
                f"canary=[{canary_summary}] | {elapsed:.2f}s",
                flush=True,
            )

            if not args.no_export_gt:
                gt_target = (
                    Path(args.gt_out_dir) / f"{slug}_{mode}_blind_review.csv"
                    if args.gt_out_dir
                    else dataset_dir / "ground_truth_template.csv"
                )
                gt_tpl = _write_gt_template(
                    cases=cases,
                    diffs=diffs,
                    canaries=canaries,
                    out_csv=gt_target,
                    dataset_id=f"{slug}_{mode}",
                    scan_mode=mode,
                    include_pipeline_hints=False,
                )
                print(f"  -> Blind review CSV: {gt_tpl}", flush=True)

            if args.run_pipeline:
                run_dir = dataset_dir / "pipeline_run"
                pipeline = WebVAPipeline(cfg)
                rep, artifacts = pipeline.run(
                    scan_inputs=[log_path],
                    output_dir=run_dir,
                    replay_cache_path=cache_path,
                    canary_cache_path=canary_path,
                    skip_replay=True,
                    skip_llm=args.skip_llm,
                )
                s = rep.summary
                print(
                    f"  -> Pipeline run done: TP={s.tp_count}, Unc={s.uncertain_count}, FP={s.fp_count} "
                    f"({artifacts['html']})",
                    flush=True,
                )

            if args.run_benchmark:
                bench_cmd = [
                    sys.executable,
                    str(WEBVA_ROOT / "scripts" / "run_benchmark.py"),
                    "-c",
                    str(cfg_path),
                    "-i",
                    str(log_path),
                    "-o",
                    str(dataset_dir),
                    "--resume-session",
                    (dataset_dir / ".webva-session").read_text(encoding="ascii"),
                    "--replay-cache",
                    str(cache_path),
                    "--canary-cache",
                    str(canary_path),
                    "--skip-replay",
                    "--config-mode",
                    args.config_mode,
                ]
                gt_labeled = dataset_dir / "ground_truth.csv"
                if gt_labeled.exists():
                    bench_cmd.extend(["--ground-truth", str(gt_labeled)])
                if args.ollama_url:
                    bench_cmd.extend(["--ollama-url", args.ollama_url])
                if args.concurrency is not None:
                    bench_cmd.extend(["--concurrency", str(args.concurrency)])
                print(f"  -> Launching benchmark: {' '.join(bench_cmd)}", flush=True)
                rc = subprocess.call(bench_cmd)
                if rc != 0:
                    return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
