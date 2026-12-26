"""Standalone ModSecurity Dynamic WAF Verification script for any saved WebVA-Agents results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from webva_agents.config import load_config
from webva_agents.remediation import ModSecurityDynamicTester
from webva_agents.schemas import VerificationCase
from webva_agents.verification import load_replay_cache


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dynamically test generated ModSecurity WAF rules from results.json against local Docker WAF sandbox."
    )
    p.add_argument(
        "--results",
        required=True,
        help="Path to WebVA-Agents results.json.",
    )
    p.add_argument(
        "--replay-cache",
        default=None,
        help="Optional path to replay_cache.json providing exact R_atk and R_base requests (defaults to results.json sibling).",
    )
    p.add_argument("-c", "--config", default="config.yaml", help="Path to target YAML config (e.g. configs/juice_shop.yaml or configs/dvwa.yaml).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)
    results_path = Path(args.results)
    data = json.loads(results_path.read_text(encoding="utf-8"))
    cache_path = Path(args.replay_cache) if args.replay_cache else (results_path.parent / "replay_cache.json")
    diffs = load_replay_cache(cache_path) if cache_path.exists() else {}

    items = [
        x
        for x in data.get("verified_tp_findings", [])
        if x.get("remediation")
        and x["remediation"].get("waf_validation", {}).get("applicable")
        and x["remediation"]["waf_validation"].get("syntax_valid")
    ]
    if not items:
        print("No syntax-valid WAF rules found in results.json.")
        return 0

    with ModSecurityDynamicTester(
        sandbox_url=cfg.remediation.waf_sandbox_url,
        rules_path=cfg.remediation.waf_sandbox_rules_path,
        container_name=cfg.remediation.waf_sandbox_container,
        block_status=cfg.remediation.waf_sandbox_block_status,
    ) as tester:
        if not tester.is_available():
            print(
                f"[ERROR] WAF sandbox not reachable at {cfg.remediation.waf_sandbox_url}.\n"
                "Start it first with: docker compose -f lab\\docker-compose.lab.yml --profile waf up -d"
            )
            return 2

        passed = 0
        for x in items:
            c = VerificationCase.model_validate(x["case"])
            wv = x["remediation"]["waf_validation"]
            res = tester.verify_rule(
                wv["validated_secrule_text"],
                case=c,
                replay_diff=diffs.get(c.case_id),
                auth_headers=cfg.target.auth_headers,
                cookies=cfg.target.cookies,
            )
            passed += int(res.passed)
            tag = "PASS" if res.passed else "FAIL"
            print(
                f"  [{tag}] WAF #{wv['allocated_rule_id']} ({c.case_id} {c.method} {c.normalized_path}) | "
                f"atk={res.attack_status} (blocked={res.attack_blocked}) | "
                f"base={res.benign_status} (allowed={res.benign_allowed})"
            )
            if res.error:
                print(f"         detail: {res.error}")

        print(f"\nDynamic WAF Pass Rate: {passed}/{len(items)} ({passed / len(items) * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
