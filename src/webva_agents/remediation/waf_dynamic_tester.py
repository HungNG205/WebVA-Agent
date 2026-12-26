"""Dynamic runtime verification of generated ModSecurity SecRules inside an isolated local WAF sandbox."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..schemas import ReplayDiff, VerificationCase, WafDynamicTestResult
from ..verification.http_replayer import assert_local_replay_url

_ROOT_SECRULE_RE = re.compile(
    r'^(SecRule\s+\S+\s+"(?:\\.|[^"\\])*"\s+")((?:\\.|[^"\\])*)("\s*)$'
)
_PASS_TOKEN_RE = re.compile(r"(^|,)\s*pass\s*(?=,|$)", re.IGNORECASE)
_STATUS_TOKEN_RE = re.compile(r"(^|,)\s*status\s*:\s*\d+\s*(?=,|$)", re.IGNORECASE)


def prepare_sandbox_rule(validated_secrule: str, *, block_status: int = 418) -> str:
    """Convert root rule's safe `pass,log` action to `deny,status:<block_status>,log` ONLY for sandbox testing.

    The reported rule stays strictly in safe `pass,log` audit mode; using a unique HTTP marker status
    (default 418) inside the isolated sandbox proves our exact generated rule triggered (not backend 403/500).
    """
    lines = [ln for ln in (validated_secrule or "").strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Cannot prepare empty SecRule for dynamic sandbox verification.")

    m = _ROOT_SECRULE_RE.match(lines[0].strip())
    if not m:
        raise ValueError(f"Unparseable root SecRule line: {lines[0]!r}")

    prefix, actions_str, suffix = m.group(1), m.group(2), m.group(3)
    cleaned_actions = _STATUS_TOKEN_RE.sub("", actions_str)
    cleaned_actions = re.sub(r",+", ",", cleaned_actions).strip(",")
    if _PASS_TOKEN_RE.search(cleaned_actions):
        sandbox_actions = _PASS_TOKEN_RE.sub(
            lambda mm: f"{mm.group(1)}deny,status:{block_status}",
            cleaned_actions,
            count=1,
        )
    else:
        sandbox_actions = f"{cleaned_actions},deny,status:{block_status}"

    rewritten_first = f"{prefix}{sandbox_actions}{suffix}"
    if len(lines) == 1:
        return rewritten_first + "\n"
    return "\n".join([rewritten_first, *[ln.strip() for ln in lines[1:]]]) + "\n"


def rewrite_url_to_sandbox(original_url: str, sandbox_base_url: str) -> str:
    """Rewrite scheme/host/port of a request URL to the local WAF sandbox origin while preserving path & query."""
    safe_sandbox = assert_local_replay_url(sandbox_base_url)
    sb = urlsplit(safe_sandbox)
    orig = urlsplit((original_url or "").strip())
    path = orig.path or "/"
    return urlunsplit((sb.scheme, sb.netloc, path, orig.query, ""))


class ModSecurityDynamicTester:
    """Tests generated ModSecurity SecRules dynamically via paired (R_atk -> block, R_base -> allow) replay."""

    def __init__(
        self,
        *,
        sandbox_url: str = "http://127.0.0.1:8088",
        rules_path: str | Path = "lab/waf_sandbox/generated_rule.conf",
        container_name: str = "webva_waf_sandbox",
        block_status: int = 418,
        timeout_seconds: float = 10.0,
        reload_wait_seconds: float = 0.25,
        http_client: httpx.Client | None = None,
        reload_fn: Callable[[], tuple[bool, str]] | None = None,
    ) -> None:
        assert_local_replay_url(sandbox_url)
        self.sandbox_url = sandbox_url.rstrip("/")
        self.rules_path = Path(rules_path)
        self.container_name = container_name
        self.block_status = int(block_status)
        self.timeout_seconds = float(timeout_seconds)
        self.reload_wait_seconds = float(reload_wait_seconds)
        self._reload_fn = reload_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=False,
            verify=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ModSecurityDynamicTester:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def is_available(self) -> bool:
        """Check whether the local WAF sandbox proxy is reachable."""
        try:
            resp = self._client.get(f"{self.sandbox_url}/", timeout=min(self.timeout_seconds, 4.0))
            return resp.status_code > 0
        except Exception:
            return False

    def _reload_sandbox(self) -> tuple[bool, str]:
        if self._reload_fn is not None:
            return self._reload_fn()
        try:
            proc = subprocess.run(
                ["docker", "exec", self.container_name, "nginx", "-s", "reload"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
                return False, f"nginx reload failed: {msg}"
            if self.reload_wait_seconds > 0:
                time.sleep(self.reload_wait_seconds)
            return True, "reloaded"
        except Exception as exc:
            return False, f"docker exec reload error: {type(exc).__name__}: {exc}"

    def _clear_rule_file(self) -> None:
        try:
            if self.rules_path.parent.exists():
                self.rules_path.write_text(
                    "# WebVA-Agents WAF dynamic sandbox idle.\n",
                    encoding="utf-8",
                )
                self._reload_sandbox()
        except Exception:
            pass

    @staticmethod
    def _clean_headers(raw_headers: dict[str, str] | None, extra: dict[str, str] | None) -> dict[str, str]:
        out: dict[str, str] = {}
        hop_by_hop = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding", "keep-alive"}
        # Apply raw snapshot headers first, then let fresh auth headers (`extra`) override case-insensitively.
        for src in (raw_headers or {}, extra or {}):
            for k, v in src.items():
                kl = k.strip().lower()
                if not kl or kl in hop_by_hop:
                    continue
                for existing in list(out.keys()):
                    if existing.lower() == kl:
                        del out[existing]
                out[k.strip()] = v
        return out

    def _send_probe(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: str,
        cookies: dict[str, str] | None,
    ) -> tuple[int, str | None]:
        target = rewrite_url_to_sandbox(url, self.sandbox_url)
        req_headers = dict(headers)
        if cookies and not any(k.lower() == "cookie" for k in req_headers):
            req_headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in cookies.items())
        try:
            self._client.cookies.clear()
            resp = self._client.request(
                method=method.upper(),
                url=target,
                headers=req_headers,
                content=body.encode("utf-8") if body else None,
            )
            return resp.status_code, None
        except Exception as exc:
            return 0, f"{type(exc).__name__}: {exc}"

    def verify_rule(
        self,
        validated_secrule: str,
        *,
        case: VerificationCase,
        replay_diff: ReplayDiff | None = None,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> WafDynamicTestResult:
        """Load sandbox rule into ModSecurity, replay R_atk (must block) and R_base (must allow)."""
        try:
            sandbox_rule = prepare_sandbox_rule(validated_secrule, block_status=self.block_status)
        except Exception as exc:
            return WafDynamicTestResult(
                tested=False,
                passed=False,
                sandbox_url=self.sandbox_url,
                error=str(exc),
            )

        self.rules_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.rules_path.write_text(sandbox_rule, encoding="utf-8")
            ok_reload, reload_msg = self._reload_sandbox()
            if not ok_reload:
                return WafDynamicTestResult(
                    tested=False,
                    passed=False,
                    sandbox_url=self.sandbox_url,
                    error=reload_msg,
                )

            if replay_diff is not None:
                atk = replay_diff.attack_snapshot
                base = replay_diff.baseline_snapshot
                use_auth = replay_diff.replay_auth_context != "unauthenticated"
                eff_auth_hdrs = auth_headers if use_auth else None
                eff_cookies = cookies if use_auth else None
                atk_method, atk_url, atk_body = atk.method, atk.url, atk.request_body
                atk_hdrs = self._clean_headers(atk.request_headers, eff_auth_hdrs)
                base_method, base_url, base_body = base.method, base.url, base.request_body
                base_hdrs = self._clean_headers(base.request_headers, eff_auth_hdrs)
            else:
                use_auth = case.original_auth_present is not False
                eff_auth_hdrs = auth_headers if use_auth else None
                eff_cookies = cookies if use_auth else None
                atk_method, atk_url, atk_body = case.method, case.uri, ""
                atk_hdrs = self._clean_headers({}, eff_auth_hdrs)
                base_method, base_url, base_body = "GET", f"{self.sandbox_url}/", ""
                base_hdrs = self._clean_headers({}, eff_auth_hdrs)

            atk_status, atk_err = self._send_probe(
                method=atk_method,
                url=atk_url,
                headers=atk_hdrs,
                body=atk_body,
                cookies=eff_cookies,
            )
            base_status, base_err = self._send_probe(
                method=base_method,
                url=base_url,
                headers=base_hdrs,
                body=base_body,
                cookies=eff_cookies,
            )
            if atk_err or base_err:
                return WafDynamicTestResult(
                    tested=True,
                    passed=False,
                    attack_status=atk_status,
                    benign_status=base_status,
                    sandbox_url=self.sandbox_url,
                    error=f"Sandbox HTTP error (atk={atk_err}, base={base_err})",
                )

            attack_blocked = atk_status == self.block_status
            benign_allowed = base_status > 0 and base_status != self.block_status
            passed = attack_blocked and benign_allowed

            err_parts: list[str] = []
            if not attack_blocked:
                err_parts.append(
                    f"Rule failed to match live R_atk ({atk_method} {urlsplit(atk_url).path}): "
                    f"got HTTP {atk_status}, expected sandbox block HTTP {self.block_status}."
                )
            if not benign_allowed:
                err_parts.append(
                    f"Rule falsely blocked benign R_base ({base_method} {urlsplit(base_url).path}): "
                    f"got HTTP {base_status}."
                )

            return WafDynamicTestResult(
                tested=True,
                passed=passed,
                attack_blocked=attack_blocked,
                benign_allowed=benign_allowed,
                attack_status=atk_status,
                benign_status=base_status,
                sandbox_url=self.sandbox_url,
                error=" ".join(err_parts) if err_parts else None,
            )
        finally:
            self._clear_rule_file()
