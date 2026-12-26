"""ModSecurityStaticValidator (8 static checks, ReDoS guard, pass,log default & OWASP CRS v4 fallback)."""

from __future__ import annotations

import re

from ..risk.cvss_v31 import WAF_MITIGATABLE_CWES
from ..schemas import RiskAssessment, VerificationCase, WafValidationResult

ALLOWED_VARIABLES: frozenset[str] = frozenset(
    {
        "ARGS",
        "ARGS_NAMES",
        "ARGS_GET",
        "ARGS_POST",
        "REQUEST_URI",
        "REQUEST_FILENAME",
        "REQUEST_HEADERS",
        "REQUEST_BODY",
        "REQUEST_COOKIES",
        "REQUEST_METHOD",
        "QUERY_STRING",
        "XML",
        "TX",
    }
)
PHASE2_ONLY_VARIABLES: frozenset[str] = frozenset({"REQUEST_BODY", "ARGS_POST", "XML"})
INPUT_DATA_VARIABLES: frozenset[str] = frozenset(
    {
        "ARGS",
        "ARGS_GET",
        "ARGS_POST",
        "ARGS_NAMES",
        "QUERY_STRING",
        "REQUEST_BODY",
        "REQUEST_HEADERS",
        "REQUEST_COOKIES",
    }
)
INJECTION_CWES: frozenset[str] = frozenset({"CWE-89", "CWE-79", "CWE-78", "CWE-77"})

ALLOWED_OPERATORS: frozenset[str] = frozenset(
    {
        "@rx",
        "@pm",
        "@streq",
        "@contains",
        "@beginsWith",
        "@endsWith",
        "@detectSQLi",
        "@detectXSS",
        "@eq",
        "@gt",
        "@ge",
    }
)
FORBIDDEN_OPERATORS: frozenset[str] = frozenset({"@inspectFile", "@rbl", "@geoLookup", "@lua"})
FORBIDDEN_DIRECTIVES_RE = re.compile(
    r"\b(SecRuleEngine|SecAction|SecDefaultAction|Include|IncludeOptional)\b", re.IGNORECASE
)
ALLOWED_TRANSFORMS: frozenset[str] = frozenset(
    {
        "t:none",
        "t:urldecodeuni",
        "t:normalisepath",
        "t:lowercase",
        "t:htmlentitydecode",
        "t:removenulls",
        "t:compresswhitespace",
    }
)

_REDOS_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\([^()]*[+*][^()]*\)[+*{]"),
    re.compile(r"\([^()]*\|[^()]*\)[+*]"),
]
_PLACEHOLDER_PATH_RE = re.compile(r"\{(id|uuid|hash|date|token)\}")
_SECRULE_LINE_RE = re.compile(
    r'^SecRule\s+(?P<vars>\S+)\s+"(?P<op>(?:\\.|[^"\\])*)"\s+"(?P<actions>(?:\\.|[^"\\])*)"\s*$'
)
_ID_ACTION_RE = re.compile(r"\bid\s*:\s*(\d+)\b", re.IGNORECASE)
_PHASE_ACTION_RE = re.compile(r"\bphase\s*:\s*(\d+)\b", re.IGNORECASE)
_STATUS_ACTION_RE = re.compile(r"\bstatus\s*:\s*\d+\b", re.IGNORECASE)
_TRANSFORM_RE = re.compile(r"\bt:[A-Za-z0-9_]+\b")

_WAF_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "CWE-200:exposed_env_file",
        "CWE-200:exposed_metrics_endpoint",
        "CWE-530",
        "CWE-601",
    }
)

_DEFAULT_CRS_MAP: dict[str, str] = {
    "CWE-89": "REQUEST-942-APPLICATION-ATTACK-SQLI",
    "CWE-79": "REQUEST-941-APPLICATION-ATTACK-XSS",
    "CWE-22": "REQUEST-930-APPLICATION-ATTACK-LFI",
    "CWE-78": "REQUEST-932-APPLICATION-ATTACK-RCE",
    "CWE-77": "REQUEST-932-APPLICATION-ATTACK-RCE",
    "CWE-918": "REQUEST-931-APPLICATION-ATTACK-RFI",
    "CWE-601": "REQUEST-931-APPLICATION-ATTACK-RFI",
    "CWE-611": "REQUEST-944-APPLICATION-ATTACK-JAVA",
    "CWE-502": "REQUEST-944-APPLICATION-ATTACK-JAVA",
    "CWE-530": "REQUEST-930-APPLICATION-ATTACK-LFI",
    "CWE-200:exposed_env_file": "REQUEST-930-APPLICATION-ATTACK-LFI",
}


def is_waf_applicable(case: VerificationCase, risk: RiskAssessment) -> bool:
    """Gate ModSecurity virtual patch generation for verified Act/Attend DAST vulnerabilities."""
    if risk.is_suppressed:
        return False
    if risk.ssvc_decision not in {"Act", "Attend"}:
        return False
    return (
        (case.primary_cwe in WAF_MITIGATABLE_CWES)
        or (case.canonical_vuln_key in _WAF_EXTRA_KEYS)
        or (case.primary_cwe in _WAF_EXTRA_KEYS)
    )


def map_default_crs_category(case: VerificationCase) -> str:
    """Return recommended OWASP CRS v4 rule group fallback."""
    if case.canonical_vuln_key in _DEFAULT_CRS_MAP:
        return _DEFAULT_CRS_MAP[case.canonical_vuln_key]
    if case.primary_cwe and case.primary_cwe in _DEFAULT_CRS_MAP:
        return _DEFAULT_CRS_MAP[case.primary_cwe]
    return "REQUEST-949-BLOCKING-EVALUATION"


def _has_balanced_unescaped_quotes(line: str) -> bool:
    count = 0
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            count += 1
    return count > 0 and (count % 2 == 0)


def _split_actions(actions_str: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    in_single = False
    escaped = False
    for ch in actions_str:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "'":
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == "," and not in_single:
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
        else:
            buf.append(ch)
    last = "".join(buf).strip()
    if last:
        tokens.append(last)
    return tokens


class ModSecurityStaticValidator:
    """8-step static ModSecurity SecRule validator + monotonic rule ID allocator (100001-199999)."""

    def __init__(
        self,
        *,
        rule_id_start: int = 100001,
        rule_id_end: int = 199999,
        default_safe_mode: bool = True,
    ) -> None:
        self.rule_id_start = rule_id_start
        self.rule_id_end = rule_id_end
        self.default_safe_mode = default_safe_mode
        self._next_rule_id = rule_id_start

    def _allocate_rule_id(self) -> int:
        if self._next_rule_id > self.rule_id_end:
            raise RuntimeError("Exhausted internal ModSecurity rule ID range 100001-199999")
        rid = self._next_rule_id
        self._next_rule_id += 1
        return rid

    def _inject_deterministic_id(self, lines: list[str], assigned_id: int) -> list[str]:
        updated: list[str] = []
        for idx, line in enumerate(lines):
            m = _SECRULE_LINE_RE.match(line)
            if not m:
                updated.append(line)
                continue
            vars_s, op_s, act_s = m.group("vars"), m.group("op"), m.group("actions")
            actions = [a for a in _split_actions(act_s) if not _ID_ACTION_RE.match(a)]
            if idx == 0:
                actions.insert(0, f"id:{assigned_id}")
            updated.append(f'SecRule {vars_s} "{op_s}" "{",".join(actions)}"')
        return updated

    def validate(
        self,
        draft_secrule: str | None,
        *,
        case: VerificationCase,
        is_uncertain: bool = False,
        target_crs_category: str | None = None,
        enforce_safe_pass_log: bool | None = None,
        allocate_id: bool = True,
    ) -> WafValidationResult:
        """Validate draft SecRule across 8 static security, syntax, and ReDoS checks."""
        fallback_crs = target_crs_category or map_default_crs_category(case)
        require_pass_log = is_uncertain or (
            self.default_safe_mode if enforce_safe_pass_log is None else enforce_safe_pass_log
        )
        deploy_warn = (
            "SAFE AUDIT MODE (pass,log): Luật WAF tự sinh mặc định chạy ở chế độ giám sát an toàn; "
            "chỉ chuyển sang 'deny,status:403' sau khi kiểm thử trên staging."
            if require_pass_log
            else "Khuyến nghị chạy thử với SecRuleEngine DetectionOnly trên staging trước khi chặn chủ động."
        )

        if not draft_secrule or not draft_secrule.strip():
            return WafValidationResult(
                applicable=True,
                syntax_valid=False,
                waf_static_status="FAILED",
                waf_dynamic_status="NOT_TESTED",
                crs_fallback_status="RECOMMENDED",
                deployment_status="NOT_DEPLOYED",
                fallback_crs_category=fallback_crs,
                validation_errors=["Empty draft_secrule_text."],
                deployment_warning=deploy_warn,
            )

        errors: list[str] = []
        raw_lines = [ln.strip() for ln in draft_secrule.strip().splitlines() if ln.strip()]

        if FORBIDDEN_DIRECTIVES_RE.search(draft_secrule):
            errors.append("Forbidden ModSecurity directive detected (only SecRule is permitted).")
        if len(raw_lines) > 2:
            errors.append(f"SecRule chain depth exceeds maximum of 2 lines (got {len(raw_lines)}).")

        parsed_lines: list[tuple[str, str, str]] = []
        for idx, line in enumerate(raw_lines, start=1):
            if not _has_balanced_unescaped_quotes(line):
                errors.append(f"Line {idx}: unbalanced double quotes.")
                continue
            m = _SECRULE_LINE_RE.match(line)
            if not m:
                errors.append(f'Line {idx}: does not match `SecRule VARIABLES "OPERATOR" "ACTIONS"`.')
                continue
            parsed_lines.append((m.group("vars"), m.group("op"), m.group("actions")))

        if not parsed_lines:
            return WafValidationResult(
                applicable=True,
                syntax_valid=False,
                waf_static_status="FAILED",
                waf_dynamic_status="NOT_TESTED",
                crs_fallback_status="RECOMMENDED",
                deployment_status="NOT_DEPLOYED",
                fallback_crs_category=fallback_crs,
                validation_errors=errors,
                deployment_warning=deploy_warn,
            )

        all_base_vars: set[str] = set()
        all_var_specs: list[str] = []
        root_phase: int | None = None
        has_request_filename = False
        used_streq_on_path = False

        for line_idx, (vars_str, op_str, act_str) in enumerate(parsed_lines):
            line_base_vars: set[str] = set()
            for raw_var in vars_str.split("|"):
                cleaned_var = raw_var.strip().lstrip("!&")
                base_var = cleaned_var.split(":", 1)[0].upper()
                line_base_vars.add(base_var)
                all_base_vars.add(base_var)
                all_var_specs.append(cleaned_var)
                if base_var not in ALLOWED_VARIABLES:
                    errors.append(f"Line {line_idx + 1}: disallowed variable `{base_var}`.")
                if base_var == "REQUEST_FILENAME":
                    has_request_filename = True

            op_clean = op_str.strip()
            op_token = op_clean.split(" ", 1)[0].lstrip("!")
            if op_token in FORBIDDEN_OPERATORS:
                errors.append(f"Line {line_idx + 1}: forbidden operator `{op_token}`.")
            elif op_token not in ALLOWED_OPERATORS:
                errors.append(f"Line {line_idx + 1}: unsupported operator `{op_token}`.")

            if op_token == "@streq" and (
                "REQUEST_FILENAME" in vars_str.upper() or "REQUEST_URI" in vars_str.upper()
            ):
                used_streq_on_path = True

            if op_token == "@rx":
                op_head = op_clean.split(" ", 1)[0]
                raw_after_op = op_str[op_str.find(op_head) + len(op_head) :]
                raw_pattern = raw_after_op[1:] if raw_after_op.startswith(" ") else raw_after_op
                pattern = raw_pattern.strip()
                if not pattern:
                    errors.append(f"Line {line_idx + 1}: empty @rx pattern.")
                else:
                    if raw_pattern != raw_pattern.rstrip(" \t"):
                        errors.append(
                            f"Line {line_idx + 1}: @rx pattern contains unintended trailing whitespace."
                        )
                    if len(pattern) > 300:
                        errors.append(f"Line {line_idx + 1}: @rx pattern exceeds 300 chars.")
                    for redos_re in _REDOS_PATTERNS:
                        if redos_re.search(pattern):
                            errors.append(
                                f"Line {line_idx + 1}: potential ReDoS nested/ambiguous quantifier in @rx."
                            )
                            break
                    try:
                        re.compile(pattern)
                    except re.error as exc:
                        errors.append(f"Line {line_idx + 1}: invalid @rx regex syntax ({exc}).")

            actions = _split_actions(act_str)
            actions_lower = [a.lower() for a in actions]

            if "REQUEST_FILENAME" in vars_str.upper():
                transforms = {t.lower() for t in _TRANSFORM_RE.findall(act_str)}
                required_rf_t = {"t:none", "t:urldecodeuni", "t:normalisepath"}
                missing_t = sorted(required_rf_t - transforms)
                if missing_t:
                    errors.append(
                        f"Line {line_idx + 1}: REQUEST_FILENAME missing anti-bypass transforms {missing_t}."
                    )

            for t in _TRANSFORM_RE.findall(act_str):
                if t.lower() not in ALLOWED_TRANSFORMS:
                    errors.append(f"Line {line_idx + 1}: unsupported transformation `{t}`.")

            if line_idx == 0:
                pm = _PHASE_ACTION_RE.search(act_str)
                if not pm:
                    errors.append("Root rule missing required `phase:1` or `phase:2`.")
                else:
                    root_phase = int(pm.group(1))
                    if root_phase not in {1, 2}:
                        errors.append(f"Unsupported phase:{root_phase} (only phase:1 or phase:2 allowed).")

                if len(parsed_lines) == 2 and "chain" not in actions_lower:
                    errors.append("2-line SecRule requires `chain` action on root rule.")
                if len(parsed_lines) == 1 and "chain" in actions_lower:
                    errors.append("Single-line SecRule MUST NOT include dangling `chain` action.")

                disruptive = [a for a in actions_lower if a in {"deny", "drop", "block", "pass"}]
                if len(disruptive) != 1:
                    errors.append(
                        f"Root rule must specify exactly 1 action in {{deny, block, pass}} (got {disruptive})."
                    )
                if "log" not in actions_lower:
                    errors.append("Root rule missing required `log` action.")

                if require_pass_log:
                    if any(a in {"deny", "drop", "block"} for a in actions_lower):
                        errors.append(
                            "Safe audit mode requires `pass,log`; `deny`/`drop`/`block` is forbidden."
                        )
                    if "pass" not in actions_lower:
                        errors.append("Safe audit mode requires `pass` action.")
                    if _STATUS_ACTION_RE.search(act_str):
                        errors.append("Safe `pass` rule MUST NOT include `status:` action.")
            elif "chain" in actions_lower and line_idx == len(parsed_lines) - 1:
                errors.append(f"Line {line_idx + 1}: final rule in chain MUST NOT include dangling `chain` action.")

        if root_phase == 1 and (all_base_vars & PHASE2_ONLY_VARIABLES):
            bad_vars = sorted(all_base_vars & PHASE2_ONLY_VARIABLES)
            errors.append(f"phase:1 cannot inspect body/POST variables {bad_vars}; use phase:2.")

        if _PLACEHOLDER_PATH_RE.search(case.normalized_path) and used_streq_on_path:
            errors.append(
                f"Endpoint `{case.normalized_path}` contains dynamic placeholder; MUST use `@rx` instead of `@streq`."
            )

        has_path_scope = has_request_filename or ("REQUEST_URI" in all_base_vars)
        has_param_scope = bool(
            case.param_name
            and any(spec.lower().endswith(f":{case.param_name.lower()}") for spec in all_var_specs)
        )
        if not has_path_scope and not has_param_scope:
            errors.append(
                f"Rule lacks endpoint (`{case.normalized_path}`) or parameter (`{case.param_name}`) scoping."
            )
        if case.primary_cwe in INJECTION_CWES and not (all_base_vars & INPUT_DATA_VARIABLES):
            errors.append(
                f"Injection flaw ({case.primary_cwe}) rule must inspect at least one input-data "
                f"variable ({sorted(INPUT_DATA_VARIABLES)})."
            )
        if not case.param_name and case.primary_cwe not in INJECTION_CWES:
            invented_args = [
                spec
                for spec in all_var_specs
                if ":" in spec and spec.split(":", 1)[0].upper() in {"ARGS", "ARGS_GET", "ARGS_POST"}
            ]
            if invented_args:
                errors.append(
                    f"Endpoint/resource exposure has no request parameter (`param_name=''`); "
                    f"do NOT chain invented parameter variable(s) {invented_args}. "
                    "Use a single-line REQUEST_FILENAME SecRule instead."
                )

        if case.method.upper() in {"POST", "PUT", "PATCH"} and (
            all_base_vars & {"ARGS", "ARGS_POST", "REQUEST_BODY"}
        ):
            deploy_warn += (
                " Lưu ý JSON/POST runtime: đảm bảo ModSecurity bật `SecRequestBodyAccess On` "
                "và bộ phân tích JSON (`ctl:requestBodyProcessor=JSON`, tích hợp sẵn trong OWASP CRS)."
            )

        if errors:
            return WafValidationResult(
                applicable=True,
                syntax_valid=False,
                waf_static_status="FAILED",
                waf_dynamic_status="NOT_TESTED",
                crs_fallback_status="RECOMMENDED",
                deployment_status="NOT_DEPLOYED",
                fallback_crs_category=fallback_crs,
                validation_errors=errors,
                deployment_warning=deploy_warn,
            )

        if not allocate_id:
            return WafValidationResult(
                applicable=True,
                syntax_valid=True,
                waf_static_status="PASSED",
                waf_dynamic_status="NOT_TESTED",
                crs_fallback_status="NOT_NEEDED",
                deployment_status="NOT_DEPLOYED",
                allocated_rule_id=None,
                validated_secrule_text="\n    ".join(raw_lines),
                fallback_crs_category=fallback_crs,
                validation_errors=[],
                deployment_warning=deploy_warn,
            )

        assigned_id = self._allocate_rule_id()
        final_lines = self._inject_deterministic_id(raw_lines, assigned_id)
        return WafValidationResult(
            applicable=True,
            syntax_valid=True,
            waf_static_status="PASSED",
            waf_dynamic_status="NOT_TESTED",
            crs_fallback_status="NOT_NEEDED",
            deployment_status="NOT_DEPLOYED",
            allocated_rule_id=assigned_id,
            validated_secrule_text="\n    ".join(final_lines),
            fallback_crs_category=fallback_crs,
            validation_errors=[],
            deployment_warning=deploy_warn,
        )
