"""Stage-5 Remediation Advisor: Hybrid RAG (FAISS+BM25+CWE->CAPEC->ATT&CK+OWASP CS) strictly for verified TP Cases."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Literal

from ..config import AssetProfile, RemediationConfig
from ..ingestion.normalizer import PASSIVE_CONFIG_CLASSES
from ..rag.retriever import HybridRetriever, RetrievedChunk, build_clean_rag_query
from ..schemas import (
    AdvisorGenerationStatus,
    AttackTechniqueRef,
    CapecSource,
    CaseVerdict,
    ContentCompleteness,
    KbRetrievalStatus,
    RAGCitation,
    RemediationLLMPayload,
    RemediationPlan,
    RemediationStrategy,
    ReplayDiff,
    RiskAssessment,
    VerificationCase,
    WafValidationResult,
)
from ..verification.ollama_client import OllamaClient
from .waf_dynamic_tester import ModSecurityDynamicTester
from .waf_validator import (
    ModSecurityStaticValidator,
    is_waf_applicable,
    map_default_crs_category,
)

# Static prefix-cacheable system prompts for Stage-5 Advisor (split by waf_applicable to cut token bloat).
_ADVISOR_SYSTEM_PROMPT_NO_WAF = (
    "You are a concise Web Application Security Remediation & Threat-Modeling Advisor.\n"
    "1. Ground guidance and CAPEC/ATT&CK mapping strictly in the retrieved KB chunks; populate `cited_chunk_ids` "
    "with 1-3 exact `chunk_id` values copied WITHOUT square brackets (e.g., \"CWE::CWE-89::core\") from retrieved chunks "
    "that directly relate to the finding (leave `[]` only if no retrieved chunk is relevant).\n"
    "2. ALWAYS populate non-empty `summary` (<= 2 sentences), `secure_code_or_config_snippet` (2-8 lines of concrete "
    "remediation code or server/header config), and `verification_steps` (1-2 short concrete verification steps). "
    "Never repeat phrases or exceed schema length bounds.\n"
    "3. `waf_applicable` is false: set `draft_secrule_text` to null and `target_crs_category` to null. Return ONLY valid JSON."
)

_ADVISOR_SYSTEM_PROMPT_WAF = (
    "You are a concise Web Application Security Remediation & Threat-Modeling Advisor.\n"
    "1. Ground guidance and CAPEC/ATT&CK mapping strictly in the retrieved KB chunks; populate `cited_chunk_ids` "
    "with 1-3 exact `chunk_id` values copied WITHOUT square brackets (e.g., \"CWE::CWE-89::core\") from retrieved chunks "
    "that directly relate to the finding (leave `[]` only if no retrieved chunk is relevant).\n"
    "2. ALWAYS populate concise non-empty `summary` (<= 2 sentences), `secure_code_or_config_snippet` (2-8 lines), "
    "and `verification_steps` (1-2 short items). Never repeat phrases or exceed schema length bounds.\n"
    "3. If `waf_applicable` is true, NEVER leave `draft_secrule_text` null/empty. "
    "Use ONLY standard ModSecurity v3 operators from the exact allowed set: "
    "`@rx`, `@pm`, `@streq`, `@contains`, `@beginsWith`, `@endsWith`, `@detectSQLi`, `@detectXSS`, `@eq`, `@gt`, `@ge` "
    "(NEVER invent operators such as `@detectOSCommand` or `@detectLFI`; use `@rx` for OS command injection, path traversal, or LFI patterns). "
    "Output AT MOST 2 `SecRule` lines total (NEVER output 3 or 4 chained lines; combine regex patterns into one `@rx` on Line 2) "
    "and use ONLY single quotes `'...'` inside `msg:'...'` (NEVER put unescaped double quotes inside an action string). "
    "Line 1 on `REQUEST_FILENAME` MUST include `t:none,t:urlDecodeUni,t:normalisePath` and `pass,log`:\n"
    "   - Case A (Parameterized injection — when `param_name` is non-empty or injection CWE): output a 2-line SecRule where "
    "Line 1 MUST include `chain` in its action list and Line 2 inspects `ARGS:<param_name>` WITHOUT `chain`.\n"
    "     EXAMPLE A (SQLi):\n"
    '     SecRule REQUEST_FILENAME "@streq /api/v1/items" '
    '"phase:2,chain,t:none,t:urlDecodeUni,t:normalisePath,pass,log,msg:\'Virtual Patch\'"\n'
    '     SecRule ARGS:q "@detectSQLi" "t:none,t:urlDecodeUni"\n'
    "     EXAMPLE A2 (Command Injection / Path Traversal using @rx):\n"
    '     SecRule REQUEST_FILENAME "@streq /api/v1/exec" '
    '"phase:2,chain,t:none,t:urlDecodeUni,t:normalisePath,pass,log,msg:\'Virtual Patch\'"\n'
    '     SecRule ARGS:cmd "@rx (?:;|\\||&&|\\$\\(|`|\\.\\./)" "t:none,t:urlDecodeUni"\n'
    "   - Case B (Endpoint/resource exposure with empty `param_name` and non-injection CWE, e.g. exposed metrics/env/backup): "
    "output a SINGLE-LINE SecRule on `REQUEST_FILENAME` ONLY (NO `chain` and NEVER invent an `ARGS:` variable).\n"
    "     EXAMPLE B:\n"
    '     SecRule REQUEST_FILENAME "@streq /internal/status" '
    '"phase:1,t:none,t:urlDecodeUni,t:normalisePath,pass,log,msg:\'Virtual Patch\'"\n'
    "If `waf_applicable` is false, set `draft_secrule_text` to null. Return ONLY valid JSON."
)

# Backward-compatible alias pointing to full WAF advisor prompt.
_ADVISOR_SYSTEM_PROMPT = _ADVISOR_SYSTEM_PROMPT_WAF


def get_advisor_prompt_fingerprint() -> str:
    """Return deterministic SHA-256[:16] fingerprint covering both Stage-5 Advisor system prompts."""
    combined = f"{_ADVISOR_SYSTEM_PROMPT_NO_WAF}\n===WAF===\n{_ADVISOR_SYSTEM_PROMPT_WAF}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def _assess_content_completeness(
    payload: RemediationLLMPayload | None,
) -> tuple[ContentCompleteness, list[str]]:
    """Classify 4-level completeness (`complete`, `partial_content`, `summary_only`, `empty`) separately from fallback."""
    if payload is None:
        return "empty", ["summary", "secure_code_or_config_snippet", "verification_steps"]
    missing: list[str] = []
    has_summary = bool((payload.summary or "").strip())
    if not has_summary:
        missing.append("summary")
    has_snippet = bool((payload.secure_code_or_config_snippet or "").strip())
    if not has_snippet:
        missing.append("secure_code_or_config_snippet")
    has_steps = any(bool(str(s or "").strip()) for s in (payload.verification_steps or []))
    if not has_steps:
        missing.append("verification_steps")
    if not missing:
        return "complete", []
    if not has_summary and not has_snippet and not has_steps:
        return "empty", missing
    if has_summary and not has_snippet and not has_steps:
        return "summary_only", missing
    return "partial_content", missing


class RemediationAdvisor:
    """Runs Hybrid RAG + Remediation + ModSecurity WAF Validator strictly for verified TP Cases."""

    def __init__(
        self,
        *,
        ollama_client: OllamaClient,
        retriever: HybridRetriever | None = None,
        config: RemediationConfig | None = None,
        rag_top_k: int = 4,
        waf_validator: ModSecurityStaticValidator | None = None,
        dynamic_tester: ModSecurityDynamicTester | None = None,
    ) -> None:
        self.ollama = ollama_client
        self.retriever = retriever
        self.config = config or RemediationConfig()
        self.rag_top_k = rag_top_k
        self.waf_validator = waf_validator or ModSecurityStaticValidator(
            rule_id_start=self.config.waf_rule_id_start,
            rule_id_end=self.config.waf_rule_id_end,
            default_safe_mode=self.config.waf_default_safe_mode,
        )
        self.dynamic_tester = dynamic_tester

    @staticmethod
    def _determine_strategy(case: VerificationCase) -> RemediationStrategy:
        if case.normalized_vuln_class in PASSIVE_CONFIG_CLASSES or case.normalized_vuln_class in {
            "exposed_env_file",
            "exposed_metrics_endpoint",
            "exposed_api_docs",
            "backup_file_disclosure",
            "source_code_disclosure",
        }:
            return "config_hardening"
        return "code_fix"

    def _retrieve_full_kb(
        self,
        case: VerificationCase,
        asset_profile: AssetProfile,
    ) -> tuple[dict[str, RetrievedChunk], set[str], set[str], list[str], KbRetrievalStatus, list[str]]:
        """Retrieve CWE + CAPEC + ATT&CK taxonomy graph AND on-topic OWASP Cheat Sheet chunks."""
        if self.retriever is None:
            return {}, set(), set(), [], "retriever_disabled", []

        base_query = build_clean_rag_query(
            title=case.title,
            primary_cwe=case.primary_cwe,
            vuln_class=case.normalized_vuln_class,
            method=None,
        )
        # 1. Taxonomy & attack-chain chunks (CWE + CAPEC + MITRE ATT&CK) — preserved even if OWASP_CS has no match!
        tax_chunks = self.retriever.retrieve_for_analysis(
            base_query,
            cwe_id=case.primary_cwe,
            top_k=self.rag_top_k,
        )
        # 2. Remediation OWASP Cheat Sheets (language passed via preferred_lang tie-breaker, NOT injected as BM25 noise)
        rem_chunks = self.retriever.search(
            base_query,
            allowed_kbs={"OWASP_CS"},
            cwe_id=case.primary_cwe,
            top_k=self.rag_top_k,
            preferred_lang=asset_profile.tech_stack.language,
            include_direct_cwe=False,
        )

        chunk_map: dict[str, RetrievedChunk] = {}
        allowed_capecs: set[str] = set()
        allowed_attacks: set[str] = set()
        for c in [*tax_chunks, *rem_chunks]:
            if c.chunk_id not in chunk_map:
                chunk_map[c.chunk_id] = c
            allowed_capecs.update(c.capec_ids)
            allowed_attacks.update(c.attack_ids)

        chains: list[str] = []
        kb_graph_capecs: list[str] = []
        if case.primary_cwe:
            chain_info = self.retriever.lookup_capec_attack_chain(case.primary_cwe)
            kb_graph_capecs = [str(cid) for cid in (chain_info.get("capec_ids") or []) if str(cid).strip()]
            allowed_capecs.update(kb_graph_capecs)
            allowed_attacks.update(chain_info["attack_ids"])
            chains = chain_info["chains"]

        if not chunk_map:
            kb_status: KbRetrievalStatus = "no_suitable_kb_chunk"
        elif rem_chunks:
            kb_status = "kb_grounded"
        else:
            kb_status = "taxonomy_only_no_owasp_cs"

        return chunk_map, allowed_capecs, allowed_attacks, chains, kb_status, kb_graph_capecs

    def _prepare_case_context(
        self,
        *,
        case: VerificationCase,
        verdict: CaseVerdict,
        risk: RiskAssessment,
        asset_profile: AssetProfile,
    ) -> dict[str, Any]:
        """Step 1 (main thread): Run SQLite/FAISS/BM25 Hybrid RAG and assemble LLM prompt safely."""
        strategy = self._determine_strategy(case)
        waf_needed = is_waf_applicable(case, risk)
        default_crs = map_default_crs_category(case) if waf_needed else None

        chunk_map, allowed_capecs, allowed_attacks, chains, kb_status, kb_graph_capecs = self._retrieve_full_kb(
            case, asset_profile
        )

        # Cap Hybrid RAG injection strictly to <= 3 chunks (1 CWE + 1 OWASP_CS + 1 CAPEC/ATTACK, <= 380 chars each)
        cwe_c = next((c for c in chunk_map.values() if c.source_kb == "CWE"), None)
        owasp_c = next((c for c in chunk_map.values() if c.source_kb == "OWASP_CS"), None)
        tax_c = next((c for c in chunk_map.values() if c.source_kb in {"CAPEC", "ATTACK"}), None)
        selected_chunks: list[RetrievedChunk] = []
        for cand in (cwe_c, owasp_c, tax_c):
            if cand is not None and cand.chunk_id not in {s.chunk_id for s in selected_chunks}:
                selected_chunks.append(cand)
        for cand in chunk_map.values():
            if len(selected_chunks) >= 3:
                break
            if cand.chunk_id not in {s.chunk_id for s in selected_chunks}:
                selected_chunks.append(cand)

        prompt_visible_capecs: set[str] = set()
        for sc in selected_chunks:
            prompt_visible_capecs.update(sc.capec_ids)
            if sc.source_kb == "CAPEC" and sc.chunk_id.startswith("CAPEC::"):
                parts = sc.chunk_id.split("::")
                if len(parts) >= 2 and parts[1].strip():
                    prompt_visible_capecs.add(parts[1].strip())
        for ch_str in chains[:3]:
            for cid_cand in allowed_capecs:
                if cid_cand in ch_str:
                    prompt_visible_capecs.add(cid_cand)

        kb_text = "\n---\n".join(
            f"[{c.chunk_id}] ({c.source_kb}, lang={c.lang}) {c.section_title}\n{c.text[:380]}"
            for c in selected_chunks
        )
        chain_block = "\n".join(f"- {ch}" for ch in chains[:3]) if chains else "N/A"

        context_obj: dict[str, Any] = {
            "case_id": case.case_id,
            "title": case.title,
            "primary_cwe": case.primary_cwe,
            "vuln_class": case.normalized_vuln_class,
            "method": case.method,
            "normalized_path": case.normalized_path,
            "param_name": case.param_name,
            "ssvc_decision": risk.ssvc_decision,
            "root_cause": verdict.root_cause or verdict.reasoning[:260],
            "required_strategy": strategy,
            "tech_stack": asset_profile.tech_stack.model_dump(),
            "waf_applicable": waf_needed,
            "waf_safe_pass_log_only": self.config.waf_default_safe_mode,
            "default_crs_category": default_crs,
        }

        sys_prompt = _ADVISOR_SYSTEM_PROMPT_WAF if waf_needed else _ADVISOR_SYSTEM_PROMPT_NO_WAF
        user_prompt = (
            "Generate remediation guidance, CAPEC/ATT&CK mapping, and ModSecurity SecRule (if applicable).\n\n"
            f"=== CWE -> CAPEC -> ATT&CK GRAPH ===\n{chain_block}\n\n"
            f"=== RETRIEVED HYBRID RAG KB ===\n{kb_text or '(no KB chunks)'}\n\n"
            f"=== VERIFIED TP CASE CONTEXT ===\n{json.dumps(context_obj, ensure_ascii=False)}"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return {
            "case": case,
            "strategy": strategy,
            "waf_needed": waf_needed,
            "default_crs": default_crs,
            "chunk_map": chunk_map,
            "kb_status": kb_status,
            "allowed_capecs": allowed_capecs,
            "prompt_visible_capecs": prompt_visible_capecs,
            "kb_graph_capecs": kb_graph_capecs,
            "allowed_attacks": allowed_attacks,
            "sys_prompt": sys_prompt,
            "user_prompt": user_prompt,
            "messages": messages,
        }

    @staticmethod
    def _extract_grounded_metadata(
        payload: RemediationLLMPayload,
        chunk_map: dict[str, RetrievedChunk],
        allowed_capecs: set[str],
        allowed_attacks: set[str],
    ) -> tuple[list[RAGCitation], list[str], list[AttackTechniqueRef]]:
        """Validate LLM-returned citations, CAPEC IDs, and ATT&CK techniques strictly against retrieved KB."""
        validated_cites: list[RAGCitation] = []
        seen_cids: set[str] = set()
        chunk_map_ci = {k.lower(): v for k, v in chunk_map.items()}
        chunk_map_short: dict[str, RetrievedChunk | None] = {}
        for k, v in chunk_map.items():
            parts = k.split("::")
            if len(parts) >= 2:
                short_key = parts[1].strip().lower()
                if short_key:
                    if short_key in chunk_map_short and chunk_map_short[short_key] is not v:
                        chunk_map_short[short_key] = None
                    else:
                        chunk_map_short[short_key] = v

        for raw_cid in payload.cited_chunk_ids:
            cleaned_cid = (raw_cid or "").strip().strip("[]'\"` ")
            if not cleaned_cid:
                continue
            c = (
                chunk_map.get(cleaned_cid)
                or chunk_map_ci.get(cleaned_cid.lower())
                or chunk_map_short.get(cleaned_cid.lower())
            )
            if c is not None and c.chunk_id not in seen_cids:
                validated_cites.append(
                    RAGCitation(
                        chunk_id=c.chunk_id,
                        source_kb=c.source_kb,  # type: ignore[arg-type]
                        section_title=c.section_title,
                        retrieval_score=c.hybrid_score,
                    )
                )
                seen_cids.add(c.chunk_id)

        capec_ids = [
            cid for cid in payload.capec_ids if (not allowed_capecs or cid in allowed_capecs)
        ]
        if not capec_ids:
            for vc in validated_cites:
                if vc.source_kb == "CAPEC" and vc.chunk_id.startswith("CAPEC::"):
                    extracted = vc.chunk_id.split("::")[1]
                    if extracted not in capec_ids:
                        capec_ids.append(extracted)

        attack_techs = [
            t
            for t in payload.attack_techniques
            if (not allowed_attacks or t.technique_id in allowed_attacks)
        ]
        return validated_cites, capec_ids, attack_techs

    def _run_llm_and_syntax_check(
        self,
        prepared: dict[str, Any],
    ) -> tuple[RemediationPlan, str | None, str | None, bool]:
        """Step 2 (thread-safe worker): Run Ollama chat_structured + stateless WAF syntax/repair check."""
        t0 = time.perf_counter()
        case: VerificationCase = prepared["case"]
        strategy: RemediationStrategy = prepared["strategy"]
        waf_needed: bool = prepared["waf_needed"]
        default_crs: str | None = prepared["default_crs"]
        chunk_map: dict[str, RetrievedChunk] = prepared["chunk_map"]
        kb_status: KbRetrievalStatus = prepared.get("kb_status", "kb_grounded" if chunk_map else "no_suitable_kb_chunk")
        allowed_capecs: set[str] = prepared["allowed_capecs"]
        prompt_visible_capecs: set[str] = prepared.get("prompt_visible_capecs", allowed_capecs)
        kb_graph_capecs: list[str] = list(prepared.get("kb_graph_capecs") or [])
        allowed_attacks: set[str] = prepared["allowed_attacks"]
        sys_prompt: str = prepared.get("sys_prompt", _ADVISOR_SYSTEM_PROMPT_WAF if waf_needed else _ADVISOR_SYSTEM_PROMPT_NO_WAF)
        user_prompt: str = prepared["user_prompt"]
        messages: list[dict[str, str]] = prepared["messages"]

        res = self.ollama.chat_structured(
            messages,
            RemediationLLMPayload,
            max_output_tokens=self.ollama.config.advisor_max_output_tokens,
            think=False,
            repeat_penalty=self.ollama.config.advisor_repeat_penalty,
        )
        prompt_tok = res.prompt_eval_count
        eval_tok = res.eval_count
        dur_ms = res.total_duration_ms
        llm_calls = 1 + res.retries_used
        attempt_telemetry: list[dict[str, Any]] = [
            {"phase": "initial", **entry} for entry in getattr(res, "attempt_logs", [])
        ]

        initial_failed = res.parsed is None
        initial_error_type = res.error_type
        initial_error_detail = res.error
        llm_raw_completeness, _ = _assess_content_completeness(res.parsed)
        payload = res.parsed
        if payload is None:
            payload = RemediationLLMPayload(
                strategy=strategy,
                summary=f"Áp dụng hướng dẫn khắc phục OWASP/CWE cho {case.title} ({case.primary_cwe or 'N/A'}).",
                secure_code_or_config_snippet=(
                    case.solution_hint[:500].strip()
                    if (case.solution_hint and case.solution_hint.strip())
                    else "Rà soát và áp dụng cấu hình/mã nguồn an toàn theo chuẩn OWASP Cheat Sheet tương ứng."
                ),
                verification_steps=[
                    "Áp bản vá và chạy lại kiểm thử HTTP trên môi trường staging.",
                    "Rà soát mã nguồn và cấu hình theo OWASP Cheat Sheet tương ứng.",
                ],
                draft_secrule_text=None,
                target_crs_category=default_crs,
                cited_chunk_ids=[],
            )

        validated_cites, capec_ids, attack_techs = self._extract_grounded_metadata(
            payload, chunk_map, allowed_capecs, allowed_attacks
        )

        # Validate ModSecurity SecRule statically WITHOUT mutating monotonic rule ID counter
        final_secrule_draft = payload.draft_secrule_text
        final_crs = payload.target_crs_category or default_crs
        waf_result = WafValidationResult(applicable=False, syntax_valid=False)
        did_waf_repair = False
        recovered_via_repair = False
        retry_stop_reason: str | None = None
        max_case_tok = max(0, int(getattr(self.config, "max_case_output_tokens", 4096) or 4096))
        if waf_needed:
            waf_result = self.waf_validator.validate(
                final_secrule_draft,
                case=case,
                is_uncertain=False,
                target_crs_category=final_crs,
                allocate_id=False,
            )
            if not waf_result.syntax_valid and self.config.max_waf_retries > 0:
                if max_case_tok > 0 and eval_tok >= max_case_tok:
                    retry_stop_reason = f"case_output_token_budget_exhausted ({eval_tok}/{max_case_tok})"
                else:
                    did_waf_repair = True
                    repair_messages: list[dict[str, str]] = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                    if not initial_failed:
                        repair_messages.append({"role": "assistant", "content": payload.model_dump_json()})
                    repair_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "The `draft_secrule_text` failed static ModSecurity validation:\n- "
                                + "\n- ".join(waf_result.validation_errors)
                                + "\nOutput AT MOST 2 `SecRule` lines total (never 3-4 chained lines) and use ONLY single "
                                "quotes `'...'` inside `msg:'...'`."
                                + (
                                    "\nKeep all fields concise within schema maxLength/maxItems bounds and return complete "
                                    "valid JSON including grounded `summary`, `secure_code_or_config_snippet`, "
                                    "`verification_steps`, `capec_ids`, `attack_techniques`, `cited_chunk_ids`, "
                                    "and fixed `draft_secrule_text`."
                                    if initial_failed
                                    else "\nFix `draft_secrule_text` while keeping non-empty `summary`, "
                                    "`secure_code_or_config_snippet`, and `verification_steps`, and return valid JSON."
                                )
                            ),
                        }
                    )
                    rep_res = self.ollama.chat_structured(
                        repair_messages,
                        RemediationLLMPayload,
                        max_output_tokens=self.ollama.config.advisor_max_output_tokens,
                        think=False,
                        repeat_penalty=self.ollama.config.advisor_repeat_penalty,
                    )
                    prompt_tok += rep_res.prompt_eval_count
                    eval_tok += rep_res.eval_count
                    dur_ms += rep_res.total_duration_ms
                    llm_calls += 1 + rep_res.retries_used
                    attempt_telemetry.extend(
                        {"phase": "waf_static_repair", **entry}
                        for entry in getattr(rep_res, "attempt_logs", [])
                    )
                    if rep_res.parsed is not None:
                        final_secrule_draft = rep_res.parsed.draft_secrule_text
                        final_crs = rep_res.parsed.target_crs_category or default_crs
                        waf_result = self.waf_validator.validate(
                            final_secrule_draft,
                            case=case,
                            is_uncertain=False,
                            target_crs_category=final_crs,
                            allocate_id=False,
                        )
                        rep_cites, rep_capecs, rep_attacks = self._extract_grounded_metadata(
                            rep_res.parsed, chunk_map, allowed_capecs, allowed_attacks
                        )
                        if initial_failed:
                            # Recover full remediation fields from successful repair instead of keeping empty fallback
                            payload = rep_res.parsed
                            validated_cites = rep_cites
                            capec_ids = rep_capecs
                            attack_techs = rep_attacks
                            recovered_via_repair = True
                            llm_raw_completeness, _ = _assess_content_completeness(rep_res.parsed)
                        else:
                            # Preserve valid initial fields; backfill ONLY fields that were initially empty
                            updates: dict[str, Any] = {}
                            if not payload.summary.strip() and rep_res.parsed.summary.strip():
                                updates["summary"] = rep_res.parsed.summary
                            if (
                                not payload.secure_code_or_config_snippet.strip()
                                and rep_res.parsed.secure_code_or_config_snippet.strip()
                            ):
                                updates["secure_code_or_config_snippet"] = rep_res.parsed.secure_code_or_config_snippet
                            if not payload.verification_steps and rep_res.parsed.verification_steps:
                                updates["verification_steps"] = rep_res.parsed.verification_steps
                            if updates:
                                payload = payload.model_copy(update=updates)
                                llm_raw_completeness, _ = _assess_content_completeness(payload)
                            if not validated_cites and rep_cites:
                                validated_cites = rep_cites
                            if not capec_ids and rep_capecs:
                                capec_ids = rep_capecs
                            if not attack_techs and rep_attacks:
                                attack_techs = rep_attacks

        # Evaluate 4-level content completeness AFTER repair merge and BEFORE finalizing generation_status
        content_completeness, missing_content_fields = _assess_content_completeness(payload)

        # Determine transparent 5-level generation_status & confirmed fallback_reason
        fallback_used = False
        fallback_reason: str | None = None
        generation_status: AdvisorGenerationStatus
        if initial_failed and not recovered_via_repair:
            fallback_used = True
            err_type = initial_error_type or "llm_parse_failed"
            err_snippet = (initial_error_detail or "").strip()[:180]
            fallback_reason = f"{err_type}: {err_snippet}" if err_snippet else err_type
            if initial_error_type in {"timeout", "connection_error", "http_error"}:
                generation_status = "error_confirmed"
            else:
                generation_status = "fallback_used"
        else:
            missing_parts: list[str] = []
            if content_completeness == "empty":
                missing_parts.extend(missing_content_fields)
            if prompt_visible_capecs and not capec_ids:
                missing_parts.append("capec_ids")
            if chunk_map and not validated_cites:
                missing_parts.append("rag_citations")
            if missing_parts:
                generation_status = "partial_missing_fields"
                fallback_reason = "missing_fields:" + ",".join(missing_parts)
            elif res.retries_used > 0 or did_waf_repair or recovered_via_repair:
                generation_status = "succeeded_after_retry"
            else:
                generation_status = "succeeded_first_try"

        # Strictly separate LLM-cited CAPECs (`capec_ids`) from deterministic Knowledge-Graph mappings (`kb_mapped_capec_ids`)
        capec_source: CapecSource
        if capec_ids:
            capec_source = "llm_cited"
        elif kb_graph_capecs:
            capec_source = "kb_graph_mapped"
        else:
            capec_source = "unverified"

        raw_cited_cnt = sum(1 for raw_cid in (payload.cited_chunk_ids or []) if str(raw_cid or "").strip())

        plan = RemediationPlan(
            case_id=case.case_id,
            strategy=payload.strategy,
            summary=payload.summary,
            secure_code_or_config_snippet=payload.secure_code_or_config_snippet,
            verification_steps=payload.verification_steps,
            capec_ids=capec_ids,
            kb_mapped_capec_ids=kb_graph_capecs[:4],
            capec_source=capec_source,
            attack_techniques=attack_techs,
            waf_validation=waf_result,
            validated_citations=validated_cites,
            generation_status=generation_status,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            recovered_via_repair=recovered_via_repair,
            kb_retrieval_status=kb_status,
            raw_cited_count=raw_cited_cnt,
            content_completeness=content_completeness,
            llm_raw_completeness=llm_raw_completeness,
            missing_content_fields=missing_content_fields,
            retry_stop_reason=retry_stop_reason,
            attempt_telemetry=attempt_telemetry,
            llm_calls=llm_calls,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_eval_count=prompt_tok,
            eval_count=eval_tok,
            total_duration_ms=round(dur_ms, 2),
        )
        return plan, final_secrule_draft, final_crs, waf_needed

    def _run_dynamic_waf_check_and_repair(
        self,
        *,
        plan: RemediationPlan,
        case: VerificationCase,
        replay_diff: ReplayDiff | None,
        final_crs: str | None,
        user_prompt: str,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> None:
        """Optionally verify a syntax-valid rule dynamically in the local ModSecurity sandbox (with 1 repair retry)."""
        if self.dynamic_tester is None:
            return
        wv = plan.waf_validation
        if not wv.applicable or not wv.syntax_valid or not wv.validated_secrule_text:
            return

        dyn = self.dynamic_tester.verify_rule(
            wv.validated_secrule_text,
            case=case,
            replay_diff=replay_diff,
            auth_headers=auth_headers,
            cookies=cookies,
        )
        wv.dynamic_test = dyn
        if not dyn.tested:
            wv.waf_dynamic_status = "NOT_TESTED"
            return
        if dyn.passed:
            wv.waf_static_status = "PASSED"
            wv.waf_dynamic_status = "PASSED"
            wv.crs_fallback_status = "NOT_NEEDED"
            wv.deployment_status = "NOT_DEPLOYED"
            return

        # Attempt 1 dynamic-feedback LLM repair if configured
        if self.config.max_waf_retries > 0:
            repair_prompt = (
                f"{user_prompt}\n\n"
                "=== MODSECURITY DYNAMIC SANDBOX FAILURE (FIX REQUIRED) ===\n"
                f"Previous SecRule:\n{wv.validated_secrule_text}\n"
                f"Runtime sandbox error: {dyn.error}\n"
                "Fix ONLY `draft_secrule_text` so live R_atk triggers the rule while benign R_base is allowed. "
                "Keep safe `pass,log` mode and do NOT invent absent ARGS parameters."
            )
            rep_res = self.ollama.chat_structured(
                [
                    {"role": "system", "content": _ADVISOR_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                RemediationLLMPayload,
                max_output_tokens=self.ollama.config.advisor_max_output_tokens,
                think=False,
            )
            plan.llm_calls += 1 + rep_res.retries_used
            plan.prompt_eval_count += rep_res.prompt_eval_count
            plan.eval_count += rep_res.eval_count
            plan.total_duration_ms = round(plan.total_duration_ms + rep_res.total_duration_ms, 2)
            plan.attempt_telemetry.extend(
                {"phase": "waf_dynamic_repair", **entry}
                for entry in getattr(rep_res, "attempt_logs", [])
            )
            if rep_res.parsed is not None and rep_res.parsed.draft_secrule_text:
                rechecked = self.waf_validator.validate(
                    rep_res.parsed.draft_secrule_text,
                    case=case,
                    is_uncertain=False,
                    target_crs_category=rep_res.parsed.target_crs_category or final_crs,
                    allocate_id=False,
                )
                if rechecked.syntax_valid and rechecked.validated_secrule_text:
                    # Preserve already-allocated monotonic rule ID
                    if wv.allocated_rule_id is not None:
                        rechecked.allocated_rule_id = wv.allocated_rule_id
                        rechecked.validated_secrule_text = "\n    ".join(
                            self.waf_validator._inject_deterministic_id(
                                [ln.strip() for ln in rechecked.validated_secrule_text.splitlines() if ln.strip()],
                                wv.allocated_rule_id,
                            )
                        )
                    dyn2 = self.dynamic_tester.verify_rule(
                        rechecked.validated_secrule_text,
                        case=case,
                        replay_diff=replay_diff,
                        auth_headers=auth_headers,
                        cookies=cookies,
                    )
                    rechecked.dynamic_test = dyn2
                    if dyn2.tested and dyn2.passed:
                        rechecked.waf_static_status = "PASSED"
                        rechecked.waf_dynamic_status = "PASSED"
                        rechecked.crs_fallback_status = "NOT_NEEDED"
                        rechecked.deployment_status = "NOT_DEPLOYED"
                        plan.waf_validation = rechecked
                        return
                    wv = rechecked
                    plan.waf_validation = wv
                    dyn = dyn2

        # Dynamic verification failed while static syntax check passed:
        # Preserve syntax_valid=True / waf_static_status="PASSED" so static vs dynamic results remain distinct,
        # clear validated_secrule_text and recommend OWASP CRS v4 fallback.
        wv.waf_static_status = "PASSED"
        wv.waf_dynamic_status = "FAILED"
        wv.crs_fallback_status = "RECOMMENDED"
        wv.deployment_status = "NOT_DEPLOYED"
        wv.validated_secrule_text = None
        if dyn.error:
            wv.validation_errors.append(f"Dynamic sandbox verification failed: {dyn.error}")

    def generate(
        self,
        *,
        case: VerificationCase,
        verdict: CaseVerdict,
        risk: RiskAssessment,
        asset_profile: AssetProfile,
        replay_diff: ReplayDiff | None = None,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> RemediationPlan | None:
        """Run Hybrid RAG + Remediation + static (and optional dynamic) WAF validation for confirmed TP Cases."""
        if risk.is_suppressed or verdict.final_verdict != "TP":
            return None

        prepared = self._prepare_case_context(
            case=case,
            verdict=verdict,
            risk=risk,
            asset_profile=asset_profile,
        )
        plan, final_draft, final_crs, waf_needed = self._run_llm_and_syntax_check(prepared)
        if waf_needed:
            plan.waf_validation = self.waf_validator.validate(
                final_draft,
                case=case,
                is_uncertain=False,
                target_crs_category=final_crs,
                allocate_id=True,
            )
            self._run_dynamic_waf_check_and_repair(
                plan=plan,
                case=case,
                replay_diff=replay_diff,
                final_crs=final_crs,
                user_prompt=prepared["user_prompt"],
                auth_headers=auth_headers,
                cookies=cookies,
            )
        return plan

    def generate_batch(
        self,
        cases: list[VerificationCase],
        *,
        verdicts: dict[str, CaseVerdict],
        risks: dict[str, RiskAssessment],
        asset_profile: AssetProfile,
        max_workers: int | None = None,
        preloaded_plans: dict[str, RemediationPlan | None] | None = None,
        on_plan: Callable[[str, RemediationPlan | None], None] | None = None,
        replay_diffs: dict[str, ReplayDiff] | None = None,
        auth_headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
    ) -> dict[str, RemediationPlan | None]:
        """Thread-safe 3-step Stage-5 batch runner (main-thread RAG -> concurrent LLM -> main-thread WAF IDs & sandbox)."""
        preloaded = preloaded_plans or {}
        diffs = replay_diffs or {}
        workers = max(1, int(max_workers if max_workers is not None else self.ollama.config.concurrency))

        tp_cases = [
            c
            for c in cases
            if verdicts[c.case_id].final_verdict == "TP" and not risks[c.case_id].is_suppressed
        ]
        results: dict[str, RemediationPlan | None] = {}

        # Step 1 (main thread): retrieve Hybrid RAG & build prompts sequentially (SQLite-safe)
        to_run: list[dict[str, Any]] = []
        prepared_by_cid: dict[str, dict[str, Any]] = {}
        for c in tp_cases:
            if c.case_id in preloaded:
                results[c.case_id] = preloaded[c.case_id]
                continue
            prep = self._prepare_case_context(
                case=c,
                verdict=verdicts[c.case_id],
                risk=risks[c.case_id],
                asset_profile=asset_profile,
            )
            to_run.append(prep)
            prepared_by_cid[c.case_id] = prep

        # Step 2 + Step 3: stream worker completions via as_completed while committing WAF IDs & on_plan
        # strictly in deterministic tp_cases order so completed cases persist immediately without races.
        worker_outputs: dict[str, tuple[RemediationPlan, str | None, str | None, bool]] = {}
        next_commit_idx = 0

        def _flush_ready_prefix() -> None:
            nonlocal next_commit_idx
            while next_commit_idx < len(tp_cases):
                cur = tp_cases[next_commit_idx]
                if cur.case_id in preloaded:
                    next_commit_idx += 1
                    continue
                if cur.case_id not in worker_outputs:
                    break
                plan, final_draft, final_crs, waf_needed = worker_outputs[cur.case_id]
                if waf_needed:
                    plan.waf_validation = self.waf_validator.validate(
                        final_draft,
                        case=cur,
                        is_uncertain=False,
                        target_crs_category=final_crs,
                        allocate_id=True,
                    )
                    self._run_dynamic_waf_check_and_repair(
                        plan=plan,
                        case=cur,
                        replay_diff=diffs.get(cur.case_id),
                        final_crs=final_crs,
                        user_prompt=prepared_by_cid[cur.case_id]["user_prompt"],
                        auth_headers=auth_headers,
                        cookies=cookies,
                    )
                results[cur.case_id] = plan
                next_commit_idx += 1
                if on_plan is not None:
                    on_plan(cur.case_id, plan)

        _flush_ready_prefix()
        if to_run:
            if workers > 1 and len(to_run) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(to_run))) as pool:
                    fut_to_cid = {
                        pool.submit(self._run_llm_and_syntax_check, prep): prep["case"].case_id
                        for prep in to_run
                    }
                    for fut in as_completed(fut_to_cid):
                        cid = fut_to_cid[fut]
                        worker_outputs[cid] = fut.result()
                        _flush_ready_prefix()
            else:
                for prep in to_run:
                    cid = prep["case"].case_id
                    worker_outputs[cid] = self._run_llm_and_syntax_check(prep)
                    _flush_ready_prefix()

        _flush_ready_prefix()
        return {c.case_id: results[c.case_id] for c in tp_cases}
