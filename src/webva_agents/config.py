"""Configuration models and YAML loader for WebVA-Agents (UPCEV + RAG-1)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SecurityRequirementsConfig(BaseModel):
    CR: Literal["L", "M", "H"] = "H"
    IR: Literal["L", "M", "H"] = "H"
    AR: Literal["L", "M", "H"] = "M"


class TechStackConfig(BaseModel):
    language: str = "generic"
    framework: str = "generic"
    database: str = "generic"
    runtime: str = "generic"
    web_server: str = "generic"


class AssetProfile(BaseModel):
    """Deployment context profile used for CVSS v3.1 Env, CISA SSVC v2.0, and Remediation."""

    asset_name: str = "Target Web Application"
    exposure: Literal["internet_facing", "internal", "isolated_test"] = "internet_facing"
    environment_tier: Literal["production", "staging", "development"] = "production"
    security_requirements: SecurityRequirementsConfig = Field(
        default_factory=SecurityRequirementsConfig
    )
    mission_wellbeing: Literal["Low", "Medium", "High"] = "High"
    waf_enabled: bool = False
    waf_mode: Literal["detection", "prevention"] | None = None
    tech_stack: TechStackConfig = Field(default_factory=TechStackConfig)

    @model_validator(mode="after")
    def _normalize_waf_mode(self) -> AssetProfile:
        if not self.waf_enabled:
            self.waf_mode = None
        elif self.waf_mode is None:
            self.waf_mode = "detection"
        return self


class TargetConfig(BaseModel):
    """Scope and auth settings for local DAST replay and exact excluded-path filtering."""

    target_base_url: str = "http://127.0.0.1:8080"
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1:8080", "localhost:8080"]
    )
    excluded_paths: list[str] = Field(
        default_factory=lambda: ["/logout", "/signout", "/logoff", "/api/logout"]
    )
    auth_headers: dict[str, str] = Field(default_factory=dict)
    cookies: dict[str, str] = Field(default_factory=dict)


class ReplayConfig(BaseModel):
    enabled: bool = True
    selective_passive_replay: bool = True
    timeout_seconds: float = 25.0
    baseline_value: str = "webva_benign_probe_12345"
    allow_redirects: bool = False
    cache_path: str = "output/replay_cache.json"
    window_radius_chars: int = 450
    max_cleaned_body_chars: int = 3500
    timing_threshold_ms: float = 3000.0
    timing_max_base_ms: float = 1500.0
    timing_slow_base_cap_ms: float = 12000.0
    timing_confirm_repeats: int = 2


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    embedding_model: str = "qwen3-embedding:0.6b"
    think: bool = True
    temperature: float = 0.0
    seed: int | None = 42
    num_ctx: int = 6144
    num_thread: int | None = None
    concurrency: int = 2
    verifier_max_output_tokens: int = 2048
    advisor_max_output_tokens: int = 2048
    verifier_repeat_penalty: float | None = None
    advisor_repeat_penalty: float | None = None
    timeout_seconds: float = 240.0
    max_schema_retries: int = 1
    max_network_retries: int = 2
    max_quote_repair_retries: int = 1
    enable_fingerprint_reuse: bool = True
    strict_reuse_same_path: bool = True


class RagConfig(BaseModel):
    index_dir: str = "data/knowledge_base/index"
    alpha: float = 0.6
    raw_cos_min: float = 0.38
    raw_bm25_min: float = 1.5
    min_retrieval_score: float = 0.45
    candidate_pool_size: int = 20
    remediation_top_k: int = 4
    lang_boost: float = 0.12


class RemediationConfig(BaseModel):
    waf_default_safe_mode: bool = True
    waf_rule_id_start: int = 100001
    waf_rule_id_end: int = 199999
    max_waf_retries: int = 1
    max_case_output_tokens: int = 4096
    waf_dynamic_verification: bool = False
    waf_sandbox_url: str = "http://127.0.0.1:8088"
    waf_sandbox_rules_path: str = "lab/waf_sandbox/generated_rule.conf"
    waf_sandbox_container: str = "webva_waf_sandbox"
    waf_sandbox_block_status: int = 418


class WebVAConfig(BaseModel):
    """Top-level configuration loaded from config.yaml."""

    target: TargetConfig = Field(default_factory=TargetConfig)
    asset_profile: AssetProfile = Field(default_factory=AssetProfile)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    remediation: RemediationConfig = Field(default_factory=RemediationConfig)


def load_config(path: str | Path | None = None) -> WebVAConfig:
    """Load WebVAConfig from a YAML file (with optional OLLAMA_BASE_URL env override)."""
    if path is None:
        cfg = WebVAConfig()
    else:
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = WebVAConfig.model_validate(raw)

    env_url = os.environ.get("OLLAMA_BASE_URL", "").strip()
    if env_url:
        cfg.ollama.base_url = env_url.rstrip("/")
    return cfg
