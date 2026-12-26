"""Verification layer (UPCEV): localhost HTTP replay, DOM cleaner, Ollama client, RAG-free verifier."""

from .http_replayer import (
    LocalHttpReplayer,
    assert_local_replay_url,
    extract_origin,
    load_canary_cache,
    load_replay_cache,
    save_canary_cache,
    save_replay_cache,
)
from .llm_verifier import (
    CaseLLMVerifier,
    build_objective_evidence_packet,
    compute_response_fingerprint,
    get_prompt_fingerprint,
    has_live_exploitation_proof,
    is_near_miss_evidence_quote,
    verify_evidence_quote_in_corpus,
)
from .ollama_client import OllamaClient
from .response_cleaner import clean_http_body, extract_contrastive_windows

__all__ = [
    "CaseLLMVerifier",
    "LocalHttpReplayer",
    "OllamaClient",
    "assert_local_replay_url",
    "build_objective_evidence_packet",
    "clean_http_body",
    "compute_response_fingerprint",
    "extract_contrastive_windows",
    "extract_origin",
    "get_prompt_fingerprint",
    "has_live_exploitation_proof",
    "is_near_miss_evidence_quote",
    "load_canary_cache",
    "load_replay_cache",
    "save_canary_cache",
    "save_replay_cache",
    "verify_evidence_quote_in_corpus",
]
