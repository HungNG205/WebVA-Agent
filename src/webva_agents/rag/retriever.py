"""Online Hybrid RAG Retriever: Direct CWE PK lookup + FAISS Cosine (1.9) + BM25Okapi + Dual-Gate."""

from __future__ import annotations

import json
import pickle
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import RagConfig
from .indexer import HAS_FAISS, SourceKB, faiss, l2_normalize_rows, security_tokenize


@dataclass
class RetrievedChunk:
    """Single retrieved knowledge-base chunk with raw and hybrid scores."""

    chunk_id: str
    source_kb: SourceKB
    section_title: str
    text: str
    cwe_ids: list[str]
    capec_ids: list[str]
    attack_ids: list[str]
    lang: str | None
    raw_cosine: float
    raw_bm25: float
    hybrid_score: float


def build_clean_rag_query(
    *,
    title: str,
    primary_cwe: str | None = None,
    vuln_class: str | None = None,
    method: str | None = None,
) -> str:
    """Build clean technical RAG query from normalized scanner metadata."""
    parts: list[str] = [title]
    if primary_cwe:
        parts.append(primary_cwe)
    if vuln_class:
        parts.append(vuln_class.replace("_", " "))
    if method:
        parts.append(method)
    return " ".join(p for p in parts if p).strip()[:200]


# Curated Web AppSec CWE -> verified ATT&CK anchors (validated against local STIX DB)
# to supplement sparse official CAPEC v3.9 -> ATT&CK mappings.
_WEB_CWE_ATTACK_ANCHORS: dict[str, list[str]] = {
    "CWE-89": ["T1190"],
    "CWE-78": ["T1190", "T1059"],
    "CWE-77": ["T1190", "T1059"],
    "CWE-79": ["T1189", "T1059.007"],
    "CWE-22": ["T1190"],
    "CWE-918": ["T1190"],
    "CWE-601": ["T1566"],
    "CWE-200": ["T1552.001"],
    "CWE-497": ["T1592"],
    "CWE-530": ["T1552.001"],
    "CWE-538": ["T1552.001", "T1083"],
    "CWE-548": ["T1083"],
    "CWE-541": ["T1552.001"],
    "CWE-550": ["T1592"],
    "CWE-798": ["T1552.001"],
    "CWE-287": ["T1190", "T1078"],
    "CWE-502": ["T1190"],
    "CWE-1395": ["T1190"],
}

# Tight mechanism-equivalent CWE specializations (excludes broad abstract MITRE Pillars such as CWE-200/693/16/20
# so missing leaf CWEs never drift into unrelated cheat sheets under the same abstract pillar).
_CWE_TIGHT_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "CWE-564": ("CWE-89",),
    "CWE-80": ("CWE-79",),
    "CWE-23": ("CWE-22",),
    "CWE-36": ("CWE-22",),
    "CWE-1275": ("CWE-614", "CWE-352"),
    "CWE-1004": ("CWE-614", "CWE-384"),
    "CWE-598": ("CWE-384",),
    "CWE-1295": ("CWE-209",),
}

# Broad MITRE Pillar/Category CWEs that co-tag multiple distinct security mechanisms in OWASP Cheat Sheets.
# Matches via these umbrella CWEs require subject-token alignment with the target document/section topic.
_BROAD_UMBRELLA_CWES: frozenset[str] = frozenset({"CWE-693", "CWE-200", "CWE-284", "CWE-16", "CWE-20", "CWE-264"})

_STANDARD_WEBSEC_ACRONYMS: dict[str, tuple[str, ...]] = {
    "csp": ("content", "security", "policy"),
    "hsts": ("strict", "transport", "security"),
    "csrf": ("cross", "site", "request", "forgery"),
    "xsrf": ("cross", "site", "request", "forgery"),
    "xss": ("cross", "site", "scripting"),
    "sqli": ("sql", "injection"),
    "ssrf": ("server", "side", "request", "forgery"),
    "xxe": ("xml", "external", "entity"),
    "idor": ("insecure", "direct", "object", "reference"),
    "cors": ("cross", "origin"),
    "sri": ("sub", "resource", "integrity", "subresource"),
}

_SUBJECT_STOPWORDS: frozenset[str] = frozenset(
    {
        "cwe",
        "capec",
        "owasp",
        "get",
        "post",
        "put",
        "delete",
        "head",
        "patch",
        "header",
        "headers",
        "missing",
        "absence",
        "absent",
        "not",
        "set",
        "found",
        "detected",
        "potential",
        "vulnerability",
        "vulnerabilities",
        "issue",
        "misconfiguration",
        "application",
        "web",
        "server",
        "http",
        "field",
        "response",
        "request",
        "via",
        "with",
        "without",
        "from",
        "for",
        "and",
        "the",
        "remediation",
        "prevention",
        "defense",
        "cheat",
        "sheet",
        "information",
        "disclosure",
        "leak",
        "leaks",
        "attribute",
        "flag",
        "rule",
        "define",
        "failure",
        "protection",
        "mechanism",
    }
)
_GENERIC_POLICY_WORDS: frozenset[str] = frozenset({"security", "policy", "content"})


def _extract_subject_tokens(text: str) -> set[str]:
    """Extract normalized technical subject tokens (+ standard acronym expansions) without scanner framing noise."""
    cleaned = re.sub(r"\bcwe[-_\s]*\d+\b", " ", (text or "").lower())
    raw_tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", cleaned) if t not in _SUBJECT_STOPWORDS and not t.isdigit()
    ]
    tokens = set(raw_tokens)
    for tok in list(tokens):
        if tok in _STANDARD_WEBSEC_ACRONYMS:
            tokens.update(_STANDARD_WEBSEC_ACRONYMS[tok])
    for acr, expansion in _STANDARD_WEBSEC_ACRONYMS.items():
        if all(w in tokens for w in expansion[:3]):
            tokens.add(acr)
    return tokens


def _tokens_align(query_tokens: set[str], target_tokens: set[str]) -> bool:
    if not query_tokens or not target_tokens:
        return False
    shared = query_tokens & target_tokens
    if not shared:
        return False
    if len(shared - _GENERIC_POLICY_WORDS) >= 1:
        return True
    return len(shared) >= 3


def _is_chunk_domain_compatible(
    chunk: RetrievedChunk,
    *,
    requested_cwe: str | None,
    allowed_cwe_family: set[str],
    query_low: str,
) -> bool:
    """Ensure retrieved KB chunks match the vulnerability's CWE domain and technical mechanism generally."""
    if not requested_cwe:
        return True
    chunk_cwes = {c.upper() for c in (chunk.cwe_ids or []) if c}
    if chunk_cwes and chunk_cwes.isdisjoint(allowed_cwe_family):
        return False

    matched_cwes = chunk_cwes & allowed_cwe_family
    needs_topic_check = (not chunk_cwes) or (matched_cwes <= _BROAD_UMBRELLA_CWES)
    if needs_topic_check and chunk.source_kb in {"OWASP_CS", "CAPEC", "ATTACK"}:
        q_tokens = _extract_subject_tokens(query_low)
        if not q_tokens:
            return False
        if chunk.source_kb == "OWASP_CS":
            doc_slug = chunk.chunk_id.split("::")[1] if "::" in chunk.chunk_id else ""
            doc_tokens = _extract_subject_tokens(doc_slug.replace("_", " ").replace("-", " "))
            if doc_tokens:
                return _tokens_align(q_tokens, doc_tokens)
            leaf_heading = chunk.section_title.split(">")[-1] if chunk.section_title else ""
            return _tokens_align(q_tokens, _extract_subject_tokens(leaf_heading))
        return _tokens_align(q_tokens, _extract_subject_tokens(chunk.section_title))
    return True


class HybridRetriever:
    """Hybrid Retriever combining FAISS IndexFlatIP Cosine (1.9), BM25Okapi, Dual-Gate, and CWE graph."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        config: RagConfig | None = None,
        embed_query_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.config = config or RagConfig()
        self.embed_query_fn = embed_query_fn

        self.db_path = self.index_dir / "kb_metadata.sqlite"
        self.bm25_path = self.index_dir / "kb_bm25.pkl"
        self.faiss_path = self.index_dir / "kb_faiss.index"
        self.numpy_path = self.index_dir / "kb_vectors.npy"

        self._bm25 = None
        self._vectors: np.ndarray | None = None
        self._faiss_index = None
        self._conn: sqlite3.Connection | None = None
        self._chunk_cache: dict[str, RetrievedChunk | None] = {}
        self._chain_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._query_vec_cache: dict[str, np.ndarray] = {}
        self._load_indexes()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _load_indexes(self) -> None:
        if self.bm25_path.exists():
            with self.bm25_path.open("rb") as fh:
                blob = pickle.load(fh)
            self._bm25 = blob.get("bm25")

        if HAS_FAISS and faiss is not None and self.faiss_path.exists():
            self._faiss_index = faiss.read_index(str(self.faiss_path))
        elif self.numpy_path.exists():
            self._vectors = np.load(self.numpy_path).astype(np.float32)

    @property
    def has_vectors(self) -> bool:
        if self._faiss_index is not None and self._faiss_index.ntotal > 0:
            return True
        return self._vectors is not None and len(self._vectors) > 0

    def get_stats(self) -> dict[str, Any]:
        """Return loaded KB statistics (chunk counts and backend type)."""
        if not self.db_path.exists():
            return {"available": False, "total_chunks": 0, "backend": "none"}
        rows = self._get_conn().execute("SELECT key, value FROM kb_meta").fetchall()
        meta = {str(r["key"]): str(r["value"]) for r in rows}
        return {
            "available": True,
            "total_chunks": int(meta.get("total_chunks", "0")),
            "counts": json.loads(meta.get("counts_json", "{}")),
            "backend": "faiss" if self._faiss_index is not None else ("numpy" if self._vectors is not None else "bm25_only"),
        }

    def _resolve_query_vector(self, clean_q: str) -> np.ndarray | None:
        if not self.has_vectors or not clean_q:
            return None
        cached = self._query_vec_cache.get(clean_q)
        if cached is not None:
            return cached
        if self.embed_query_fn is None:
            return None
        try:
            raw_v = self.embed_query_fn(clean_q)
        except Exception:
            return None
        if not raw_v:
            return None
        vec = l2_normalize_rows(np.asarray(raw_v, dtype=np.float32))
        self._query_vec_cache[clean_q] = vec
        return vec

    def get_chunk_by_id(self, chunk_id: str) -> RetrievedChunk | None:
        if chunk_id in self._chunk_cache:
            return self._chunk_cache[chunk_id]
        if not self.db_path.exists():
            return None
        row = self._get_conn().execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        chunk = (
            None
            if row is None
            else self._row_to_chunk(row, raw_cos=1.0, raw_bm25=0.0, hybrid_score=1.0)
        )
        self._chunk_cache[chunk_id] = chunk
        return chunk

    def get_direct_cwe_chunk(self, primary_cwe: str | None) -> RetrievedChunk | None:
        if not primary_cwe:
            return None
        return self.get_chunk_by_id(f"CWE::{primary_cwe.upper()}::core")

    def lookup_capec_attack_chain(
        self, cwe_id: str, max_items: int = 4
    ) -> dict[str, Any]:
        """Deterministic graph traversal CWE -> CAPEC -> MITRE ATT&CK."""
        empty: dict[str, Any] = {"capec_ids": [], "attack_ids": [], "chains": [], "entries": []}
        if not self.db_path.exists() or not cwe_id:
            return empty
        norm_cwe = cwe_id.strip().upper()
        cache_key = (norm_cwe, max_items)
        if cache_key in self._chain_cache:
            return dict(self._chain_cache[cache_key])

        conn = self._get_conn()
        capec_rows = conn.execute(
            """
            SELECT g.capec_id,
                   (SELECT COUNT(*) FROM capec_attack_graph a WHERE a.capec_id = g.capec_id) AS att_cnt
            FROM cwe_capec_graph g
            WHERE g.cwe_id = ?
            ORDER BY att_cnt DESC, CAST(SUBSTR(g.capec_id, 7) AS INTEGER) ASC
            """,
            (norm_cwe,),
        ).fetchall()

        verified_anchors: list[str] = []
        for tid in _WEB_CWE_ATTACK_ANCHORS.get(norm_cwe, []):
            exists = conn.execute(
                "SELECT 1 FROM chunks WHERE chunk_id = ?", (f"ATTACK::{tid}::desc",)
            ).fetchone()
            if exists is not None:
                verified_anchors.append(tid)

        capec_ids: list[str] = []
        attack_ids: list[str] = []
        chains: list[str] = []
        entries: list[dict[str, Any]] = []

        for r in capec_rows:
            capec_id = str(r["capec_id"])
            chunk_row = conn.execute(
                "SELECT chunk_id, section_title, text FROM chunks WHERE chunk_id = ?",
                (f"CAPEC::{capec_id}::flow",),
            ).fetchone()
            att_rows = conn.execute(
                "SELECT attack_id FROM capec_attack_graph WHERE capec_id = ? ORDER BY attack_id ASC",
                (capec_id,),
            ).fetchall()
            row_att_ids = [str(a["attack_id"]) for a in att_rows] or list(verified_anchors)
            if chunk_row is None:
                continue

            if capec_id not in capec_ids:
                capec_ids.append(capec_id)
            for tid in row_att_ids:
                if tid not in attack_ids:
                    attack_ids.append(tid)

            att_label = ", ".join(row_att_ids) if row_att_ids else "N/A"
            chains.append(f"{norm_cwe} -> {capec_id} ({chunk_row['section_title']}) -> {att_label}")
            entries.append(
                {
                    "chunk_id": str(chunk_row["chunk_id"]),
                    "capec_id": capec_id,
                    "name": str(chunk_row["section_title"]),
                    "attack_ids": row_att_ids,
                }
            )
            if len(entries) >= max_items:
                break

        if not attack_ids and verified_anchors:
            attack_ids.extend(verified_anchors)
            chains.append(f"{norm_cwe} -> {', '.join(verified_anchors)}")

        result = {
            "capec_ids": capec_ids,
            "attack_ids": attack_ids,
            "chains": chains,
            "entries": entries,
        }
        self._chain_cache[cache_key] = result
        return dict(result)

    def _filter_row_indices(
        self,
        *,
        allowed_kbs: set[SourceKB],
        cwe_id: str | None,
    ) -> list[int]:
        if not self.db_path.exists() or not allowed_kbs:
            return []
        kb_placeholders = ",".join("?" for _ in allowed_kbs)
        kb_params = sorted(allowed_kbs)
        conn = self._get_conn()
        if cwe_id:
            rows = conn.execute(
                f"""
                SELECT c.row_idx FROM chunks c
                INNER JOIN chunk_cwe_index ci ON c.row_idx = ci.row_idx
                WHERE ci.cwe_id = ? AND c.source_kb IN ({kb_placeholders})
                ORDER BY c.row_idx ASC
                """,
                [cwe_id.upper(), *kb_params],
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT row_idx FROM chunks WHERE source_kb IN ({kb_placeholders}) ORDER BY row_idx ASC",
                kb_params,
            ).fetchall()
        return [int(r["row_idx"]) for r in rows]

    def _fetch_rows_by_indices(self, indices: list[int]) -> dict[int, sqlite3.Row]:
        if not indices:
            return {}
        placeholders = ",".join("?" for _ in indices)
        rows = self._get_conn().execute(
            f"SELECT * FROM chunks WHERE row_idx IN ({placeholders})", indices
        ).fetchall()
        return {int(r["row_idx"]): r for r in rows}

    def _score_candidate_pool(
        self,
        *,
        query: str,
        pool_indices: list[int],
        query_vec: np.ndarray | None,
        min_hybrid_score: float,
        preferred_lang: str | None = None,
    ) -> list[RetrievedChunk]:
        if not pool_indices:
            return []

        bm25_scores: dict[int, float] = {idx: 0.0 for idx in pool_indices}
        if self._bm25 is not None:
            q_tokens = security_tokenize(query)
            if q_tokens:
                all_bm25 = self._bm25.get_scores(q_tokens)
                for idx in pool_indices:
                    if 0 <= idx < len(all_bm25):
                        bm25_scores[idx] = float(all_bm25[idx])

        cos_scores: dict[int, float] = {idx: 0.0 for idx in pool_indices}
        use_vectors = query_vec is not None and self.has_vectors
        if use_vectors and query_vec is not None:
            idx_arr = np.asarray(pool_indices, dtype=np.int64)
            if self._faiss_index is not None and HAS_FAISS and faiss is not None:
                q_2d = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
                sel = faiss.IDSelectorArray(idx_arr)
                params = faiss.SearchParameters()
                params.sel = sel
                distances, indices = self._faiss_index.search(
                    q_2d, len(pool_indices), params=params
                )
                for doc_idx, score in zip(indices[0].tolist(), distances[0].tolist()):
                    if doc_idx >= 0 and doc_idx in cos_scores:
                        cos_scores[doc_idx] = max(0.0, min(1.0, float(score)))
            elif self._vectors is not None:
                dots = self._vectors[idx_arr] @ query_vec
                for idx, val in zip(pool_indices, dots.tolist()):
                    cos_scores[idx] = max(0.0, min(1.0, float(val)))

        n_cand = self.config.candidate_pool_size
        top_bm25 = sorted(pool_indices, key=lambda i: bm25_scores[i], reverse=True)[:n_cand]
        if use_vectors:
            top_vec = sorted(pool_indices, key=lambda i: cos_scores[i], reverse=True)[:n_cand]
            cand_set = sorted(set(top_vec) | set(top_bm25))
        else:
            cand_set = top_bm25

        if not cand_set:
            return []

        # Dual-Gate raw relevance threshold BEFORE Min-Max normalization.
        gated = [
            idx
            for idx in cand_set
            if (
                (use_vectors and cos_scores[idx] >= self.config.raw_cos_min)
                or (bm25_scores[idx] >= self.config.raw_bm25_min)
            )
        ]
        if not gated:
            return []

        def _minmax(vals: dict[int, float], indices: list[int], raw_thr: float) -> dict[int, float]:
            arr = [vals[i] for i in indices]
            lo, hi = min(arr), max(arr)
            if len(indices) == 1 or (hi - lo) < 1e-6:
                return {i: (1.0 if vals[i] >= raw_thr else 0.0) for i in indices}
            if lo >= raw_thr and hi > 1e-6:
                return {i: vals[i] / hi for i in indices}
            return {i: (vals[i] - lo) / (hi - lo) for i in indices}

        norm_bm25 = _minmax(bm25_scores, gated, self.config.raw_bm25_min)
        if use_vectors:
            norm_cos = _minmax(cos_scores, gated, self.config.raw_cos_min)
            alpha = self.config.alpha
        else:
            norm_cos = {i: 0.0 for i in gated}
            alpha = 0.0

        row_map = self._fetch_rows_by_indices(gated)
        scored_pairs: list[tuple[float, RetrievedChunk]] = []
        for idx in gated:
            row = row_map.get(idx)
            if row is None:
                continue
            hybrid = alpha * norm_cos[idx] + (1.0 - alpha) * norm_bm25[idx]
            rank_score = hybrid
            if hybrid >= min_hybrid_score:
                if preferred_lang and row["source_kb"] == "OWASP_CS":
                    row_lang = (row["lang"] or "generic").lower()
                    if row_lang == preferred_lang.lower():
                        rank_score = hybrid + self.config.lang_boost
                scored_pairs.append(
                    (
                        rank_score,
                        self._row_to_chunk(
                            row,
                            raw_cos=cos_scores[idx],
                            raw_bm25=bm25_scores[idx],
                            hybrid_score=round(hybrid, 4),
                        ),
                    )
                )

        scored_pairs.sort(
            key=lambda item: (
                -item[0],
                -item[1].hybrid_score,
                -item[1].raw_cosine,
                -item[1].raw_bm25,
                item[1].chunk_id,
            )
        )
        return [chunk for _, chunk in scored_pairs]

    def retrieve_for_analysis(
        self,
        query: str,
        *,
        cwe_id: str | None = None,
        top_k: int = 4,
        max_capec: int = 2,
        max_attack: int = 2,
    ) -> list[RetrievedChunk]:
        """Slot-allocated retrieval for Case verification: 1 CWE + <=2 CAPEC + 1-2 ATT&CK."""
        results: list[RetrievedChunk] = []
        seen_ids: set[str] = set()

        # Slot 1: Direct CWE PK lookup or Hybrid Search on CWE.
        if cwe_id:
            direct_cwe = self.get_direct_cwe_chunk(cwe_id)
            if direct_cwe is not None:
                results.append(direct_cwe)
                seen_ids.add(direct_cwe.chunk_id)
        else:
            for h in self.search(
                query, allowed_kbs={"CWE"}, cwe_id=None, top_k=1, include_direct_cwe=False
            ):
                if h.chunk_id not in seen_ids:
                    results.append(h)
                    seen_ids.add(h.chunk_id)

        # Slot 2: <=2 CAPEC chunks grounded in primary_cwe.
        capec_slots = min(max_capec, max(0, top_k - len(results) - (1 if top_k >= 3 else 0)))
        selected_capecs: list[RetrievedChunk] = []
        if capec_slots > 0:
            candidates = self.search(
                query,
                allowed_kbs={"CAPEC"},
                cwe_id=cwe_id,
                top_k=max(capec_slots, 8),
                include_direct_cwe=False,
            )
            # Prefer exact subject headings over specializations. Stable ties retain hybrid rank.
            def subject(text: str) -> set[str]:
                return set(re.findall(r"\w+", re.sub(r"\b(?:cwe|capec)-\d+\b", "", text.casefold())))
            topic = subject(query)
            candidates.sort(key=lambda hit: not (topic and subject(hit.section_title) == topic))
            for h in candidates[:capec_slots]:
                if h.chunk_id not in seen_ids:
                    results.append(h)
                    seen_ids.add(h.chunk_id)
                    selected_capecs.append(h)

        # Slot 3: 1-2 MITRE ATT&CK chunks via CAPEC graph edges -> Web CWE anchors -> Hybrid fallback.
        attack_slots = min(max_attack, max(0, top_k - len(results)))
        if attack_slots > 0:
            candidate_tids: list[str] = []
            for capec_chunk in selected_capecs:
                for tid in capec_chunk.attack_ids:
                    if tid not in candidate_tids:
                        candidate_tids.append(tid)
            if cwe_id:
                chain_info = self.lookup_capec_attack_chain(cwe_id, max_items=4)
                for tid in chain_info["attack_ids"]:
                    if tid not in candidate_tids:
                        candidate_tids.append(tid)
                for tid in _WEB_CWE_ATTACK_ANCHORS.get(cwe_id.upper(), []):
                    if tid not in candidate_tids:
                        candidate_tids.append(tid)

            added_attack = 0
            for tid in candidate_tids:
                if added_attack >= attack_slots:
                    break
                att_chunk = self.get_chunk_by_id(f"ATTACK::{tid}::desc")
                if att_chunk is not None and att_chunk.chunk_id not in seen_ids:
                    results.append(att_chunk)
                    seen_ids.add(att_chunk.chunk_id)
                    added_attack += 1

            if added_attack == 0:
                for h in self.search(
                    query,
                    allowed_kbs={"ATTACK"},
                    cwe_id=cwe_id,
                    top_k=attack_slots,
                    include_direct_cwe=False,
                ):
                    if h.chunk_id not in seen_ids:
                        results.append(h)
                        seen_ids.add(h.chunk_id)
                        added_attack += 1
                        if added_attack >= attack_slots:
                            break

        return results[:top_k]

    def search(
        self,
        query: str,
        *,
        allowed_kbs: set[SourceKB],
        cwe_id: str | None = None,
        top_k: int = 4,
        preferred_lang: str | None = None,
        include_direct_cwe: bool = True,
    ) -> list[RetrievedChunk]:
        """Two-stage metadata-filtered Hybrid Search with direct CWE PK lookup."""
        clean_q = (query or "").strip()[:200]
        results: list[RetrievedChunk] = []
        seen_ids: set[str] = set()

        if include_direct_cwe and cwe_id and "CWE" in allowed_kbs:
            direct = self.get_direct_cwe_chunk(cwe_id)
            if direct is not None:
                results.append(direct)
                seen_ids.add(direct.chunk_id)

        if len(results) >= top_k or not clean_q:
            return results[:top_k]

        search_kbs = set(allowed_kbs)
        if include_direct_cwe and cwe_id and "CWE" in search_kbs and seen_ids:
            search_kbs.discard("CWE")
        if not search_kbs:
            return results[:top_k]

        query_vec = self._resolve_query_vector(clean_q)
        query_low = clean_q.lower()
        norm_cwe = cwe_id.strip().upper() if cwe_id else None
        parent_cwes = _CWE_TIGHT_EQUIVALENTS.get(norm_cwe, ()) if norm_cwe else ()
        allowed_cwe_family: set[str] = {norm_cwe, *parent_cwes} if norm_cwe else set()

        # Stage 1: Hard metadata filter by exact cwe_id + allowed_kbs.
        if norm_cwe:
            hard_pool = self._filter_row_indices(allowed_kbs=search_kbs, cwe_id=norm_cwe)
            for hit in self._score_candidate_pool(
                query=clean_q,
                pool_indices=hard_pool,
                query_vec=query_vec,
                min_hybrid_score=self.config.min_retrieval_score,
                preferred_lang=preferred_lang,
            ):
                if hit.chunk_id not in seen_ids and _is_chunk_domain_compatible(
                    hit,
                    requested_cwe=norm_cwe,
                    allowed_cwe_family=allowed_cwe_family,
                    query_low=query_low,
                ):
                    results.append(hit)
                    seen_ids.add(hit.chunk_id)
                    if len(results) >= top_k:
                        return results

        # Stage 1b: Tight mechanism-equivalent CWE lookup on non-CWE KBs when leaf CWE has < top_k hits.
        non_cwe_kbs = (search_kbs - {"CWE"}) if norm_cwe else search_kbs
        if norm_cwe and parent_cwes and len(results) < top_k and non_cwe_kbs:
            parent_pool_set: set[int] = set()
            for pcwe in parent_cwes:
                parent_pool_set.update(self._filter_row_indices(allowed_kbs=non_cwe_kbs, cwe_id=pcwe))
            if parent_pool_set:
                for hit in self._score_candidate_pool(
                    query=clean_q,
                    pool_indices=sorted(parent_pool_set),
                    query_vec=query_vec,
                    min_hybrid_score=self.config.min_retrieval_score,
                    preferred_lang=preferred_lang,
                ):
                    if hit.chunk_id not in seen_ids and _is_chunk_domain_compatible(
                        hit,
                        requested_cwe=norm_cwe,
                        allowed_cwe_family=allowed_cwe_family,
                        query_low=query_low,
                    ):
                        results.append(hit)
                        seen_ids.add(hit.chunk_id)
                        if len(results) >= top_k:
                            return results

        # Stage 2: Soft fallback across allowed_kbs when hard + tight-equivalent filters return < top_k.
        # Never pull an unrelated CWE core chunk OR a chunk tagged to a disjoint CWE domain.
        soft_kbs = (search_kbs - {"CWE"}) if norm_cwe else search_kbs
        if len(results) < top_k and soft_kbs:
            soft_pool = self._filter_row_indices(allowed_kbs=soft_kbs, cwe_id=None)
            soft_thr = (
                min(0.95, self.config.min_retrieval_score + 0.10)
                if norm_cwe
                else self.config.min_retrieval_score
            )
            for hit in self._score_candidate_pool(
                query=clean_q,
                pool_indices=soft_pool,
                query_vec=query_vec,
                min_hybrid_score=soft_thr,
                preferred_lang=preferred_lang,
            ):
                if hit.chunk_id not in seen_ids and _is_chunk_domain_compatible(
                    hit,
                    requested_cwe=norm_cwe,
                    allowed_cwe_family=allowed_cwe_family,
                    query_low=query_low,
                ):
                    results.append(hit)
                    seen_ids.add(hit.chunk_id)
                    if len(results) >= top_k:
                        break

        return results[:top_k]

    @staticmethod
    def _row_to_chunk(
        row: sqlite3.Row,
        *,
        raw_cos: float,
        raw_bm25: float,
        hybrid_score: float,
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(row["chunk_id"]),
            source_kb=row["source_kb"],
            section_title=str(row["section_title"]),
            text=str(row["text"]),
            cwe_ids=json.loads(row["cwe_ids_json"]),
            capec_ids=json.loads(row["capec_ids_json"]),
            attack_ids=json.loads(row["attack_ids_json"]),
            lang=row["lang"],
            raw_cosine=round(raw_cos, 4),
            raw_bm25=round(raw_bm25, 4),
            hybrid_score=round(hybrid_score, 4),
        )
