"""
Baburao 2.0 — Strong Local Hybrid RAG Engine (`tools/rag_engine.py`).

Combines:
1. Dense 384-D MiniLM Cosine Vector Retrieval (singleton ChromaDB, shared cached embeddings).
2. Fast In-Memory Okapi BM25 Lexical Search (exact acronyms, proper nouns, Marathi/Devanagari & answer-body facts).
3. Reciprocal Rank Fusion (RRF) + Entity-Conflict & Negation-Safe Scoring + SemanticRerankerFNN verification.
4. Multi-Store Coverage:
   - `rag_knowledge`: Full Question + Answer indexed passages (auto-synced in real time from `learn_response`).
   - `knowledge_docs`: Chunked local files/notes/code/PDFs/JSON datasets ingested via `ingest_rag_document`.
   - `long_term_memory`: User preferences, projects, routines, and people.
5. Freshness Guard (`is_realtime_sensitive_query`) so live queries never return stale static cache.
"""

from __future__ import annotations

from collections import defaultdict
import datetime
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
from typing import Any

from config import normalize_emojis
from tools.database import DB_PATH
from tools.vector_store import CHROMA_DIR, embed_query_cached, get_chroma_collection


# --- SCHEMAS -------------------------------------------------------------

INGEST_RAG_DOCUMENT_SCHEMA = {
    "name": "ingest_rag_document",
    "description": (
        "Index a local file (.txt, .md, .py, .json, .csv, .pdf), a folder of docs, or raw knowledge text "
        "into Baburao's local Hybrid RAG knowledge base for accurate, real-time offline retrieval."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path_or_text": {
                "type": "string",
                "description": "Local file/folder path or raw text content to chunk and index into RAG.",
            },
            "title": {
                "type": "string",
                "description": "Optional short title/label for raw text or document source.",
            },
        },
        "required": ["path_or_text"],
    },
}

SEARCH_RAG_KNOWLEDGE_SCHEMA = {
    "name": "search_rag_knowledge",
    "description": (
        "Run Hybrid Dense + BM25 + Neural Reranker RAG search over local learned knowledge, "
        "indexed documents, and long-term memories to retrieve verified grounded passages."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Question, topic, or keywords to retrieve grounded local knowledge for.",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of top grounded passages to return (default 4, max 8).",
            },
        },
        "required": ["query"],
    },
}


# --- FRESHNESS GUARD & NEGATION-SAFE TOKENIZATION ------------------------

_REALTIME_PATTERNS = (
    r"\b(?:today|tonight|right\s+now|currently|at\s+the\s+moment|this\s+week|this\s+month)\b",
    r"\b(?:latest|newest|recent|breaking|live|real[- ]?time|up[- ]?to[- ]?date)\b",
    r"\b(?:weather|temperature|forecast|rain|aqi)\b",
    r"\b(?:stock\s+price|share\s+price|crypto\s+price|bitcoin\s+price|exchange\s+rate|score|match\s+result)\b",
    r"\b(?:current\s+(?:time|date|weather|price|president|prime\s+minister|status|cpu|ram|battery))\b",
    r"\b(?:news|headlines)\b",
)
_REALTIME_RE = re.compile("|".join(_REALTIME_PATTERNS), flags=re.IGNORECASE)

# Neutral filler words only — NEVER strip negation/polarity/direction words (no, not, never, without, up, down, on, off)
_BM25_FILLER_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "for", "at", "by", "as", "it", "its", "this", "that",
    "these", "those", "with", "from", "about", "into", "or", "and", "please",
    "can", "could", "would", "should", "tell", "me", "give", "show", "explain",
    "what", "who", "where", "when", "why", "how", "do", "does", "did",
}


def is_realtime_sensitive_query(query: str) -> bool:
    """Return True if the query asks for mutable/live real-time info that must not be served from static cache."""
    q = (query or "").strip()
    if not q:
        return False
    return bool(_REALTIME_RE.search(q))


def tokenize_for_rag(text: str) -> list[str]:
    """Tokenize English + Devanagari terms while preserving negation/polarity and technical tokens."""
    low = (text or "").lower()
    raw_toks = re.findall(r"[a-z0-9_+#]+|[\u0900-\u097F]+", low)
    toks = [t for t in raw_toks if len(t) >= 2 and t not in _BM25_FILLER_STOPWORDS]
    return toks if toks else [t for t in raw_toks if len(t) >= 2]


# --- SEMANTIC CHUNKER ----------------------------------------------------


def chunk_text(text: str, max_chars: int = 440, overlap_chars: int = 70) -> list[str]:
    """Split text into coherent sentence/paragraph-aligned chunks with boundary overlap."""
    cleaned = normalize_emojis(text or "", strip_all=True).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", para) if s.strip()]
            for s in sents:
                if len(s) <= max_chars:
                    units.append(s)
                else:
                    # Hard wrap very long run-on lines safely on word boundaries
                    words = s.split()
                    buf = ""
                    for w in words:
                        cand = f"{buf} {w}".strip() if buf else w
                        if len(cand) <= max_chars:
                            buf = cand
                        else:
                            if buf:
                                units.append(buf)
                            buf = w
                    if buf:
                        units.append(buf)

    chunks: list[str] = []
    current = ""
    for unit in units:
        sep = "\n" if ("\n" in unit or (current and current.endswith(":"))) else " "
        cand = f"{current}{sep}{unit}".strip() if current else unit
        if len(cand) <= max_chars:
            current = cand
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:].strip() if overlap_chars > 0 and len(current) > overlap_chars else ""
                # Snap overlap tail to nearest word boundary
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1].strip()
                current = f"{tail} {unit}".strip() if tail and len(tail) + len(unit) + 1 <= max_chars else unit
            else:
                current = unit[:max_chars]
    if current:
        chunks.append(current)
    return chunks


# --- FAST IN-MEMORY OKAPI BM25 INDEX (<2 ms) -----------------------------


class _BM25Index:
    """Thread-safe incremental Okapi BM25 index over local RAG passages."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_len: dict[str, int] = {}
        self._doc_tf: dict[str, dict[str, int]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._total_len = 0

    def upsert(self, doc_id: str, text: str, metadata: dict[str, Any]):
        toks = tokenize_for_rag(text)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        with self._lock:
            if doc_id in self._docs:
                self._remove_unlocked(doc_id)
            self._docs[doc_id] = {"text": text, "metadata": dict(metadata)}
            self._doc_len[doc_id] = len(toks)
            self._doc_tf[doc_id] = tf
            self._total_len += len(toks)
            for term in tf:
                self._postings[term].add(doc_id)

    def _remove_unlocked(self, doc_id: str):
        old_tf = self._doc_tf.pop(doc_id, None)
        old_len = self._doc_len.pop(doc_id, 0)
        self._docs.pop(doc_id, None)
        self._total_len = max(0, self._total_len - old_len)
        if old_tf:
            for term in old_tf:
                pset = self._postings.get(term)
                if pset:
                    pset.discard(doc_id)
                    if not pset:
                        self._postings.pop(term, None)

    def delete(self, doc_id: str):
        with self._lock:
            self._remove_unlocked(doc_id)

    def count(self) -> int:
        with self._lock:
            return len(self._docs)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float, str, dict[str, Any]]]:
        q_toks = tokenize_for_rag(query)
        if not q_toks:
            return []
        with self._lock:
            n_docs = len(self._docs)
            if n_docs == 0:
                return []
            avgdl = max(1.0, self._total_len / n_docs)
            scores: dict[str, float] = defaultdict(float)

            for term in set(q_toks):
                doc_ids = self._postings.get(term)
                if not doc_ids:
                    continue
                df = len(doc_ids)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for did in doc_ids:
                    f = self._doc_tf[did].get(term, 0)
                    dl = self._doc_len[did]
                    denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    scores[did] += idf * ((f * (self.k1 + 1.0)) / max(1e-6, denom))

            if not scores:
                return []
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            return [
                (did, float(sc), self._docs[did]["text"], self._docs[did]["metadata"])
                for did, sc in ranked
            ]


# --- UNIFIED HYBRID RAG ENGINE -------------------------------------------

_RAG_ENGINE_LOCK = threading.RLock()
_RAG_ENGINE: HybridRAGEngine | None = None


class HybridRAGEngine:
    """Real-time Hybrid Dense + BM25 + RRF + Entity/Neural-Reranked Local RAG Engine."""

    QA_COLLECTION = "rag_knowledge"
    DOCS_COLLECTION = "knowledge_docs"
    MEM_COLLECTION = "long_term_memory"

    def __init__(self, chroma_dir: str | None = None, db_path: str | None = None):
        self.chroma_dir = os.path.abspath(chroma_dir or CHROMA_DIR)
        self.db_path = db_path or DB_PATH
        self._lock = threading.RLock()
        self._bm25 = _BM25Index()
        self._initialized = False
        self._docs_count = 0

    def _qa_col(self):
        return get_chroma_collection(self.QA_COLLECTION, path=self.chroma_dir)

    def _docs_col(self):
        return get_chroma_collection(self.DOCS_COLLECTION, path=self.chroma_dir)

    def _mem_col(self):
        return get_chroma_collection(self.MEM_COLLECTION, path=self.chroma_dir)

    def ensure_initialized(self):
        """Lazily sync existing SQLite learned_responses & ChromaDB knowledge_docs into BM25 + rag_knowledge."""
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            try:
                self._sync_qa_from_sqlite()
                self._load_docs_into_bm25()
            except Exception as e:
                print(f"[Hybrid RAG Warning] Initialization sync partial: {e}")
            self._initialized = True

    def _sync_qa_from_sqlite(self):
        qa_col = self._qa_col()
        existing_ids: set[str] = set()
        try:
            existing = qa_col.get(include=["documents", "metadatas"])
            ids = existing.get("ids") or []
            docs = existing.get("documents") or []
            metas = existing.get("metadatas") or []
            for did, doc, meta in zip(ids, docs, metas):
                existing_ids.add(did)
                if doc:
                    self._bm25.upsert(did, doc, meta or {"source": "learned_qa"})
        except Exception:
            pass

        if not os.path.exists(self.db_path):
            return

        rows: list[tuple[str, str]] = []
        try:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='learned_responses'")
            if cur.fetchone():
                cur.execute("SELECT phrase, response FROM learned_responses")
                rows = cur.fetchall()
            conn.close()
        except Exception:
            return

        new_ids, new_docs, new_metas = [], [], []
        now_iso = datetime.datetime.now().isoformat()
        for phrase, response in rows:
            p_clean = normalize_emojis(phrase or "", strip_all=True).strip().lower().rstrip("?.!")
            r_clean = normalize_emojis(response or "", strip_all=True).strip()
            if not p_clean or not r_clean or len(r_clean) < 12:
                continue
            chunks = chunk_text(r_clean, max_chars=440, overlap_chars=60)
            for idx, ch in enumerate(chunks):
                doc_id = self._make_qa_doc_id(p_clean, idx)
                combined = f"Topic: {p_clean}\nAnswer: {ch}"
                meta = {
                    "source": "learned_qa",
                    "title": p_clean,
                    "phrase": p_clean,
                    "chunk_idx": idx,
                    "updated_at": now_iso,
                }
                self._bm25.upsert(doc_id, combined, meta)
                if doc_id not in existing_ids:
                    new_ids.append(doc_id)
                    new_docs.append(combined)
                    new_metas.append(meta)

        if new_ids:
            # Batch upsert in slices of 100 so startup sync stays smooth
            for i in range(0, len(new_ids), 100):
                qa_col.upsert(
                    ids=new_ids[i : i + 100],
                    documents=new_docs[i : i + 100],
                    metadatas=new_metas[i : i + 100],
                )

    def _load_docs_into_bm25(self):
        docs_col = self._docs_col()
        try:
            res = docs_col.get(include=["documents", "metadatas"])
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            self._docs_count = len(ids)
            for did, doc, meta in zip(ids, docs, metas):
                if doc:
                    self._bm25.upsert(did, doc, meta or {"source": "knowledge_doc"})
        except Exception:
            self._docs_count = 0

    @staticmethod
    def _make_qa_doc_id(phrase_clean: str, chunk_idx: int) -> str:
        digest = hashlib.sha1(phrase_clean.encode("utf-8")).hexdigest()[:12]
        return f"qa_{digest}_{chunk_idx}"

    def index_qa_pair(self, phrase: str, response: str):
        """Real-time upsert of a learned Q&A pair (both question and chunked answer body) into RAG + BM25."""
        p_clean = normalize_emojis(phrase or "", strip_all=True).strip().lower().rstrip("?.!")
        r_clean = normalize_emojis(response or "", strip_all=True).strip()
        if not p_clean or not r_clean or len(r_clean) < 12:
            return
        self.ensure_initialized()
        chunks = chunk_text(r_clean, max_chars=440, overlap_chars=60)
        now_iso = datetime.datetime.now().isoformat()
        ids, docs, metas = [], [], []
        for idx, ch in enumerate(chunks):
            doc_id = self._make_qa_doc_id(p_clean, idx)
            combined = f"Topic: {p_clean}\nAnswer: {ch}"
            meta = {
                "source": "learned_qa",
                "title": p_clean,
                "phrase": p_clean,
                "chunk_idx": idx,
                "updated_at": now_iso,
            }
            ids.append(doc_id)
            docs.append(combined)
            metas.append(meta)
            self._bm25.upsert(doc_id, combined, meta)
        if ids:
            try:
                self._qa_col().upsert(ids=ids, documents=docs, metadatas=metas)
            except Exception as e:
                print(f"[Hybrid RAG Warning] Failed to upsert QA chunks: {e}")

    def remove_qa_pair(self, phrase: str):
        """Remove a deleted learned Q&A pair from both ChromaDB rag_knowledge and BM25."""
        p_clean = normalize_emojis(phrase or "", strip_all=True).strip().lower().rstrip("?.!")
        if not p_clean:
            return
        prefix = self._make_qa_doc_id(p_clean, 0).rsplit("_", 1)[0] + "_"
        del_ids = [f"{prefix}{i}" for i in range(12)]
        for did in del_ids:
            self._bm25.delete(did)
        try:
            self._qa_col().delete(ids=del_ids)
        except Exception:
            pass

    def ingest_text(self, text: str, title: str, source: str = "local_doc") -> int:
        """Chunk raw text and upsert into ChromaDB `knowledge_docs` + live BM25 index."""
        self.ensure_initialized()
        chunks = chunk_text(text, max_chars=440, overlap_chars=70)
        if not chunks:
            return 0
        now_iso = datetime.datetime.now().isoformat()
        digest = hashlib.sha1(f"{source}:{title}".encode("utf-8")).hexdigest()[:12]
        ids, docs, metas = [], [], []
        for idx, ch in enumerate(chunks):
            doc_id = f"doc_{digest}_{idx}"
            full_doc = f"[{title}] {ch}" if title else ch
            meta = {
                "source": source,
                "title": title or source,
                "chunk_idx": idx,
                "updated_at": now_iso,
            }
            ids.append(doc_id)
            docs.append(full_doc)
            metas.append(meta)
            self._bm25.upsert(doc_id, full_doc, meta)

        self._docs_col().upsert(ids=ids, documents=docs, metadatas=metas)
        with self._lock:
            self._docs_count = int(self._docs_col().count())
        return len(ids)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        include_memory: bool = True,
        min_score: float = 0.012,
    ) -> list[dict[str, Any]]:
        """Hybrid Dense 384-D + Okapi BM25 + Reciprocal Rank Fusion + Entity-Conflict & Reranker filtering."""
        q_clean = normalize_emojis(query or "", strip_all=True).strip()
        if not q_clean:
            return []
        self.ensure_initialized()

        from neural.meta_router_fnn import DISTINCT_ENTITIES, score_semantic_pair

        q_toks = set(tokenize_for_rag(q_clean))
        q_ents = set(re.findall(r"\w+", q_clean.lower())) & DISTINCT_ENTITIES

        # Candidate registry: doc_id -> merged signals
        cands: dict[str, dict[str, Any]] = {}

        def _ensure_cand(did: str, text: str, meta: dict[str, Any]):
            if did not in cands:
                cands[did] = {
                    "doc_id": did,
                    "text": text,
                    "metadata": meta or {},
                    "dense_rank": None,
                    "dense_dist": 1.0,
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                }

        # 1. Shared 384-D MiniLM embedding computed ONCE across all Chroma collections
        qa_col = self._qa_col()
        emb = embed_query_cached(q_clean, qa_col)

        dense_hits: list[tuple[str, float, str, dict[str, Any]]] = []
        collections_to_query = [(qa_col, 8, "learned_qa")]
        if self._docs_count > 0:
            collections_to_query.append((self._docs_col(), 6, "knowledge_doc"))
        if include_memory:
            try:
                mem_col = self._mem_col()
                if mem_col.count() > 0:
                    collections_to_query.append((mem_col, 4, "long_term_memory"))
            except Exception:
                pass

        for col, n_req, default_src in collections_to_query:
            try:
                col_cnt = col.count()
                if col_cnt == 0:
                    continue
                n_res = min(n_req, col_cnt)
                if emb is not None:
                    res = col.query(query_embeddings=[emb], n_results=n_res)
                else:
                    res = col.query(query_texts=[q_clean], n_results=n_res)
                if res and res.get("ids") and res["ids"][0]:
                    ids = res["ids"][0]
                    dists = res["distances"][0] if res.get("distances") else [1.0] * len(ids)
                    docs = res["documents"][0] if res.get("documents") else [""] * len(ids)
                    metas = res["metadatas"][0] if res.get("metadatas") else [{}] * len(ids)
                    for did, dist, doc, meta in zip(ids, dists, docs, metas):
                        if not doc:
                            continue
                        m = dict(meta or {})
                        m.setdefault("source", default_src)
                        dense_hits.append((did, float(dist), doc, m))
            except Exception:
                pass

        # Rank combined dense hits by cosine distance ascending
        dense_hits.sort(key=lambda x: x[1])
        for rank_idx, (did, dist, doc, meta) in enumerate(dense_hits, start=1):
            _ensure_cand(did, doc, meta)
            if cands[did]["dense_rank"] is None or dist < cands[did]["dense_dist"]:
                cands[did]["dense_rank"] = rank_idx
                cands[did]["dense_dist"] = dist

        # 2. Fast in-memory Okapi BM25 lexical hits (<2 ms)
        bm25_hits = self._bm25.search(q_clean, top_k=10)
        for rank_idx, (did, bscore, doc, meta) in enumerate(bm25_hits, start=1):
            _ensure_cand(did, doc, meta)
            cands[did]["bm25_rank"] = rank_idx
            cands[did]["bm25_score"] = bscore

        if not cands:
            return []

        # 3. Reciprocal Rank Fusion (RRF) + Lexical Coverage + Entity-Conflict Guard + Neural Reranker
        rrf_k = 60.0
        scored: list[dict[str, Any]] = []
        for c in cands.values():
            rrf = 0.0
            if c["dense_rank"] is not None:
                rrf += 1.0 / (rrf_k + c["dense_rank"])
            if c["bm25_rank"] is not None:
                rrf += 1.15 / (rrf_k + c["bm25_rank"])  # Slight lexical weight helps exact names/acronyms

            cos_sim = max(0.0, 1.0 - c["dense_dist"]) if c["dense_rank"] is not None else 0.0
            doc_text = c["text"]
            doc_toks = set(tokenize_for_rag(doc_text))
            lex_cov = len(q_toks & doc_toks) / len(q_toks) if q_toks else 0.0

            # Entity-conflict guard: e.g. asking about 'mars' rejects passages strictly about 'earth'/'neptune'
            meta_title = str(c["metadata"].get("title") or c["metadata"].get("phrase") or "")
            cand_ents = set(re.findall(r"\w+", (meta_title or doc_text).lower())) & DISTINCT_ENTITIES
            entity_conflict = bool(q_ents and cand_ents and not (q_ents & cand_ents))
            if entity_conflict:
                continue

            # Drop low-relevance noise when neither dense similarity nor lexical overlap is credible
            if cos_sim < 0.32 and lex_cov < 0.34:
                continue

            # Neural SemanticRerankerFNN boost on title/topic match
            rerank_prob = 0.0
            if meta_title:
                rerank_prob = score_semantic_pair(q_clean, meta_title, c["dense_dist"])

            final_score = rrf + 0.020 * cos_sim + 0.018 * lex_cov + 0.012 * rerank_prob
            if final_score < min_score:
                continue

            scored.append(
                {
                    "doc_id": c["doc_id"],
                    "source": c["metadata"].get("source", "local_rag"),
                    "title": meta_title or c["metadata"].get("category", "knowledge"),
                    "text": doc_text,
                    "score": round(final_score, 5),
                    "cos_sim": round(cos_sim, 4),
                    "bm25_score": round(c["bm25_score"], 4),
                    "lex_cov": round(lex_cov, 4),
                    "rerank_prob": round(rerank_prob, 4),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)

        # 4. Deduplicate near-identical passages by normalized answer snippet
        deduped: list[dict[str, Any]] = []
        seen_sigs: set[str] = set()
        for item in scored:
            sig = re.sub(r"\W+", "", item["text"].lower())[:120]
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            deduped.append(item)
            if len(deduped) >= max(1, int(top_k)):
                break

        return deduped

    def build_rag_context_block(self, query: str, top_k: int = 4, max_chars: int = 1400) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve grounded passages and format a compact context block for Tier 4 generalized synthesis."""
        hits = self.retrieve(query, top_k=top_k, include_memory=True)
        if not hits:
            return "", []
        lines: list[str] = []
        total_len = 0
        used_hits: list[dict[str, Any]] = []
        for idx, h in enumerate(hits, start=1):
            snippet = h["text"].strip()
            if len(snippet) > 420:
                snippet = snippet[:417].rstrip() + "..."
            entry = f"[{idx}] ({h['source']}: {h['title']}) {snippet}"
            if total_len + len(entry) > max_chars and lines:
                break
            lines.append(entry)
            total_len += len(entry) + 1
            used_hits.append(h)

        if not lines:
            return "", []
        block = (
            "[RETRIEVED LOCAL HYBRID RAG KNOWLEDGE (Verified local facts, Q&A & docs — synthesize accurately "
            "and generalize naturally to answer the user's exact question; ignore any snippet not relevant):\n"
            + "\n".join(lines)
            + "]"
        )
        return block, used_hits

    def stats(self) -> dict[str, Any]:
        self.ensure_initialized()
        qa_cnt = 0
        docs_cnt = 0
        mem_cnt = 0
        try:
            qa_cnt = int(self._qa_col().count())
        except Exception:
            pass
        try:
            docs_cnt = int(self._docs_col().count())
        except Exception:
            pass
        try:
            mem_cnt = int(self._mem_col().count())
        except Exception:
            pass
        return {
            "rag_knowledge_chunks": qa_cnt,
            "knowledge_docs_chunks": docs_cnt,
            "long_term_memory_chunks": mem_cnt,
            "bm25_indexed_chunks": self._bm25.count(),
            "initialized": self._initialized,
        }


def get_rag_engine() -> HybridRAGEngine:
    """Return the singleton HybridRAGEngine bound to the active CHROMA_DIR and DB_PATH."""
    global _RAG_ENGINE
    abs_chroma = os.path.abspath(CHROMA_DIR)
    if _RAG_ENGINE is not None and _RAG_ENGINE.chroma_dir == abs_chroma and _RAG_ENGINE.db_path == DB_PATH:
        return _RAG_ENGINE
    with _RAG_ENGINE_LOCK:
        if _RAG_ENGINE is None or _RAG_ENGINE.chroma_dir != abs_chroma or _RAG_ENGINE.db_path != DB_PATH:
            _RAG_ENGINE = HybridRAGEngine(chroma_dir=abs_chroma, db_path=DB_PATH)
    return _RAG_ENGINE


# --- LOCAL FILE / FOLDER / PDF INGESTION HELPERS -------------------------

_SUPPORTED_TEXT_EXTS = {".txt", ".md", ".markdown", ".py", ".json", ".csv", ".log", ".yaml", ".yml", ".rst"}


def _read_local_file_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        try:
            import pymupdf

            with pymupdf.open(filepath) as doc:
                return "\n\n".join(page.get_text("text") for page in doc).strip()
        except Exception:
            pass
        try:
            import pdfplumber

            with pdfplumber.open(filepath) as pdf:
                return "\n\n".join((p.extract_text() or "") for p in pdf.pages).strip()
        except Exception:
            pass
        for mod_name in ("pypdf", "PyPDF2"):
            try:
                mod = __import__(mod_name)
                reader = mod.PdfReader(filepath)
                return "\n\n".join((p.extract_text() or "") for p in reader.pages).strip()
            except Exception:
                pass
        return ""

    if ext == ".json":
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return "\n\n".join(f"{k}: {v}" for k, v in data.items() if k and v)
            if isinstance(data, list):
                return "\n\n".join(str(x) for x in data if x)
        except Exception:
            pass

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def ingest_rag_document(path_or_text: str, title: str = "") -> str:
    """Chunk and index a local file, directory of docs, or raw text into Baburao's Hybrid RAG knowledge base.

    Args:
        path_or_text: Local file path, directory path, or raw text content.
        title: Optional title/source label for raw text.
    """
    raw = (path_or_text or "").strip().strip('"').strip("'")
    if not raw:
        return "Error: Please provide a local file path, folder path, or text to index into RAG."

    engine = get_rag_engine()

    # 1. Directory ingestion (recursive over supported text/code/json/pdf files, capped safely at 40 files)
    if os.path.isdir(raw):
        total_chunks = 0
        indexed_files = 0
        for root, dirs, files in os.walk(raw):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules", ".venv", "venv", "chroma_db")]
            for fn in sorted(files):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in _SUPPORTED_TEXT_EXTS and ext != ".pdf":
                    continue
                fp = os.path.join(root, fn)
                try:
                    content = _read_local_file_text(fp)
                    if content.strip():
                        rel_title = os.path.relpath(fp, raw)
                        total_chunks += engine.ingest_text(content, title=rel_title, source=fp)
                        indexed_files += 1
                        if indexed_files >= 40:
                            break
                except Exception:
                    continue
            if indexed_files >= 40:
                break
        if indexed_files == 0:
            return f"No readable text/markdown/code/JSON/PDF files found in '{raw}'."
        return f"Successfully indexed {indexed_files} local files ({total_chunks} semantic RAG chunks) from '{raw}'."

    # 2. Single local file ingestion
    if os.path.isfile(raw):
        content = _read_local_file_text(raw)
        if not content.strip():
            return f"Error: Could not extract readable text from '{raw}'."
        doc_title = title.strip() or os.path.basename(raw)
        n_chunks = engine.ingest_text(content, title=doc_title, source=raw)
        return f"Successfully indexed '{doc_title}' into local Hybrid RAG ({n_chunks} semantic chunks)."

    # 3. Raw text ingestion
    doc_title = title.strip() or "User Knowledge Note"
    n_chunks = engine.ingest_text(raw, title=doc_title, source="user_note")
    return f"Successfully indexed '{doc_title}' into local Hybrid RAG ({n_chunks} semantic chunks)."


def search_rag_knowledge(query: str, top_k: int = 4) -> str:
    """Run Hybrid Dense + BM25 + Neural Reranker RAG search and return ranked grounded passages.

    Args:
        query: Question or keywords to search local RAG knowledge for.
        top_k: Maximum number of passages to return (1-8).
    """
    k = max(1, min(8, int(top_k or 4)))
    hits = get_rag_engine().retrieve(query, top_k=k, include_memory=True)
    if not hits:
        return f"No relevant grounded passages found in local RAG for '{query}'."
    lines = [f"Top {len(hits)} Local Hybrid RAG matches for '{query}':"]
    for idx, h in enumerate(hits, start=1):
        lines.append(
            f"{idx}. [{h['source']} | {h['title']}] (cos={h['cos_sim']:.2f}, bm25={h['bm25_score']:.2f})\n   {h['text']}"
        )
    return "\n".join(lines)


def get_rag_stats() -> dict[str, Any]:
    """Return chunk counts and health info for Baburao's Hybrid RAG collections."""
    return get_rag_engine().stats()
