import sqlite3
import datetime
import re
import threading
import chromadb
from config import normalize_emojis
from tools.database import DB_PATH
from tools.vector_store import CHROMA_DIR, get_chroma_collection, embed_query_cached

_LEARNED_CACHE_LOCK = threading.Lock()
_EXACT_LEARNED_CACHE: dict[str, str] | None = None
_LEARNED_CACHE_DB_PATH: str | None = None
_FACTS_VERSION = 0


def get_facts_version() -> int:
    """Monotonic counter incremented whenever learned_facts is modified."""
    return _FACTS_VERSION


def bump_facts_version():
    global _FACTS_VERSION
    _FACTS_VERSION += 1


def invalidate_learned_cache():
    """Invalidate the in-memory exact learned_responses cache after external DB edits/deletes."""
    global _EXACT_LEARNED_CACHE
    with _LEARNED_CACHE_LOCK:
        _EXACT_LEARNED_CACHE = None


def _get_exact_learned_cache() -> dict[str, str]:
    global _EXACT_LEARNED_CACHE, _LEARNED_CACHE_DB_PATH
    if _EXACT_LEARNED_CACHE is not None and _LEARNED_CACHE_DB_PATH == DB_PATH:
        return _EXACT_LEARNED_CACHE
    with _LEARNED_CACHE_LOCK:
        if _EXACT_LEARNED_CACHE is None or _LEARNED_CACHE_DB_PATH != DB_PATH:
            cache: dict[str, str] = {}
            try:
                conn = sqlite3.connect(DB_PATH, timeout=5.0)
                cursor = conn.cursor()
                cursor.execute("SELECT phrase, response FROM learned_responses")
                for phrase, resp in cursor.fetchall():
                    if phrase and resp:
                        cache[phrase] = resp
                conn.close()
            except Exception:
                pass
            _EXACT_LEARNED_CACHE = cache
            _LEARNED_CACHE_DB_PATH = DB_PATH
    return _EXACT_LEARNED_CACHE


def _get_learned_collection(client: chromadb.ClientAPI | None = None):
    """Retrieve or create the learned_responses collection in true cosine distance space."""
    if client is not None:
        return client.get_or_create_collection(
            name="learned_responses",
            metadata={"hnsw:space": "cosine"},
        )
    return get_chroma_collection("learned_responses", path=CHROMA_DIR)


def learn_response(phrase: str, response: str) -> str:
    """Save user phrase and response mappings to SQLite, RAM cache, and ChromaDB cosine vector store."""
    phrase = normalize_emojis(phrase, strip_all=True, map_commands=True).strip().lower().rstrip("?.!")
    response = normalize_emojis(response, strip_all=True).strip()

    if not phrase or not response:
        return "Error: Both command phrase and reply response must be provided."

    try:
        conn = sqlite3.connect(DB_PATH, timeout=5.0)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO learned_responses (phrase, response) VALUES (?, ?)",
            (phrase, response),
        )
        conn.commit()
        conn.close()
        with _LEARNED_CACHE_LOCK:
            if _EXACT_LEARNED_CACHE is not None and _LEARNED_CACHE_DB_PATH == DB_PATH:
                _EXACT_LEARNED_CACHE[phrase] = response
    except Exception as e:
        print(f"[DB Error] Failed to save learned response: {e}")
        return f"Error storing response in database: {e}"

    try:
        collection = _get_learned_collection()
        collection.upsert(
            ids=[phrase],
            documents=[phrase],
            metadatas=[{"response": response}],
        )
        print(f"[ChromaDB Learning] Successfully upserted phrase vector '{phrase}'")
    except Exception as e:
        print(f"[ChromaDB Error] Failed to record vector: {e}")
        return f"Error recording learned representation: {e}"

    # Real-time sync into Hybrid RAG (indexes BOTH question & chunked answer body into ChromaDB + BM25)
    try:
        from tools.rag_engine import get_rag_engine

        get_rag_engine().index_qa_pair(phrase, response)
    except Exception:
        pass

    return f"Got it! I have learned that when you say '{phrase}', I should respond with '{response}'."


def query_learned_response_with_meta(query_text: str) -> tuple[str | None, float, float, float]:
    """Query exact RAM/SQLite cache then singleton ChromaDB top-K + SemanticRerankerFNN (with freshness guard)."""
    from tools.rag_engine import is_realtime_sensitive_query

    if is_realtime_sensitive_query(query_text):
        return None, 0.0, 0.0, 0.0

    query_clean = normalize_emojis(query_text, strip_all=True, map_commands=True).strip().lower()
    phrase_clean = query_clean.rstrip("?.!")

    # 1. Exact O(1) RAM mirror lookup (<0.02ms, falls back cleanly on cache miss)
    try:
        exact_hit = _get_exact_learned_cache().get(phrase_clean)
        if exact_hit:
            return normalize_emojis(exact_hit, strip_all=False), 1.0, 1.0, 1.0
    except Exception:
        pass

    # 2. Singleton ChromaDB Cosine Similarity (top-5 candidates) + Neural SemanticRerankerFNN across all candidates
    try:
        collection = _get_learned_collection()
        count = collection.count()
        if count == 0:
            return None, 0.0, 0.0, 0.0

        n_res = min(5, count)
        emb = embed_query_cached(query_clean, collection)
        if emb is not None:
            results = collection.query(query_embeddings=[emb], n_results=n_res)
        else:
            results = collection.query(query_texts=[query_clean], n_results=n_res)

        if results and results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            dists = results["distances"][0] if results["distances"] else [1.0] * len(ids)
            metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(ids)

            top_id = ids[0]
            top_dist = float(dists[0])
            second_dist = float(dists[1]) if len(dists) > 1 else 1.0
            margin = max(0.0, second_dist - top_dist)

            print(f"[ChromaDB Cosine Router] Query: '{query_clean}' | Match: '{top_id}' | Cosine Dist: {top_dist:.4f}")

            from neural.meta_router_fnn import score_semantic_pair

            # Evaluate ALL top-K candidates within the 0.85 cosine threshold instead of discarding #2..#5!
            best_reply = None
            best_cos_sim = max(0.0, 1.0 - top_dist)
            best_rerank = 0.0
            best_rank_score = -1.0

            for cand_id, cand_dist_raw, cand_meta in zip(ids, dists, metas):
                cand_dist = float(cand_dist_raw)
                if cand_dist >= 0.85:
                    continue
                if not cand_meta or "response" not in cand_meta:
                    continue
                rerank_prob = score_semantic_pair(query_clean, cand_id, cand_dist)
                if cand_dist >= 0.08 and rerank_prob < 0.45:
                    continue
                cand_cos_sim = max(0.0, 1.0 - cand_dist)
                combined = 0.55 * rerank_prob + 0.45 * cand_cos_sim
                if combined > best_rank_score:
                    best_rank_score = combined
                    best_reply = normalize_emojis(cand_meta["response"], strip_all=False)
                    best_cos_sim = cand_cos_sim
                    best_rerank = rerank_prob

            if best_reply is not None:
                return best_reply, best_cos_sim, margin, best_rerank

            if top_dist < 0.85:
                top_rerank = score_semantic_pair(query_clean, top_id, top_dist)
                print(f"[SemanticRerankerFNN] Rejected false match '{top_id}' (prob={top_rerank:.3f})")
                return None, best_cos_sim, margin, top_rerank
    except Exception as e:
        print(f"[ChromaDB Error] Query learned response failed: {e}")

    return None, 0.0, 0.0, 0.0


def query_learned_response(query_text: str) -> str | None:
    """Query ChromaDB learned collection and return response if cosine distance < 0.85."""
    reply, _, _, _ = query_learned_response_with_meta(query_text)
    return reply


def learn_fact(fact: str) -> str:
    """Learn and store a new user fact or preference in the database."""
    fact = fact.strip()
    if not fact:
        return "Error: Fact content cannot be empty."

    try:
        conn = sqlite3.connect(DB_PATH, timeout=5.0)
        cursor = conn.cursor()
        now = datetime.datetime.now().isoformat()
        cursor.execute(
            "INSERT OR REPLACE INTO learned_facts (timestamp, fact) VALUES (?, ?)",
            (now, fact),
        )
        conn.commit()
        conn.close()
        bump_facts_version()

        friendly_fact = fact
        friendly_fact = re.sub(r"\bUser's\b", "your", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+has\b", "you have", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+likes\b", "you like", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+loves\b", "you love", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+hates\b", "you hate", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+lives\b", "you live", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\s+is\b", "you are", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bUser\b", "you", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = re.sub(r"\bmy\b", "your", friendly_fact, flags=re.IGNORECASE)
        friendly_fact = friendly_fact[0].lower() + friendly_fact[1:]
        return f"Got it, {friendly_fact}."
    except Exception as e:
        print(f"[DB Error] Failed to learn fact: {e}")
        return f"Error storing fact in memory: {e}"
