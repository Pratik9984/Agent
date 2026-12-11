"""
Modular Knowledge Router & Typo-Tolerant Fuzzy Token Scorer.
Loads external JSON knowledge bases from data/ and performs dynamic token + character similarity matching.
"""

import os
import json
import re
from difflib import SequenceMatcher
from tools.train_brain import clean_and_tokenize

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

_KNOWLEDGE_CACHE = {}


def load_knowledge_json(filename: str) -> dict:
    """Load and cache a JSON knowledge file from data/ directory."""
    if filename in _KNOWLEDGE_CACHE:
        return _KNOWLEDGE_CACHE[filename]

    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        return {}

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            _KNOWLEDGE_CACHE[filename] = data
            return data
    except Exception as e:
        print(f"[Knowledge Router Error] Failed to load {filename}: {e}")
        return {}


def clear_knowledge_cache(filename: str = None):
    """Clear in-memory knowledge cache to force reload from disk."""
    global _KNOWLEDGE_CACHE
    if filename:
        _KNOWLEDGE_CACHE.pop(filename, None)
    else:
        _KNOWLEDGE_CACHE.clear()


def _has_whole_phrase(text: str, phrase: str) -> bool:
    """Return True only if `phrase` appears on whole-word boundaries inside `text` (never 'rna' in 'external')."""
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def _has_fuzzy_keyword(text: str, keywords: tuple[str, ...], min_ratio: float = 0.82) -> bool:
    """Return True if any keyword appears as a whole word/phrase or with >= min_ratio character similarity."""
    if any(_has_whole_phrase(text, k) for k in keywords):
        return True
    words = re.findall(r"[a-z0-9]+", text)
    for kw in keywords:
        if " " in kw:
            continue
        for w in words:
            if len(w) >= 4 and len(kw) >= 4 and abs(len(w) - len(kw)) <= 2:
                if SequenceMatcher(None, w, kw).ratio() >= min_ratio:
                    return True
    return False


def _fuzzy_token_intersection(query_tokens: set[str], key_tokens: set[str], min_ratio: float = 0.82) -> set[str]:
    """Match key_tokens that appear in query_tokens either exactly or with high character similarity."""
    matched = set()
    for kt in key_tokens:
        if kt in query_tokens:
            matched.add(kt)
            continue
        if len(kt) >= 4:
            for qt in query_tokens:
                if len(qt) >= 4 and abs(len(qt) - len(kt)) <= 2:
                    if SequenceMatcher(None, qt, kt).ratio() >= min_ratio:
                        matched.add(kt)
                        break
    return matched


_CONVERSATIONAL_TASK_RE = re.compile(
    r"\b(?:i\s+want|i\s+need|i'm\s+looking|i\s+am\s+looking|buy|buying|purchase|shop|shopping|"
    r"price|pricing|cost|budget|cheapest|recommend|recommendation|suggest|suggestion|should\s+i|"
    r"help\s+me|write\s+a|create\s+a|build\s+a|generate\s+a|debug|fix\s+my|failing|failed)\b"
)

_DEFINITION_STRIP_RE = re.compile(
    r"^(?:please\s+)?(?:what\s+is|what\s+are|what's|who\s+is|who\s+are|explain|define|describe|"
    r"tell\s+me\s+about|give\s+me\s+info\s+on|meaning\s+of|definition\s+of|value\s+of|formula\s+(?:of|for))\s+"
    r"|(?:(?:\s+to\s+me|\s+in\s+brief|\s+in\s+short|\s+please)+)$"
)

_QUERY_QUESTION_FILLERS = {
    "what", "who", "where", "when", "how", "which", "explain", "explai", "define", "defin",
    "describe", "describ", "tell", "me", "about", "meaning", "mean", "definition", "definit",
    "value", "valu", "give", "please", "pleas",
}


def fuzzy_match_knowledge(query_text: str, knowledge_db: dict, threshold: float = 0.5) -> str | None:
    """Perform whole-word + typo-tolerant fuzzy token overlap scoring over a knowledge dictionary."""
    q_clean = query_text.lower().strip().rstrip("?.!")
    q_clean = re.sub(r"\bdist\b", "distance", q_clean)
    if not q_clean:
        return None

    # Never hijack personal shopping, recommendation, coding, or troubleshooting conversations with glossary entries
    if _CONVERSATIONAL_TASK_RE.search(q_clean):
        return None

    # Strip standard definition wrappers ("what is X", "explain X to me") to isolate the core subject
    q_core = _DEFINITION_STRIP_RE.sub("", q_clean).strip()
    q_core = re.sub(r"^(?:the|a|an)\s+", "", q_core).strip()

    # 1. Direct whole-word key match (only when the query is actually about that key, never substring 'rna' in 'external')
    q_core_words = q_core.split()
    for key, answer in knowledge_db.items():
        k_norm = key.lower().strip()
        if q_clean == k_norm or q_core == k_norm:
            return answer
        if _has_whole_phrase(q_clean, k_norm):
            k_words = k_norm.split()
            # Multi-word keys (>=3 words) or tight 1-2 word definition queries ("what is gil in python")
            if len(k_words) >= 3 and len(q_core_words) <= len(k_words) + 3:
                return answer
            if len(k_words) <= 2 and len(q_core_words) <= len(k_words) + 1:
                return answer

    # 2. Typo-Tolerant Token Overlap Scoring (Jaccard + Key Coverage + Entity Guard)
    query_tokens = set(clean_and_tokenize(q_clean))
    core_query_tokens = {t for t in query_tokens if t not in _QUERY_QUESTION_FILLERS} or query_tokens
    raw_query_words = set(re.findall(r"[a-z0-9\+\#]+", q_clean))
    if not query_tokens:
        return None

    GENERIC_WORDS = {
        "in", "of", "the", "a", "an", "what", "who", "is", "meaning", "definition",
        "marathi", "english", "hindi", "how", "to", "state", "code", "india",
    }
    DISTINCT_ENTITIES = {
        "mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "moon",
        "gold", "silver", "carbon", "oxygen", "hydrogen", "nitrogen", "helium",
        "python", "java", "c++", "javascript", "maharashtra", "punjab", "gujarat", "delhi", "mumbai", "pune",
        "india", "usa", "america", "uk", "france", "germany", "japan", "china", "russia", "canada", "australia",
    }

    best_match_answer = None
    best_score = 0.0

    for key, answer in knowledge_db.items():
        key_tokens = set(clean_and_tokenize(key))
        raw_key_words = set(re.findall(r"[a-z0-9\+\#]+", key.lower()))
        if not key_tokens:
            continue

        matched_key_tokens = _fuzzy_token_intersection(core_query_tokens | raw_query_words, key_tokens)
        non_generic_key_tokens = [t for t in key_tokens if t not in GENERIC_WORDS]
        if non_generic_key_tokens:
            if not any(t in matched_key_tokens for t in non_generic_key_tokens):
                continue

        # Check entity conflict on raw words so 'president of usa' never matches 'president of india'
        query_ents = raw_query_words & DISTINCT_ENTITIES
        key_ents = raw_key_words & DISTINCT_ENTITIES
        if (query_ents and key_ents and query_ents != key_ents) or (key_ents and not query_ents):
            continue

        denom_union = len(core_query_tokens) + len(key_tokens) - len(matched_key_tokens)
        jaccard_score = len(matched_key_tokens) / max(1, denom_union)
        # Prevent a single 1-word glossary term from hijacking a long unrelated multi-word sentence
        if jaccard_score < 0.34:
            continue
        key_coverage = len(matched_key_tokens) / len(key_tokens)
        score = (jaccard_score + key_coverage) / 2.0

        if score > best_score and score >= threshold:
            best_score = score
            best_match_answer = answer

    return best_match_answer


def resolve_world_leaders(user_text: str) -> str | None:
    q = user_text.lower()
    if not _has_fuzzy_keyword(q, ("president", "prime minister", "pm of", "chancellor", "king", "ruler", "leader")):
        return None
    db = load_knowledge_json("world_leaders.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.5)


def resolve_indian_geography(user_text: str) -> str | None:
    q = user_text.lower()
    if not _has_fuzzy_keyword(q, ("state", "states", "union territory", "district", "districts", "capital", "india")):
        return None
    db = load_knowledge_json("indian_geography.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.5)


def resolve_indian_ministers(user_text: str) -> str | None:
    q = user_text.lower()
    if not _has_fuzzy_keyword(q, ("minister", "governor", "chief minister", "cm of", "cabinet")):
        return None
    db = load_knowledge_json("indian_ministers.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.5)


def resolve_science(user_text: str) -> str | None:
    db = load_knowledge_json("science.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.55)


def resolve_python(user_text: str) -> str | None:
    q = user_text.lower()
    if "python" not in q and not any(k in q for k in ("gil", "dunder", "pip", "venv", "pytorch", "fastapi", "numpy", "args and kwargs", "list comprehension", "list vs tuple")):
        return None
    db = load_knowledge_json("python.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.5)


def resolve_math(user_text: str) -> str | None:
    try:
        from tools.math_engine import solve_arithmetic, solve_symbolic_math
        arith = solve_arithmetic(user_text)
        if arith is not None:
            return arith
        sym = solve_symbolic_math(user_text)
        if sym is not None:
            return sym
    except Exception:
        pass

    db = load_knowledge_json("math.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.55)


def resolve_pune(user_text: str) -> str | None:
    q = user_text.lower()
    if not _has_fuzzy_keyword(q, ("pune", "pcmc", "pmc", "pmpml", "khadakwasla", "shaniwar wada", "sinhagad", "hinjawadi", "mula", "mutha", "pavana")):
        return None
    db = load_knowledge_json("pune.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.5)


def resolve_astrology(user_text: str) -> str | None:
    q = user_text.lower()
    if not _has_fuzzy_keyword(q, ("astrology", "vedic", "kundali", "rashi", "nakshatra", "tarot", "horoscope", "sade sati", "mangal dosha", "in marathi", "jupiter", "mars", "saturn", "mercury", "venus", "sun", "moon")):
        return None
    db = load_knowledge_json("astrology.json")
    return fuzzy_match_knowledge(user_text, db, threshold=0.45)
