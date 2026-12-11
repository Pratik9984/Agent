"""
Modular Learning Router & Interceptor.
Handles custom trigger phrase learning commands and user fact memory interceptors offline.
"""

import os
import re
import sqlite3
from tools.learning import learn_response, learn_fact
from tools.database import DB_PATH


def query_local_facts(user_text: str) -> str | None:
    """Query stored learned facts from SQLite with strict subject-token precision."""
    try:
        if not os.path.exists(DB_PATH):
            return None
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='learned_facts'")
        if not cursor.fetchone():
            conn.close()
            return None
        cursor.execute("SELECT fact FROM learned_facts ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return None

        q_clean = user_text.lower().strip()
        stop_words = {
            "what", "is", "are", "my", "do", "you", "know", "remember", "when", "where",
            "who", "tell", "me", "the", "a", "an", "date", "of", "about", "can", "please",
            "which", "have", "i",
        }
        # Generic attribute words like 'name' require matching the qualifier (e.g. 'father', 'mother', 'full')
        generic_attrs = {"name", "number", "address"}
        query_tokens = [w for w in re.findall(r"\b[a-z0-9]+\b", q_clean) if w not in stop_words]
        specific_tokens = [w for w in query_tokens if w not in generic_attrs]

        if not query_tokens:
            return None

        best_fact = None
        best_score = 0.0

        for (fact_text,) in rows:
            fact_lower = fact_text.lower()

            if any(k in q_clean for k in ("birth date", "birthday", "dob")):
                if any(k in fact_lower for k in ("birth date", "birthday", "dob", "born")):
                    best_fact = fact_text
                    break
                continue

            # If user only asked a generic word like "what is my name" (specific_tokens == []),
            # ONLY match a fact about "user's name is" / "user's full name", NOT "mother name" or "father name".
            if not specific_tokens and "name" in query_tokens:
                if re.search(r"\buser's\s+(?:full\s+)?name\s+is\b", fact_lower):
                    best_fact = fact_text
                    break
                continue

            fact_tokens = set(re.findall(r"\b[a-z0-9]+\b", fact_lower)) - stop_words - {"user", "users", "s"}
            if not fact_tokens:
                continue

            matched_specific = [w for w in specific_tokens if w in fact_tokens]
            if specific_tokens and not matched_specific:
                continue

            matched_all = [w for w in query_tokens if w in fact_tokens]
            score = len(matched_all) / max(len(query_tokens), len(fact_tokens))
            if score > best_score and len(matched_all) >= max(1, len(specific_tokens)):
                best_score = score
                best_fact = fact_text

        if best_fact:
            friendly = best_fact
            friendly = re.sub(r"\bUser's\b", "Your", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+currently\s+lives\s+in\b", "You currently live in", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+lives\s+in\b", "You live in", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+likes\b", "You like", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+loves\b", "You love", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+has\b", "You have", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\s+is\b", "You are", friendly, flags=re.IGNORECASE)
            friendly = re.sub(r"\bUser\b", "You", friendly, flags=re.IGNORECASE)
            return f"According to my memory, {friendly}."
    except Exception as e:
        print(f"[Learning Router Warning] Fact lookup error: {e}")
    return None


_NON_OWNERSHIP_START_VERBS = {
    "opened", "closed", "started", "shared", "sent", "clicked", "installed", "downloaded",
    "uploaded", "attached", "pasted", "copied", "written", "read", "been", "done", "made",
    "put", "got", "had", "found", "tried", "used", "asked", "seen", "to", "already", "just",
    "not", "never", "recently",
}
_NON_OWNERSHIP_COMMAND_WORDS = {
    "extract", "analyze", "analyse", "detect", "describe", "summarize", "explain", "tell",
    "show", "check", "inspect", "ocr", "scan", "click", "open", "close", "play", "send",
    "draft", "search", "find", "features", "details", "what", "how", "why", "where", "when",
    "which", "please",
}


def _is_valid_ownership_fact(value_phrase: str, has_explicit_remember: bool) -> bool:
    """Distinguish permanent 'I have X' personal facts from conversational action statements."""
    words = re.findall(r"[a-zA-Z0-9']+", value_phrase.lower())
    if not words:
        return False
    if not has_explicit_remember:
        if words[0] in _NON_OWNERSHIP_START_VERBS or len(words) > 7:
            return False
        if any(w in _NON_OWNERSHIP_COMMAND_WORDS for w in words):
            return False
    return True


def resolve_learning_intent(text_lower: str, user_text: str) -> str | None:
    """Intercept phrase learning commands and personal fact statements."""
    cleaned_input = re.sub(
        r"\s+(?:train it|train this|learn this|remember this|remember it|save it|save this|train|save)\s*$",
        "",
        user_text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned_lower = cleaned_input.lower()

    # 1. Explicit trigger phrase learning
    learn_match = re.match(
        r"^(?:learn that when i say|remember that when i say|when i say|when i ask)\s+(.+)\s+(?:you should say|respond with|answer with|say|reply with|answer)\s+(.+)$",
        cleaned_lower,
    )
    if learn_match:
        raw_phrase = re.sub(
            r"^(?:learn that when i say|remember that when i say|when i say|when i ask)\s+",
            "",
            cleaned_input,
            flags=re.IGNORECASE,
        )
        sub_match = re.search(
            r"\s+(?:you should say|respond with|answer with|say|reply with|answer)\s+(.+)$",
            raw_phrase,
            re.IGNORECASE,
        )
        if sub_match:
            phrase_part = raw_phrase[: sub_match.start()].strip()
            response_part = sub_match.group(1).strip()
            return learn_response(phrase_part, response_part)

    # 2. Personal Fact Statement Interceptors (anchored to start or 'remember that' to prevent mid-sentence noise)
    fact_patterns = [
        (r"^(?:remember\s+that\s+)?my\s+birth\s*date\s+is\s+([a-zA-Z0-9\s\-_,/]+)$", "User's birth date is {0}"),
        (r"^(?:remember\s+that\s+)?my\s+birth\s*day\s+is\s+([a-zA-Z0-9\s\-_,/]+)$", "User's birthday is {0}"),
        (r"^(?:remember\s+that\s+)?my\s+dob\s+is\s+([a-zA-Z0-9\s\-_,/]+)$", "User's date of birth is {0}"),
        (r"^(?:remember\s+that\s+)?my\s+fav(?:our|or)ite\s+([a-zA-Z0-9\s\-_]+?)\s+is\s+([a-zA-Z0-9\s\-_]+)$", "User's favorite {0} is {1}"),
        (r"^(?:remember\s+that\s+)?my\s+name\s+is\s+([a-zA-Z0-9\s\-_]+)$", "User's name is {0}"),
        (r"^(?:remember\s+that\s+)?i\s+live\s+in\s+([a-zA-Z0-9\s\-_,]+)$", "User lives in {0}"),
        (r"^(?:remember\s+that\s+)?i\s+like\s+([a-zA-Z0-9\s\-_,]+)$", "User likes {0}"),
        (r"^(?:remember\s+that\s+)?i\s+love\s+([a-zA-Z0-9\s\-_,]+)$", "User loves {0}"),
        (r"^(?:remember\s+that\s+)?i\s+hate\s+([a-zA-Z0-9\s\-_,]+)$", "User hates {0}"),
        (r"^(?:remember\s+that\s+)?i\s+have\s+(?:a\s+|an\s+)?([a-zA-Z0-9\s\-_]+)$", "User has {0}"),
        (r"^(?:remember\s+that\s+)?my\s+hobby\s+is\s+([a-zA-Z0-9\s\-_,]+)$", "User's hobby is {0}"),
        (r"^(?:remember\s+that\s+)?my\s+([a-zA-Z0-9\s\-_]+?)\s+is\s+([a-zA-Z0-9\s\-_,@.]+)$", "User's {0} is {1}"),
    ]

    for pattern, template in fact_patterns:
        m = re.match(pattern, cleaned_input, re.IGNORECASE)
        if m:
            groups = m.groups()
            has_explicit_remember = cleaned_lower.startswith("remember that")
            if "have" in pattern and not _is_valid_ownership_fact(groups[0], has_explicit_remember):
                continue
            fact_str = template.format(*groups)

            # Split compound multi-fact declarations like "my age is 21 and my birth date is 15 march 2005"
            clauses = re.split(r"\s+\band\b\s+(?=(?:my|i)\b)", cleaned_input, flags=re.IGNORECASE)
            if len(clauses) > 1:
                clause_results = []
                for cl in clauses:
                    sub_res = resolve_learning_intent(cl.lower().strip(), cl.strip())
                    if sub_res:
                        clause_results.append(sub_res)
                if clause_results:
                    return clause_results[0] if len(clause_results) == 1 else " ".join(clause_results)

            # Normalize any remaining first-person pronouns inside value clauses
            fact_str = re.sub(r"\bmy\b", "your", fact_str, flags=re.IGNORECASE)
            result = learn_fact(fact_str)

            if "birth" in pattern or "dob" in pattern:
                val = groups[0].strip()
                learn_response("what is my birth date", f"Your birth date is {val}.")
                learn_response("what is my birthday", f"Your birth date is {val}.")
                learn_response("when is my birthday", f"Your birth date is {val}.")
            elif "have" in pattern:
                val = groups[0].strip()
                learn_response(f"which {val.split()[-1]} do i have", f"You have a {val}.")
            return result

    # 3. Fact query router (skip core identity queries handled explicitly by local_router)
    if text_lower in ("my name", "what is my name", "who i am", "who am i"):
        return None

    if any(
        q in text_lower
        for q in (
            "what is my", "when is my", "which", "what do i", "where do i",
            "who is my", "do i have", "do you know what i", "do you remember",
        )
    ):
        fact_answer = query_local_facts(text_lower)
        if fact_answer is not None:
            return fact_answer

    return None
