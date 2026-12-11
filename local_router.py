"""
Local Intent Router — Main Tier 1 Dispatcher.
Delegates system controls, neural NLU intent/slot extraction, knowledge engines, and learning interceptors.
"""

import re
import datetime
from tools.shell import run_command
from routers.system_router import (
    COMMON_APPS,
    resolve_system_intent,
    resolve_volume_brightness_intent,
    resolve_world_time_intent,
    normalize_phonetics,
)
from routers.learning_router import resolve_learning_intent, query_local_facts
from routers.knowledge_router import (
    resolve_world_leaders,
    resolve_indian_geography,
    resolve_indian_ministers,
    resolve_science,
    resolve_python,
    resolve_math,
    resolve_pune,
    resolve_astrology,
)


def synthesize_dynamic_answer(base_answer: str, user_text: str) -> str:
    """Dynamically adapt local greeting responses based on time of day."""
    hour = datetime.datetime.now().hour
    if any(k in user_text.lower() for k in ("hello", "hi", "hey", "good morning", "good afternoon", "good evening", "namaste")):
        if 5 <= hour < 12:
            tod = "Good morning, Pratik!"
        elif 12 <= hour < 17:
            tod = "Good afternoon, Pratik!"
        elif 17 <= hour < 22:
            tod = "Good evening, Pratik!"
        else:
            tod = "Hello Pratik!"
        if base_answer.startswith("Hello!"):
            return f"{tod} How can I assist you today?"
        return f"{tod} {base_answer}"
    return base_answer


_SESSION_TURNS: list[tuple[str, str]] = []
_MAX_SESSION_TURNS = 12


def record_conversation_turn(user_text: str, agent_reply: str):
    """Record a completed (user_input, agent_output) turn into in-memory session context."""
    u = (user_text or "").strip()
    a = (agent_reply or "").strip()
    if not u or not a:
        return
    if _SESSION_TURNS and _SESSION_TURNS[-1] == (u, a):
        return
    _SESSION_TURNS.append((u, a))
    if len(_SESSION_TURNS) > _MAX_SESSION_TURNS:
        del _SESSION_TURNS[:-_MAX_SESSION_TURNS]


def get_recent_conversation_turns(limit: int = 6) -> list[tuple[str, str]]:
    """Return up to `limit` most recent (user_input, agent_output) turns."""
    return list(_SESSION_TURNS[-limit:])


def clear_conversation_context():
    """Reset in-memory session turns (primarily for isolated tests/resets)."""
    _SESSION_TURNS.clear()


def is_gibberish_input(user_text: str) -> bool:
    """Detect random keyboard-smash strings (e.g. 'gdkjndhdsjhdkhd gdk gyudgkjsgakjuhsjygvdydg') offline."""
    raw = (user_text or "").strip()
    if not raw or not raw.isascii():
        return False
    tokens = raw.split()
    if not tokens or any(not tok.isalpha() for tok in tokens):
        return False
    low_tokens = [t.lower() for t in tokens]
    if not any(len(t) >= 10 for t in low_tokens):
        return False

    vowels = set("aeiouy")
    gib_chars = 0
    total_chars = sum(len(t) for t in low_tokens)
    for t in low_tokens:
        if len(t) >= 8:
            v_ratio = sum(1 for c in t if c in vowels) / len(t)
            has_heavy_cluster = bool(re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", t))
            if v_ratio < 0.14 or has_heavy_cluster:
                gib_chars += len(t)
    return (gib_chars / max(1, total_chars)) >= 0.60


def is_contextual_followup(user_text: str) -> bool:
    """Return True if the query refers to previous inputs/outputs or uses anaphoric follow-ups."""
    low = (user_text or "").lower().strip().rstrip("?.!")
    if not low:
        return False

    meta_patterns = (
        "what did i just ask", "what did i ask", "my last question", "my previous question",
        "my previous input", "my last input", "what did you say", "repeat your last",
        "your last answer", "your last output", "last response", "previous response",
        "previous output", "summarize our conversation", "what did we discuss",
        "what have we talked about", "recent conversation", "conversation history",
        "this text", "that text", "my text", "above text", "previous text",
        "this message", "that message", "previous message", "last message",
        "save this as", "save that as", "convert this", "convert that", "convert it",
        "export this", "export that", "make a pdf of this", "make a pdf of that",
    )
    if any(p in low for p in meta_patterns):
        return True

    if re.match(
        r"^(?:what about|how about|and what about|and how about|tell me more|more details?|in more details?|in detail|go deeper|expand on|explain that|explain it|elaborate|summarize that|summarize it|in brief|in short|in simple words|simplify|with examples?|give (?:an? )?examples?|in marathi|in hindi|in english|based on (?:that|previous|above|our)|and why|and how)\b",
        low,
    ):
        return True

    if low in ("why", "why?", "how", "more", "explain", "elaborate", "repeat", "repeat that", "and?", "so?", "deeper", "details"):
        return True

    toks = low.split()
    if len(toks) <= 8:
        if re.match(
            r"^(?:of|for|about|in|with|without|from|instead\s+of|compared\s+to|vs\.?|versus|or|but|also|and\s+(?:for|of|in|with))\s+\w+",
            low,
        ):
            return True
    if len(toks) <= 7:
        if re.search(r"\b(?:him|her|his|its|their|them|previous|earlier|above)\b", low):
            return True
        if re.match(r"^(?:and\s+|tell me about\s+|explain\s+|summarize\s+|what about\s+).*\b(?:it|that|this)\b", low):
            return True

    return False


def _resolve_meta_or_followup_context(text_lower: str, _allow_followup: bool) -> str | None:
    """Answer questions about previous input/output or rewrite entity-swap follow-ups using prior turns."""
    if not _allow_followup:
        return None

    turns = get_recent_conversation_turns(limit=6)
    if not turns:
        return None

    last_q, last_a = turns[-1]

    # Do not hijack action/export commands operating on prior turns (e.g., "save your last answer as pdf")
    is_action_on_context = bool(
        re.search(r"\b(?:pdf|save|convert|export|send|e?-?mail|whatsapp|copy|write|file|print)\b", text_lower)
    )

    if not is_action_on_context and any(
        k in text_lower
        for k in (
            "what did i just ask", "what did i ask", "my last question",
            "my previous question", "my last input", "my previous input",
        )
    ):
        return f'Your previous input was: "{last_q}"'

    if not is_action_on_context and any(
        k in text_lower
        for k in (
            "what did you say", "your last answer", "your last output", "last response",
            "previous response", "previous output", "repeat your last", "repeat that",
        )
    ):
        return f"My previous output was: {last_a}"

    if not is_action_on_context and any(
        k in text_lower
        for k in ("summarize our conversation", "what did we discuss", "what have we talked about", "recent conversation", "conversation history")
    ):
        lines = []
        for idx, (uq, ua) in enumerate(turns[-5:], 1):
            ua_short = ua if len(ua) <= 140 else ua[:137].rstrip() + "..."
            lines.append(f"{idx}. You: {uq} -> Baburao: {ua_short}")
        return "Recent conversation context:\n" + "\n".join(lines)

    # Follow-up narrowing a previous capabilities/limitations question (e.g., "what are your limitations" -> "of local agent")
    if re.match(r"^(?:of|for|about)\s+(?:the\s+)?(?:local\s+agent|baburao|your\s+local\s+model|local\s+mode|offline\s+mode)\b", text_lower):
        if "limitation" in last_q.lower() or "limit" in last_q.lower() or "can't" in last_q.lower():
            return BABURAO_LIMITATIONS_SUMMARY
        if any(k in last_q.lower() for k in ("task", "capabilit", "what can you")):
            return BABURAO_CAPABILITIES_SUMMARY

    # Entity-swap follow-up ('who is prime minister of india' -> 'and pakistan?' / 'what about uk?')
    swap_m = re.match(
        r"^(?:what about|how about|and what about|and how about|and)\s+([a-z0-9\s\+\#\-]{2,40})\??$",
        text_lower,
    )
    if swap_m:
        new_entity = swap_m.group(1).strip()
        prev_clean = normalize_phonetics(last_q)
        prep_m = re.match(r"^(.*\b(?:of|in|to|from|for|about|and)\s+)([a-z0-9\s\+\#\-]+)$", prev_clean)
        if prep_m and new_entity not in ("you", "me", "that", "this", "it"):
            rewritten = prep_m.group(1) + new_entity
            # Only match local knowledge/learning routers on entity substitution (never launch apps unexpectedly)
            return resolve_knowledge_or_learning_only(rewritten)

    return None


def resolve_knowledge_or_learning_only(text_lower: str) -> str | None:
    """Resolve personal facts and structured knowledge bases cleanly without side-effect OS actions."""
    learn_res = resolve_learning_intent(text_lower, text_lower)
    if learn_res is not None:
        return learn_res
    for resolver in (
        resolve_world_leaders,
        resolve_indian_geography,
        resolve_indian_ministers,
        resolve_pune,
        resolve_python,
        resolve_astrology,
        resolve_science,
        resolve_math,
    ):
        ans = resolver(text_lower)
        if ans is not None:
            return ans
    return None


BABURAO_CAPABILITIES_SUMMARY = (
    "Here is what Baburao 2.0 (your hybrid local-first desktop AI agent) can perform:\n"
    "1. Windows OS & Hardware Control (Offline Tier 1/2): Adjust volume/brightness, toggle Wi-Fi/Bluetooth, check live battery/CPU/RAM/disk/displays, launch or list installed apps, and manage open windows.\n"
    "2. Local Computer Vision (OpenCV + YOLOv8 + UIRegionCNN + EasyOCR CRNN): Inspect local images (`& 'C:\\...\\img.png'`) or open tabs/screens for colors, shapes, contours, objects, and OCR text, plus click/hover UI elements on screen.\n"
    "3. Offline PDF & File Automation: Convert raw text, previous answers, `.txt`/`.md`/`.py` files, or images directly into multi-page PDFs (`generate_pdf`), and safely read/write/copy/move/trash-delete files.\n"
    "4. Messaging & Brave Browser Automation: Open/play YouTube directly in Brave Browser, open or send WhatsApp Desktop messages, draft/send emails in your connected Mail/Outlook app, and run Playwright web actions.\n"
    "5. Persistent Memory & Auto-Learning: Remember personal facts and phrase mappings across sessions in local SQLite + ChromaDB cosine RAG (`SemanticRerankerFNN`) and auto-distill Tier 4 answers.\n"
    "6. Neural Voice, Math/Code & Research: Always-listening Faster-Whisper ASR + StreamingVAD_RNN + SpeakerTDNN + Piper VITS TTS, AST-sandboxed Python execution, symbolic/arithmetic math (`MathASTRecursiveNet`), and live web search via Tier 4 (Ollama / Groq / Gemini)."
)

BABURAO_LIMITATIONS_SUMMARY = (
    "Honest engineering limitations of Baburao 2.0 (Local Desktop Agent):\n"
    "1. Local Neural Scope (Tiers 1-3): Offline PyTorch models (`DualHeadDesktopNLU`, `TransformerClassifier`, ChromaDB + `SemanticRerankerFNN`) resolve OS controls, learned facts, and cached Q&A in <30ms, but novel open-ended reasoning requires a running local Ollama SLM or internet access for Groq/Gemini Tier 4.\n"
    "2. CPU-Bound Local Vision & Voice: EasyOCR CRNN, YOLOv8, and Faster-Whisper run on CPU by default, so full multi-monitor OCR/detection is slower (~1-3s cropped vs several seconds uncropped) than GPU-accelerated inference.\n"
    "3. Windows Desktop Coupling: UI Automation (`pywinauto`/Win32), WhatsApp Desktop, and connected Mail/Outlook actions require those apps to be installed and visible in an interactive Windows desktop session.\n"
    "4. Sandbox & Destructive-Action Guardrails: `run_python_code` blocks unsafe imports (`os`, `subprocess`, `socket`) by AST policy, `kill_process` blocks critical Windows processes, and `delete_file` moves items to `.trash_backup` rather than permanently wiping disk data.\n"
    "5. Cloud Free-Tier Quotas: When falling back to Groq free-tier models, per-minute token caps apply (handled automatically via history compaction and multi-model fallback, plus 15s request timeouts)."
)


def handle_local_intent(user_text: str, _allow_followup: bool = True) -> str | None:
    """Analyze query and route through Tier 1 modular, conversational context, & Dual-Head Neural NLU dispatchers."""
    text_lower = normalize_phonetics(user_text)

    # 0. Meta-context & entity-swap follow-up resolution from previous (input, output) turns
    ctx_res = _resolve_meta_or_followup_context(text_lower, _allow_followup=_allow_followup)
    if ctx_res is not None:
        return ctx_res

    # 1. System Intent Router (Time, Volume, Brightness, Battery, Radios, Apps, Clicks, Screenshots, Windows)
    sys_res = resolve_system_intent(text_lower, user_text)
    if sys_res is not None:
        return sys_res

    # 2. Simple Greetings & Core Identity Queries
    if text_lower in ("hello", "hi", "hey", "hello!", "hi!", "namaste", "good morning", "good afternoon", "good evening"):
        return synthesize_dynamic_answer("Hello! How can I assist you today?", user_text)

    if any(q in text_lower for q in ("who made you", "who created you", "who is your creator", "who build you", "who is your owner")):
        return "I was built and created by Pratik."

    if text_lower in ("my name", "what is my name", "who i am", "who am i"):
        return "Your name is Pratik."

    if any(q in text_lower for q in ("your name", "who are you", "who you are")):
        return "My name is Baburao, your offline desktop AI assistant."

    if any(
        q in text_lower
        for q in (
            "tell me about baburao", "about baburao", "asking you about baburao", "asking about baburao",
        )
    ):
        return (
            "I am Baburao 2.0, Pratik's local-first neural desktop AI assistant built with a custom PyTorch stack "
            "(DualHeadDesktopNLU, TransformerClassifier, MathASTRecursiveNet, MetaRouterFNN, SemanticRerankerFNN, "
            "ProactiveHealthFNN, UIRegionCNN, VisualGroundingFNN, StreamingVAD_RNN, WakeWordConvGRU, SpeakerTDNN), "
            "ChromaDB cosine RAG memory, Faster-Whisper, Piper VITS, and cloud/Ollama fallback."
        )

    if any(
        q in text_lower
        for q in (
            "are you using rag", "do you use rag", "using rag", "how does your rag",
        )
    ):
        return (
            "Yes. Baburao uses a Strong Local Hybrid RAG engine combining 384-D ChromaDB cosine vector search, "
            "in-memory Okapi BM25 lexical search, Reciprocal Rank Fusion (RRF), entity-conflict & freshness guards, "
            "and SemanticRerankerFNN across `learned_responses`, full Q+A `rag_knowledge`, chunked local `knowledge_docs`, "
            "and `long_term_memory` to ground generalized real-time synthesis."
        )

    if text_lower in ("rag status", "rag stats", "show rag status", "check rag status"):
        from tools.rag_engine import get_rag_stats

        st = get_rag_stats()
        return (
            f"Local Hybrid RAG Status:\n"
            f"- Q+A Knowledge Chunks (`rag_knowledge`): {st['rag_knowledge_chunks']}\n"
            f"- Indexed Local Docs (`knowledge_docs`): {st['knowledge_docs_chunks']}\n"
            f"- Long-Term Memory (`long_term_memory`): {st['long_term_memory_chunks']}\n"
            f"- Live BM25 Index Size: {st['bm25_indexed_chunks']} chunks"
        )

    rag_ingest_m = re.match(
        r"^(?:index|ingest|add)\s+(.+?)\s+(?:into|to|in)\s+(?:my\s+)?(?:local\s+)?rag(?:\s+knowledge)?$",
        user_text.strip(),
        flags=re.IGNORECASE,
    )
    if rag_ingest_m:
        from tools.rag_engine import ingest_rag_document

        target_ref = re.sub(r"^&\s*", "", rag_ingest_m.group(1).strip()).strip().strip('"').strip("'")
        if target_ref:
            return ingest_rag_document(target_ref)

    if any(
        q in text_lower
        for q in (
            "deep learning model", "your local model", "about my local model",
            "which neural network", "what neural network", "what model are you using",
        )
    ):
        return (
            "Baburao runs custom PyTorch models locally: DualHeadDesktopNLU (CharCNN + Transformer + BiGRU), "
            "TransformerClassifier brain, MathASTRecursiveNet (Binary Tree-LSTM RvNN), MetaRouterFNN, "
            "SemanticRerankerFNN, ProactiveHealthFNN, UIRegionCNN + VisualGroundingFNN, StreamingVAD_RNN, "
            "WakeWordConvGRU, SpeakerTDNN, plus Faster-Whisper ASR, Piper VITS TTS, and YOLOv8."
        )

    if any(
        q in text_lower
        for q in (
            "can you generate pdf", "can you create pdf", "can you make pdf",
            "can you generate a pdf", "can you create a pdf", "can you make a pdf",
            "do you generate pdf", "how to generate pdf with you",
        )
    ):
        return (
            "Yes! I can generate PDFs directly offline on your PC:\n"
            "1. Text or Notes -> PDF: e.g., 'convert this text to pdf: Hello world' or paste text and say 'convert this text to pdf'.\n"
            "2. Previous Answer -> PDF: e.g., 'save your last answer as pdf'.\n"
            "3. Image -> PDF: e.g., \"convert 'C:\\Users\\prati\\OneDrive\\Pictures\\Dipex logo.png' to pdf\".\n"
            "4. Text/Code File -> PDF: e.g., 'convert notes.txt to pdf'."
        )

    if any(
        q in text_lower
        for q in (
            "how can i use you offline", "how to use you offline", "how can i use you locally",
            "how can i locally use you", "how can i openly use you", "how do i use you offline",
            "how can i use my local agent", "how to use my local agent", "how to use baburao",
            "how do i use baburao", "how can i use baburao",
        )
    ):
        return (
            "You can use Baburao 2.0 locally right on your Windows PC in three ways: "
            "run `py main.py` for text mode (type `/voice` to switch to voice), "
            "run `py main.py --voice` for hands-free neural voice mode, "
            "or run `py -m uvicorn server:app --port 8000` for the local web dashboard at http://127.0.0.1:8000. "
            "All OS controls, vision tools, PDF generation, memory, Whisper ASR, and Piper TTS work offline!"
        )

    if any(
        q in text_lower
        for q in (
            "what type of task can you perform", "what type of tasks can you",
            "what tasks can you", "what can you do", "what all can you do",
            "what are your capabilities", "your capabilities",
        )
    ):
        return BABURAO_CAPABILITIES_SUMMARY

    if any(
        q in text_lower
        for q in (
            "what are your limitations", "your limitations", "limitations of local agent",
            "limitation of local agent", "limitations of baburao", "what can you not do",
            "what can't you do", "local agent limitations",
        )
    ):
        return BABURAO_LIMITATIONS_SUMMARY

    # 3. Learning & User Fact Interceptor
    learn_res = resolve_learning_intent(text_lower, user_text)
    if learn_res is not None:
        return learn_res

    # 4. Modular Knowledge Routers (Fast Keyword-Guarded Fuzzy Token Matching)
    # Check domain-guarded routers first so math/science don't scan unnecessarily
    leader_res = resolve_world_leaders(text_lower)
    if leader_res is not None:
        return leader_res

    geo_res = resolve_indian_geography(text_lower)
    if geo_res is not None:
        return geo_res

    min_res = resolve_indian_ministers(text_lower)
    if min_res is not None:
        return min_res

    pune_res = resolve_pune(text_lower)
    if pune_res is not None:
        return pune_res

    py_res = resolve_python(text_lower)
    if py_res is not None:
        return py_res

    astro_res = resolve_astrology(text_lower)
    if astro_res is not None:
        return astro_res

    sci_res = resolve_science(text_lower)
    if sci_res is not None:
        return sci_res

    math_res = resolve_math(text_lower)
    if math_res is not None:
        return math_res

    # 5. Neural NLU Intent + BIO Slot Engine (handles rephrased/noisy natural-language OS commands)
    try:
        from neural.nlu_model import resolve_neural_command
        neural_res = resolve_neural_command(user_text)
        if neural_res is not None:
            return neural_res
    except Exception:
        pass

    # 6. Raw / unformatted keyboard-smash guard (keeps text in session turns for 'convert this text to pdf' without polluting ChromaDB)
    if is_gibberish_input(user_text):
        return (
            "That looks like raw or unformatted text rather than a question or command. "
            "I have kept it in session context — say 'convert this text to pdf' if you want it saved as a PDF, "
            "or type another request!"
        )

    return None
