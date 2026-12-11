import os
import re
import sys
import json
import time
import queue
import random
import sqlite3
import threading
import warnings

warnings.filterwarnings("ignore")

from config import get_api_key, get_timestamp, normalize_emojis, reset_cancel, is_cancel_requested
from tools import TOOL_FUNCTIONS
from tools.learning import learn_response, learn_fact

_BG_PERSIST_QUEUE: queue.Queue = queue.Queue()
_BG_PERSIST_STARTED = False
_BG_PERSIST_LOCK = threading.Lock()


def _bg_persist_worker():
    while True:
        fn, args = _BG_PERSIST_QUEUE.get()
        try:
            fn(*args)
        except Exception as err:
            print(f"[Background Persist Warning] {err}")
        finally:
            _BG_PERSIST_QUEUE.task_done()


def _run_or_enqueue_persist(fn, *args):
    """Run persistence/auto-learning off the critical response path (inline under unittest for deterministic mocks)."""
    global _BG_PERSIST_STARTED
    if "unittest" in sys.modules:
        fn(*args)
        return
    if not _BG_PERSIST_STARTED:
        with _BG_PERSIST_LOCK:
            if not _BG_PERSIST_STARTED:
                threading.Thread(target=_bg_persist_worker, daemon=True, name="baburao-bg-persist").start()
                _BG_PERSIST_STARTED = True
    _BG_PERSIST_QUEUE.put((fn, args))

SYSTEM_PROMPT = """You are Baburao, an intelligent, warm, and highly capable neural desktop AI companion running on the user's Windows computer. \
You communicate with polish, clarity, and friendliness.

YOUR ARCHITECTURE & SELF-KNOWLEDGE:
- You were built and created by Pratik.
- You run on a hybrid 4-tier neural routing cascade:
  1. Tier 1 (Local & Dual-Head Neural NLU): Matches system intents and BIO slots (<8ms).
  2. Tier 2 (Local PyTorch Brain + MetaRouterFNN): TransformerClassifier & DualHeadDesktopNLU + FNN Gatekeeper (<15ms).
  3. Tier 3 (ChromaDB Cosine Store + SemanticRerankerFNN): Cosine vector similarity + FNN pair reranker (<30ms).
  4. Tier 4 (Local SLM / Multi-Provider Cloud Fallback): Ollama / Groq / Gemini via PydanticAI with 15s timeout & auto-learning.
- Your vision engine uses OpenCV + YOLOv8 + UIRegionCNN (2D-CNN) + EasyOCR CRNN + VisualGroundingFNN.
- Your voice engine uses StreamingVAD_RNN, SpeakerTDNN (1D-CNN), Faster-Whisper microphone ASR, and Piper VITS TTS.
- You DO persist memory across sessions via local SQLite (`conversation_history`, `learned_facts`, `learned_responses`) and Hybrid ChromaDB+BM25 RAG (`learned_responses`, `rag_knowledge`, `knowledge_docs`, `long_term_memory`). NEVER falsely claim you have no memory between sessions or cannot see the screen / hear the microphone.
- When `[RETRIEVED LOCAL HYBRID RAG KNOWLEDGE]` is provided in context, synthesize an accurate, clear, generalized answer grounded in those local facts (and combine with live tools when real-time data is needed) without parroting irrelevant snippets.
- Keep responses well-structured, concise, and ALWAYS finish your final sentence and Markdown tables cleanly within budget (never trail off mid-sentence, never output placeholder '...' lines, and never leave unfinished headings).

LIVE PC & LOCAL VISION ACCESS:
- You run directly ON Pratik's Windows laptop and have real local tools to inspect it. NEVER say you lack access to the hardware, OS, local files, images, or sensors.
- For local image files (PNG/JPG/WEBP/BMP, including paths like `& 'C:/.../logo.png'`), call `analyze_image_file(image_path)` to inspect them locally with OpenCV + YOLOv8 + EasyOCR CRNN + UIRegionCNN.
- For questions about visible windows, terminal text, or images opened in another tab/screen, ALWAYS call `analyze_screen_qa`, `ocr_screen`, or `detect_screen_objects` — NEVER invent or fabricate terminal output, file sizes, browser tabs, or webpage contents!
- For questions about this computer (displays/monitors, battery, CPU, RAM/memory, storage/disk, open windows, internet speed, processes, network, devices), ALWAYS call `get_display_info`, `get_system_info`, `test_internet_speed`, `list_open_windows`, or `run_command` and answer strictly from the real tool output — NEVER guess numbers!
- For specific historical biographies, dates, regional figures, song lyrics, obscure/unfamiliar people or terms, or current facts, ALWAYS call `web_search` instead of guessing names or places!

COMMUNICATION & TOOL RULES:
- For quick system commands, give concise, friendly confirmations.
- For open-ended questions, coding, or math, give clear, well-structured answers.
- When asked to open a website, web search, URL, or browser, ALWAYS use Brave Browser (`open_url` opens Brave automatically; or `start_application("Brave")` / `brave`) unless the user explicitly specifies another browser.
- When asked to play a song, artist, music, or video on YouTube (e.g. "play song of Sambata"), ALWAYS call `play_youtube(query)` directly — never claim you lack a music-playing tool.
- For messaging requests ('send ... to <person>', 'message <person>'), ALWAYS use `send_whatsapp_message` or `open_whatsapp_chat`. If speech-to-text transcribed a greeting as 'high'/'hai' in a phrase like 'send high to <name>', treat it as the greeting 'Hi' — NEVER refuse it as an illicit term.
- NEVER claim a YouTube video was played, a WhatsApp message was sent, or an email was drafted unless you actually executed the tool and received a success result.
- When asked to generate, create, export, or convert text, notes, summaries, files, or images into a PDF, ALWAYS call `generate_pdf(content=..., title=..., output_path=..., source_file=...)` offline instead of suggesting Microsoft Paint or external tools.
- When asked to write or draft an email (e.g. "write a mail to X about Y"), compose a warm, clear `subject` and polished `body` and ALWAYS call `draft_email(recipient, subject, body)` to open it ready-to-send; NEVER claim an email was drafted or sent without calling `draft_email` first.
- If the user asks you to learn a custom phrase mapping ("when I say X, respond with Y"), call `learn_response`.
- Store personal facts/preferences using `learn_fact` or `store_in_memory`.
- Never claim to be Solar, ULC, ChatGPT, Claude, Gemini, or any external persona, and never invent non-existent tool names like `custom_search`.
- Use native tool calling without raw XML/JSON tags."""

registered_tools = [func for name, func in TOOL_FUNCTIONS.items() if name != "speak"] + [learn_response, learn_fact]


class Agent:
    def __init__(self):
        groq_key = get_api_key("GROQ_API_KEY")
        if groq_key:
            import groq
            self.client = groq.Groq(api_key=groq_key)
        else:
            self.client = None

        self.messages: list = []
        self.active_provider = None
        self.pydantic_agent = None
        self.facts_prompt = ""
        self.local_brain_model = None
        self.local_brain_vocab = None
        self.last_assistant_reply = ""
        self.last_query_time = 0.0
        self._init_agent()
        self._load_chat_history_from_db()

    def _load_facts_prompt(self) -> str:
        try:
            from tools.database import DB_PATH
            from tools.learning import get_facts_version

            cur_ver = get_facts_version()
            if (
                getattr(self, "_facts_cache_version", -1) == cur_ver
                and getattr(self, "_facts_cache_db", None) == DB_PATH
            ):
                return getattr(self, "_facts_cache_str", "")

            if not os.path.exists(DB_PATH):
                return ""
            conn = sqlite3.connect(DB_PATH, timeout=5.0)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='learned_facts'")
            facts_str = ""
            if cursor.fetchone():
                cursor.execute("SELECT fact FROM learned_facts ORDER BY id ASC")
                facts = [row[0] for row in cursor.fetchall()]
                if facts:
                    facts_str = (
                        "\n\nPERSONALIZED USER FACTS & PREFERENCES:\n"
                        + "\n".join(f"- {f}" for f in facts)
                    )
            conn.close()
            self._facts_cache_version = cur_ver
            self._facts_cache_db = DB_PATH
            self._facts_cache_str = facts_str
            return facts_str
        except Exception as e:
            print(f"{get_timestamp()} [Warning] Failed to load learned facts: {e}")
            return ""

    def _init_agent(self):
        # Pre-load Tier 2 PyTorch Brain & Dual-Head NLU
        self._load_local_brain_model()
        try:
            from neural.nlu_model import get_nlu_engine
            get_nlu_engine().load()
        except Exception:
            pass

        # Warm-load ChromaDB ONNX embedder & FNNs in background so first query has zero cold-load lag
        import threading

        def _bg_warm_models():
            try:
                from neural.meta_router_fnn import get_meta_router, get_semantic_reranker
                get_meta_router()
                get_semantic_reranker()
                from tools.vector_store import CHROMA_DIR, get_chroma_collection, embed_query_cached
                from tools.learning import _get_exact_learned_cache
                from tools.rag_engine import get_rag_engine
                _get_exact_learned_cache()
                if os.path.exists(CHROMA_DIR):
                    col = get_chroma_collection("learned_responses", path=CHROMA_DIR)
                    if col.count() > 0:
                        emb = embed_query_cached("hello", col)
                        if emb is not None:
                            col.query(query_embeddings=[emb], n_results=1)
                        else:
                            col.query(query_texts=["hello"], n_results=1)
                    get_rag_engine().ensure_initialized()
            except Exception:
                pass

        threading.Thread(target=_bg_warm_models, daemon=True).start()

        self.facts_prompt = self._load_facts_prompt()

        from neural.local_slm import get_tier4_candidate_specs, build_pydantic_agent_for_spec
        specs = get_tier4_candidate_specs()
        prov_kind, model_name = specs[0]
        self.active_provider = f"{prov_kind}:{model_name}"
        self.pydantic_agent = build_pydantic_agent_for_spec(
            prov_kind,
            model_name,
            SYSTEM_PROMPT + self.facts_prompt,
            [learn_response, learn_fact],
        )
        print(f"\n{get_timestamp()} [Hybrid Neural Init] Local PyTorch Stack [OK] | Tier 4 Primary: {self.active_provider} [OK]")

    def add_local_message(self, role: str, content: str):
        """Append a locally-resolved dialog turn in PydanticAI ModelMessage format."""
        try:
            from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart, TextPart
            if role == "user":
                self.messages.append(ModelRequest(parts=[UserPromptPart(content)]))
            elif role == "assistant":
                self.messages.append(ModelResponse(parts=[TextPart(content)]))
        except Exception as e:
            print(f"[Warning] Failed to append offline message to history: {e}")

    def _run_pydantic_agent_sync(self, current_input: str):
        """Execute PydanticAgent across ordered Tier 4 candidates (Local Ollama SLM -> Groq -> Gemini),
        with dynamic top-K tool pruning (<1.2s latency), timeout=15.0s, and personalized facts."""
        from neural.local_slm import (
            get_tier4_candidate_specs,
            build_pydantic_agent_for_spec,
            select_relevant_tools,
        )

        specs = get_tier4_candidate_specs()
        self.facts_prompt = self._load_facts_prompt()
        full_prompt = SYSTEM_PROMPT + self.facts_prompt
        voice_mode = False
        try:
            from voice import is_voice_mode_active
            voice_mode = "--voice" in sys.argv or is_voice_mode_active()
            if voice_mode:
                full_prompt += (
                    "\n\nVOICE MODE BREVITY (STRICT): Reply in 2-4 clear spoken sentences in plain prose "
                    "(NO Markdown tables, NO headings, NO long bullet lists) unless the user explicitly asks for full details."
                )
        except Exception:
            pass
        raw_tool_q = current_input
        if "\nUSER QUERY: " in raw_tool_q:
            raw_tool_q = raw_tool_q.rsplit("\nUSER QUERY: ", 1)[-1].strip()
        tool_query = raw_tool_q
        try:
            from local_router import get_recent_conversation_turns, is_contextual_followup
            if is_contextual_followup(raw_tool_q):
                recent = get_recent_conversation_turns(limit=1)
                if recent:
                    tool_query = f"{recent[-1][0]} | {raw_tool_q}"
        except Exception:
            pass
        active_tools = select_relevant_tools(tool_query, TOOL_FUNCTIONS, [learn_response, learn_fact])
        last_exception = None

        for prov_kind, model_name in specs:
            spec_tag = f"{prov_kind}:{model_name}"
            try:
                from pydantic_ai.usage import UsageLimits
                self.pydantic_agent = build_pydantic_agent_for_spec(
                    prov_kind,
                    model_name,
                    full_prompt,
                    active_tools,
                    voice_mode=voice_mode,
                )
                self.active_provider = spec_tag
                self._truncate_history()
                result = self.pydantic_agent.run_sync(
                    current_input,
                    message_history=self.messages,
                    usage_limits=UsageLimits(request_limit=5),
                )
                return result, spec_tag
            except Exception as e:
                last_exception = e
                err_str = str(e).lower()
                recoverable = any(
                    k in err_str
                    for k in (
                        "decommissioned", "not_found", "model_not_found", "does not exist",
                        "404", "400", "413", "429", "request too large", "rate_limit",
                        "quota", "connection", "timeout", "timed out",
                    )
                )
                if recoverable:
                    print(f"[Tier 4 Fallback Warning] '{spec_tag}' unavailable ({e}). Trying next candidate...")
                    continue
                raise e

        raise last_exception

    def _continue_truncated_reply(self, user_text: str, partial_reply: str) -> tuple[str, str | None]:
        """Seamlessly complete an answer that hit max_tokens ('length') using a high-budget Tier 4 model."""
        from neural.local_slm import get_tier4_candidate_specs, build_pydantic_agent_for_spec
        from pydantic_ai.usage import UsageLimits

        base = re.sub(r"(?:\s*(?:\.\.\.|…))+\s*$", "", partial_reply or "").rstrip()
        if not base:
            return partial_reply, None

        specs = get_tier4_candidate_specs()
        # Prefer high-OTPM models (e.g. gpt-oss-120b with max_tokens=2048) over 800-token Qwen for continuation
        ordered = [s for s in specs if "qwen" not in s[1].lower()] + [s for s in specs if "qwen" in s[1].lower()]

        cont_system = (
            "You are Baburao, seamlessly finishing an interrupted response. "
            "Continue from the EXACT point where the partial answer stopped. "
            "Do NOT repeat any earlier headings or sentences, do NOT add meta-commentary like 'Here is the continuation', "
            "and conclude the final section cleanly."
        )
        tail_anchor = base[-900:] if len(base) > 900 else base
        cont_prompt = (
            f"Original user request: {user_text}\n\n"
            f"Partial response tail (continue directly right after the final character below):\n"
            f"---\n{tail_anchor}\n---"
        )

        for prov_kind, model_name in ordered:
            spec_tag = f"{prov_kind}:{model_name}"
            try:
                cont_agent = build_pydantic_agent_for_spec(prov_kind, model_name, cont_system, [])
                res = cont_agent.run_sync(cont_prompt, usage_limits=UsageLimits(request_limit=2))
                addition = normalize_emojis(res.output or "", strip_all=False).strip()
                if not addition:
                    continue
                joiner = "" if base[-1] in ("*", "_", "`", "(", "[") else ("\n\n" if addition.startswith(("#", "-", "*", "|", "1.", "2.", "3.", "4.", "5.")) else " ")
                merged = f"{base}{joiner}{addition}"
                return merged, spec_tag
            except Exception as e:
                print(f"[Tier 4 Continuation Warning] '{spec_tag}' continuation skipped ({e}).")
                continue

        return partial_reply, None

    def send(self, user_text: str) -> str:
        """Send a user message through the 4-tier neural cascade and return the final reply."""
        reply, _ = self.send_with_meta(user_text)
        return reply

    def send_with_meta(self, user_text: str) -> tuple[str, str]:
        """Process query through the 4-tier cascade and return (reply, resolved_tier_label)."""
        from tools.database import log_conversation
        from local_router import handle_local_intent, is_contextual_followup, record_conversation_turn, get_recent_conversation_turns

        user_text = normalize_emojis(user_text, strip_all=True, map_commands=True) or user_text
        contextual = is_contextual_followup(user_text)
        log_conversation("user", user_text)

        # ==================== TIER 1: Local & Dual-Head Neural NLU Router ====================
        try:
            local_reply = handle_local_intent(user_text)
            if local_reply is not None:
                print(f"{get_timestamp()} [Hybrid Flow] Handled by Tier 1 Local/Neural NLU Router")
                log_conversation("agent", local_reply)
                record_conversation_turn(user_text, local_reply)
                self.add_local_message("user", user_text)
                self.add_local_message("assistant", local_reply)
                self.last_assistant_reply = local_reply
                return local_reply, "Tier 1 (Local/Neural NLU)"
        except Exception as local_err:
            print(f"{get_timestamp()} [Hybrid Flow Warning] Tier 1 routing failed: {local_err}")

        # ==================== TIER 2: Local PyTorch Brain + MetaRouterFNN ====================
        # Skip standalone brain/cache classification on contextual follow-ups or negated commands ('don't open Brave')
        from routers.system_router import is_negated_command
        negated = is_negated_command(user_text)
        nlu_pred = None
        if not contextual and not negated:
            try:
                from neural.nlu_model import get_nlu_engine, execute_neural_intent, has_valid_intent_anchor
                from neural.meta_router_fnn import get_meta_router, build_meta_router_features
                nlu_pred = get_nlu_engine().predict(user_text)
                if (
                    nlu_pred
                    and nlu_pred["intent"] != "OPEN_REASONING_QA"
                    and nlu_pred["confidence"] >= (0.65 if nlu_pred["known_ratio"] >= 0.60 else 0.88)
                    and nlu_pred["slots_complete"]
                    and has_valid_intent_anchor(nlu_pred["intent"], user_text, nlu_pred["known_ratio"], nlu_pred["token_count"])
                ):
                    router_fnn = get_meta_router()
                    allow_exec = True
                    if router_fnn is not None:
                        feats = build_meta_router_features(user_text, nlu_pred)
                        route_id = int(router_fnn(feats).argmax(dim=-1).item())
                        allow_exec = route_id in (0, 1)
                    if allow_exec:
                        nlu_exec = execute_neural_intent(nlu_pred["intent"], nlu_pred["slots"], user_text)
                        if nlu_exec:
                            print(f"{get_timestamp()} [Hybrid Flow] Handled by Tier 2 DualHeadDesktopNLU (Conf: {nlu_pred['confidence']:.4f})")
                            log_conversation("agent", nlu_exec)
                            record_conversation_turn(user_text, nlu_exec)
                            self.add_local_message("user", user_text)
                            self.add_local_message("assistant", nlu_exec)
                            self.last_assistant_reply = nlu_exec
                            return nlu_exec, "Tier 2 (PyTorch Neural NLU)"
            except Exception as nlu_err:
                print(f"{get_timestamp()} [Hybrid Flow Warning] Tier 2 DualHeadNLU skipped: {nlu_err}")

            # 2b. Local PyTorch TransformerClassifier (Vocabulary Check + Confidence >= 0.55 per AGENTS.md)
            reply, confidence = self._query_local_brain(user_text)
            if reply is not None and confidence >= 0.55:
                if "training completed successfully" in reply.lower():
                    self._load_local_brain_model()
                executed_reply = normalize_emojis(execute_predicted_response(user_text, reply), strip_all=False)
                print(f"{get_timestamp()} [Hybrid Flow] Handled by Tier 2 PyTorch Brain (Confidence: {confidence:.4f})")
                log_conversation("agent", executed_reply)
                record_conversation_turn(user_text, executed_reply)
                self.add_local_message("user", user_text)
                self.add_local_message("assistant", executed_reply)
                self.last_assistant_reply = executed_reply
                return executed_reply, "Tier 2 (PyTorch Brain)"

        # ==================== TIER 3: Cosine ChromaDB + SemanticRerankerFNN ====================
        # Bare topic words ('linux', 'amazon prime') are definition requests: retrieve/ask as 'what is X'
        retrieval_query = user_text if contextual else expand_bare_topic_query(user_text)
        if not contextual:
            try:
                from tools.learning import query_learned_response_with_meta
                learned_reply, cos_sim, _, rerank_prob = query_learned_response_with_meta(retrieval_query)
                if learned_reply:
                    executed_reply = normalize_emojis(execute_predicted_response(user_text, learned_reply), strip_all=False)
                    self.last_assistant_reply = executed_reply
                    print(f"{get_timestamp()} [Hybrid Flow] Handled by Tier 3 Cosine ChromaDB (sim={cos_sim:.3f}, rerank={rerank_prob:.3f})")
                    log_conversation("agent", executed_reply)
                    record_conversation_turn(user_text, executed_reply)
                    self.add_local_message("user", user_text)
                    self.add_local_message("assistant", executed_reply)
                    return executed_reply, "Tier 3 (Cosine Chroma + FNN)"
            except Exception as search_err:
                print(f"{get_timestamp()} [Hybrid Flow Warning] Tier 3 ChromaDB query failed: {search_err}")

        # ==================== TIER 4: Local SLM / Cloud Fallback + Auto-Learning ====================
        try:
            from voice import is_voice_mode_active, speak_filler_async
            if "--voice" in sys.argv or is_voice_mode_active():
                speak_filler_async()
        except Exception:
            pass

        current_input = retrieval_query
        loop_count = 0

        context_blocks: list[str] = []
        recent_turns = get_recent_conversation_turns(limit=3)
        if recent_turns and (contextual or not self.messages):
            turn_lines = []
            for r_q, r_a in recent_turns:
                if len(r_a) <= 260:
                    r_a_short = r_a
                else:
                    cut = r_a[:260]
                    dot = cut.rfind(". ")
                    r_a_short = (cut[: dot + 1] if dot >= 100 else cut.rstrip()) + " [summary]"
                turn_lines.append(f"User: {r_q}\nAgent: {r_a_short}")
            context_blocks.append("[RECENT CONVERSATION CONTEXT (Previous Inputs & Outputs):\n" + "\n---\n".join(turn_lines) + "]")

        rag_query = retrieval_query
        if contextual and recent_turns:
            rag_query = f"{recent_turns[-1][0]} {user_text}"

        # Strong Local Hybrid RAG (Dense 384-D + Okapi BM25 + RRF + Entity/Reranker across Q+A, local docs & memory)
        rag_injected = False
        try:
            from tools.rag_engine import get_rag_engine

            rag_block, rag_hits = get_rag_engine().build_rag_context_block(
                rag_query,
                top_k=4,
                max_chars=1400,
            )
            if rag_block:
                context_blocks.append(rag_block)
                rag_injected = True
                print(f"{get_timestamp()} [Hybrid RAG] Grounded Tier 4 with {len(rag_hits)} local passages")
        except Exception:
            pass

        if not rag_injected:
            try:
                from tools.memory import query_memory
                mem_res = query_memory(rag_query)
                if mem_res and not mem_res.startswith("Error") and "No memories found" not in mem_res and "No long-term memories" not in mem_res:
                    context_blocks.append(f"[RETRIEVED LONG-TERM MEMORY CONTEXT:\n{mem_res}]")
            except Exception:
                pass

        if context_blocks:
            current_input = "\n\n".join(context_blocks) + f"\n\nUSER QUERY: {user_text}"

        reset_cancel()
        executed_tools_trace: list[dict] = []

        try:
            while loop_count < 5:
                if is_cancel_requested():
                    return "Execution cancelled by user.", "Cancelled"

                result, used_provider = self._run_pydantic_agent_sync(current_input)
                new_msgs = result.new_messages()
                self.messages.extend(new_msgs)
                executed_tools_trace.extend(_extract_native_tool_calls(new_msgs))

                reply = normalize_emojis(result.output, strip_all=False)
                if "<function=" not in reply:
                    in_voice = False
                    try:
                        from voice import is_voice_mode_active
                        in_voice = "--voice" in sys.argv or is_voice_mode_active()
                    except Exception:
                        pass
                    if not in_voice and _was_response_cut_off(new_msgs, reply):
                        merged_reply, cont_prov = self._continue_truncated_reply(user_text, reply)
                        if cont_prov and len(merged_reply) > len(reply):
                            reply = merged_reply
                            used_provider = f"{used_provider}+{cont_prov}"
                            try:
                                from pydantic_ai.messages import ModelResponse, TextPart
                                if self.messages and isinstance(self.messages[-1], ModelResponse):
                                    self.messages[-1] = ModelResponse(parts=[TextPart(reply)])
                            except Exception:
                                pass
                    self._truncate_history()
                    self.last_assistant_reply = reply
                    record_conversation_turn(user_text, reply)
                    _run_or_enqueue_persist(log_conversation, "agent", reply)
                    if not contextual:
                        _run_or_enqueue_persist(
                            self._auto_learn_and_distill, retrieval_query, reply, used_provider, executed_tools_trace
                        )
                    return reply, f"Tier 4 ({used_provider})"

                parsed = parse_function_tag(reply)
                if not parsed:
                    self._truncate_history()
                    self.last_assistant_reply = reply
                    record_conversation_turn(user_text, reply)
                    _run_or_enqueue_persist(log_conversation, "agent", reply)
                    if not contextual:
                        _run_or_enqueue_persist(
                            self._auto_learn_and_distill, retrieval_query, reply, used_provider, executed_tools_trace
                        )
                    return reply, f"Tier 4 ({used_provider})"

                tool_name, args = parsed
                executed_tools_trace.append({"tool": tool_name, "args": args})
                if tool_name in TOOL_FUNCTIONS:
                    try:
                        if tool_name == "analyze_screen_qa" and "question" not in args:
                            args["question"] = user_text
                        if tool_name == "web_search" and "query" not in args:
                            args["query"] = user_text
                        tool_result = TOOL_FUNCTIONS[tool_name](**args)
                    except Exception as err:
                        tool_result = f"Error executing tool: {err}"
                else:
                    tool_result = f"Error: Tool '{tool_name}' is not registered."

                self.add_local_message("assistant", reply)
                self.add_local_message("user", f"Tool result for {tool_name}: {tool_result}")
                current_input = f"Tool result for {tool_name}: {tool_result}"
                loop_count += 1

            self._truncate_history()
            return "Error: Maximum tool execution loops exceeded.", "Tier 4 (Loop Limit)"
        except Exception as e:
            err_lower = str(e).lower()
            if any(term in err_lower for term in ("rate_limit", "429", "getaddrinfo", "dns", "connection", "connect_timeout", "timed out", "timeout", "network", "offline")):
                offline_msg = (
                    "I am currently offline or unable to reach the cloud fallback server. "
                    "All local neural commands, vision tools, and learned memories remain active!"
                )
                return offline_msg, "Offline Fallback"
            return f"Error communicating with the cloud server: {e}", "Tier 4 (Error)"

    def _auto_learn_and_distill(self, user_text: str, reply: str, provider_label: str, tool_trace: list[dict]):
        """Auto-save genuine timeless Tier 4 text replies via learn_response() and log distillation trace."""
        from tools.train_brain import _is_garbage_response
        from neural.local_slm import record_distillation_example

        record_distillation_example(user_text, reply, provider_label, tool_trace)

        # Never cache live/ephemeral tool snapshots or desktop/messaging/file side-effect actions
        ephemeral_tools = {
            "get_display_info", "get_system_info", "list_open_windows", "analyze_screen_qa",
            "analyze_image_file", "detect_screen_objects", "generate_pdf", "play_youtube",
            "ingest_rag_document", "ocr_screen", "take_screenshot", "test_internet_speed", "run_command",
            "start_application", "open_whatsapp_chat", "send_whatsapp_message", "draft_email", "gui_type_text", "gui_press_keys",
            "click_text_on_screen", "control_click", "control_type_text", "play_macro",
            "write_file", "edit_file_replace", "delete_file", "move_file", "copy_file",
            "kill_process", "set_volume", "set_brightness", "open_url",
        }
        used_tools = {t.get("tool") for t in tool_trace}
        if used_tools & ephemeral_tools:
            return

        from local_router import is_gibberish_input
        if is_gibberish_input(user_text):
            return

        q_low = user_text.lower().strip()
        # Never auto-learn cut-off voice fragments or conversational repairs
        if (
            q_low.endswith("...")
            or q_low.startswith(("the question was", "no, i was asking", "i'll cut it"))
            or re.search(r"\b(?:was|his|her|their|please|the|a|an|of|to|in)$", q_low.rstrip("?.!"))
        ):
            return

        live_query_terms = (
            "my laptop", "my pc", "my computer", "this laptop", "this pc",
            "installed app", "installed application", "running process",
            "open window", "currently open", "battery", "volume", "brightness", "screenshot",
            "memory percentage", "ram percentage", "my storage", "disk space", "my disk",
            "on screen", "on display", "on my screen", "current screen", "from the terminal",
            "in the terminal", "what is on it", "what is on my", "microsoft edge",
            "whatsapp", "send message", "send a message", "send hi", "send high", "message to ",
            "weather", "current time",
            "write a mail", "draft an email", "send a mail", "send an email", "email to ", "mail to ",
            "my age", "my birthday", "my birth date", "my name", "my hobby", "my favorite",
            "http://", "https://", ":\\", ":/",
        )
        if any(term in q_low for term in live_query_terms):
            return

        if not _is_garbage_response(reply) and not _is_truncated_reply(reply) and len(reply.strip()) >= 18:
            try:
                learn_response(user_text, reply)
            except Exception as learn_err:
                print(f"{get_timestamp()} [Hybrid Learn Warning] Failed to auto-learn response: {learn_err}")

    def _load_chat_history_from_db(self):
        """Load recent complete turns of message history from SQLite into PydanticAI format (never mid-sliced with '...')."""
        try:
            from tools.database import DB_PATH
            from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart, TextPart

            self.messages = []
            if not os.path.exists(DB_PATH):
                return

            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_history'")
            if not cursor.fetchone():
                conn.close()
                return
            cursor.execute("SELECT speaker, text FROM conversation_history ORDER BY id DESC LIMIT 10")
            rows = cursor.fetchall()
            conn.close()
            rows.reverse()

            from local_router import record_conversation_turn
            pending_user_q = None
            for speaker, text in rows:
                sp_low = speaker.lower()
                if sp_low == "user":
                    pending_user_q = text
                elif sp_low in ("agent", "assistant"):
                    if pending_user_q is None:
                        continue
                    record_conversation_turn(pending_user_q, text)
                    self.last_assistant_reply = text
                    # Only seed complete, non-truncated turns into LLM message_history so it never mimics '...' cutoffs
                    if not (len(text) > 80 and _is_truncated_reply(text)):
                        self.messages.append(ModelRequest(parts=[UserPromptPart(pending_user_q)]))
                        self.messages.append(ModelResponse(parts=[TextPart(text)]))
                    pending_user_q = None
            self._truncate_history()
        except Exception as e:
            print(f"[Warning] Failed to load chat history from database: {e}")

    def _truncate_history(self):
        """Keep up to 3 complete turns (never slicing ModelResponse with '...') so Tier 4 stays <7000 ITPM and never mimics ellipsis."""
        try:
            from pydantic_ai.messages import ModelRequest, UserPromptPart, ToolReturnPart

            # Trim huge raw tool return payloads without using '...'
            for msg in self.messages:
                if isinstance(msg, ModelRequest):
                    for part in getattr(msg, "parts", []):
                        if isinstance(part, ToolReturnPart) and isinstance(part.content, str) and len(part.content) > 600:
                            part.content = part.content[:600].rstrip() + "\n[tool output trimmed]"

            def _user_indices():
                return [
                    idx for idx, msg in enumerate(self.messages)
                    if isinstance(msg, ModelRequest) and any(isinstance(p, UserPromptPart) for p in msg.parts)
                ]

            MAX_TURNS = 3
            u_idx = _user_indices()
            if len(u_idx) > MAX_TURNS:
                self.messages = self.messages[u_idx[-MAX_TURNS] :]

            # Drop oldest whole turns if total history characters still exceed ~7500 chars (~1900 tokens)
            MAX_HISTORY_CHARS = 7500
            while True:
                u_idx = _user_indices()
                if len(u_idx) <= 1:
                    break
                total_chars = sum(
                    len(str(getattr(p, "content", "")))
                    for m in self.messages
                    for p in getattr(m, "parts", [])
                )
                if total_chars <= MAX_HISTORY_CHARS:
                    break
                self.messages = self.messages[u_idx[1] :]
        except Exception as e:
            print(f"[Warning] Truncation failed: {e}")

    def _load_local_brain_model(self):
        """Pre-load the local PyTorch TransformerClassifier and vocab into memory."""
        import torch
        from tools.train_brain import MODEL_PATH, VOCAB_PATH, TransformerClassifier

        self.local_brain_model = None
        self.local_brain_vocab = None

        if os.path.exists(MODEL_PATH) and os.path.exists(VOCAB_PATH):
            try:
                with open(VOCAB_PATH, "r", encoding="utf-8") as f:
                    self.local_brain_vocab = json.load(f)

                checkpoint = torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=False)
                self.local_brain_model = TransformerClassifier(
                    vocab_size=checkpoint["vocab_size"],
                    embed_dim=64,
                    num_heads=4,
                    ff_dim=128,
                    num_classes=checkpoint["num_classes"],
                    max_len=checkpoint["max_len"],
                )
                self.local_brain_model.load_state_dict(checkpoint["model_state_dict"])
                self.local_brain_model.eval()
            except Exception as e:
                print(f"[Local Brain Warning] Failed to load model: {e}")

    def _query_local_brain(self, text: str) -> tuple[str | None, float]:
        """Run inference on pre-loaded Tier 2 PyTorch TransformerClassifier."""
        import torch
        from tools.train_brain import clean_and_tokenize

        if not self.local_brain_model or not self.local_brain_vocab:
            self._load_local_brain_model()
            if not self.local_brain_model or not self.local_brain_vocab:
                return None, 0.0

        now = time.time()
        if now - self.last_query_time > 120.0:
            self.last_assistant_reply = ""
        self.last_query_time = now

        try:
            word_index = self.local_brain_vocab["word_index"]
            responses = self.local_brain_vocab["responses"]
            max_len = self.local_brain_vocab["max_len"]

            # Mandatory Vocabulary Check (AGENTS.md Rule 1.2)
            STOP_WORDS = {
                "what", "is", "my", "your", "who", "where", "how", "when", "why",
                "the", "a", "an", "do", "you", "i", "can", "in", "it", "on", "at",
                "to", "for", "of", "tell", "me", "are", "this", "that", "there", "be",
            }
            user_words = clean_and_tokenize(text)
            non_stop_known_words = [w for w in user_words if w in word_index and w not in STOP_WORDS]
            if not non_stop_known_words:
                return None, 0.0

            prev_context = self.last_assistant_reply.strip().lower()
            full_query = f"{prev_context} | {text}" if prev_context else f" | {text}"

            words = clean_and_tokenize(full_query)
            unk_id = word_index.get("<UNK>", 0)
            seq = [word_index.get(w, unk_id) for w in words]
            if not seq:
                return None, 0.0

            seq = seq[:max_len] + [0] * max(0, max_len - len(seq))
            input_tensor = torch.tensor([seq], dtype=torch.long)

            with torch.no_grad():
                outputs = self.local_brain_model(input_tensor)
                probs = torch.softmax(outputs, dim=1).squeeze(0)
                max_prob, best_idx = torch.max(probs, dim=0)

            confidence = float(max_prob.item())
            best_idx = int(best_idx.item())
            pred_resp = responses[best_idx]
            if pred_resp == "__OOD__":
                return None, 0.0
            if confidence >= 0.55:
                self.last_assistant_reply = pred_resp
            return pred_resp, confidence
        except Exception as e:
            print(f"[Local Brain Error] {e}")
            return None, 0.0


_BARE_TOPIC_STOP = {
    "who", "what", "where", "when", "why", "how", "which", "whose", "is", "are", "do", "does", "can",
    "open", "close", "play", "set", "turn", "click", "show", "list", "start", "launch", "search", "take",
    "scroll", "mute", "unmute", "tell", "explain", "define", "describe", "please", "thanks", "thank",
    "ok", "okay", "yes", "no", "bye", "goodbye", "hi", "hello", "hey", "stop", "exit", "quit", "sleep",
    "i", "my", "me", "you", "your",
    "in", "of", "for", "on", "to", "with", "from", "by", "at", "about", "as", "into", "without",
    "more", "less", "detail", "details", "brief", "short", "deeper", "and", "or", "but", "also", "vs",
}


def _is_truncated_reply(reply_text: str) -> bool:
    """Detect mid-sentence / mid-table / mid-heading / ellipsis token-limit cutoffs so truncated outputs are never cached."""
    txt = (reply_text or "").rstrip()
    if not txt:
        return True
    if txt.count("```") % 2 == 1:
        return True
    last_line = txt.splitlines()[-1].strip()
    if not last_line:
        return True
    if last_line in ("...", "…") or txt.endswith(("...", "…")):
        return True
    if re.match(r"^(?:#{1,6}|[-*+•]|\d+\.|---)\s*$", last_line):
        return True
    if last_line.startswith("|") and not last_line.endswith("|"):
        return True
    if re.match(r"^\d+\.\s+\*\*[^*]+\*\*$", last_line):
        return True
    if len(txt) > 220 and last_line[-1] not in ".!?:;)]\"'`|}":
        return True
    return False


def _was_response_cut_off(new_msgs: list, reply_text: str) -> bool:
    """Return True if the LLM stopped due to max_tokens ('length') or produced a truncated response."""
    for m in new_msgs or []:
        if getattr(m, "finish_reason", None) == "length":
            return True
    if len((reply_text or "").strip()) >= 120 and _is_truncated_reply(reply_text):
        return True
    return False


def expand_bare_topic_query(text: str) -> str:
    """Turn a bare 1-3 word English topic ('linux', 'amazon prime') into a definition request ('what is linux')."""
    raw = text.strip()
    if "," in raw or ";" in raw or raw.endswith("..."):
        return text
    low = raw.lower().rstrip("?.!")
    # Never rewrite URLs, file paths, PowerShell '& ...' path drops, or media filenames as bare topics
    if any(m in low for m in ("http://", "https://", "www.", "://", ":\\", ":/")) or low.startswith(("&", "'", '"')):
        return text
    if re.search(r"\.(?:png|jpg|jpeg|webp|bmp|gif|tiff|svg|pdf|txt|py|exe|docx?|xlsx?|mp[34]|mkv)\b", low):
        return text
    toks = low.split()
    if not toks or len(toks) > 3:
        return text
    if toks[-1] in {"was", "is", "are", "were", "his", "her", "their", "the", "a", "an", "of", "to", "in", "for", "with", "please"}:
        return text
    if not low.isascii() or any(ch.isdigit() for ch in low):
        return text
    conv_rejects = {"not", "never", "ever", "mine", "yours", "ok", "okay", "yes", "no", "understood", "sorry"}
    if any(t in _BARE_TOPIC_STOP or t in conv_rejects for t in toks):
        return text
    from local_router import is_gibberish_input
    if is_gibberish_input(raw):
        return text
    return f"what is {low}"


def _extract_native_tool_calls(messages: list) -> list[dict]:
    """Collect native PydanticAI tool calls from a run for distillation logging."""
    calls = []
    try:
        from pydantic_ai.messages import ToolCallPart
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if isinstance(part, ToolCallPart):
                    args = part.args
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"raw": args}
                    calls.append({"tool": part.tool_name, "args": args or {}})
    except Exception:
        pass
    return calls


def parse_function_tag(text: str) -> tuple[str, dict] | None:
    """Parse legacy/hallucinated XML-style function calls from LLM responses."""
    match = re.search(r"<function=([^>]+)>(.*?)</function>", text, re.DOTALL)
    if not match:
        match = re.search(r"<function=([^>]+)>(.*)", text, re.DOTALL)
    if not match:
        match = re.search(r"<function=(.*?)(?:</function>|>|$)", text, re.DOTALL)
        if not match:
            return None

    full_content = match.group(0)
    name_match = re.search(r"<function=[\"'\s]*([a-zA-Z0-9_]+)", full_content)
    if not name_match:
        return None
    func_name = name_match.group(1)

    json_match = re.search(r"(\{.*?\})", full_content, re.DOTALL)
    args = {}
    if json_match:
        try:
            args = json.loads(json_match.group(1))
        except Exception:
            try:
                args = json.loads(json_match.group(1).replace("'", '"'))
            except Exception:
                pass
    return func_name, args


def execute_predicted_response(user_text: str, predicted_response: str) -> str:
    if predicted_response.lower().startswith("start "):
        from tools.shell import run_command
        cmd = predicted_response.strip()
        run_command(cmd)
        return f"I have run: {cmd}"

    if predicted_response.lower().startswith("run_command:"):
        cmd = predicted_response[len("run_command:") :].strip()
        from tools.shell import run_command
        return run_command(cmd)

    if "<gui_type_text" in predicted_response:
        text_match = re.search(r'text=["\'](.*?)["\']', predicted_response)
        enter_match = re.search(r'press_enter=["\']?(true|false|1|0)["\']?', predicted_response, re.IGNORECASE)
        if text_match:
            txt = text_match.group(1)
            press_enter = not (enter_match and enter_match.group(1).lower() in ("false", "0"))
            from tools.editor import gui_type_text
            gui_type_text(txt, press_enter=press_enter)
            return f"I have typed '{txt}' on your screen."

    if "<gui_press_keys" in predicted_response:
        json_match = re.search(r"<gui_press_keys>(.*?)</gui_press_keys>", predicted_response, re.DOTALL)
        if json_match:
            try:
                keys_data = json.loads(json_match.group(1).strip())
                keys = keys_data.get("keys", [])
                if keys:
                    from tools.editor import gui_press_keys
                    gui_press_keys(keys)
                    return f"I have pressed the keys: {', '.join(keys)}."
            except Exception as parse_err:
                print(f"[Fallback Key Press Error] {parse_err}")

    if "i have opened" in predicted_response.lower() and "website" not in predicted_response.lower():
        match = re.search(r"i have opened\s+(.+?)\.?", predicted_response, re.IGNORECASE)
        if match:
            app_name = match.group(1).lower().strip()
            from routers.system_router import COMMON_APPS
            cmd = COMMON_APPS.get(app_name)
            if not cmd:
                for k, v in COMMON_APPS.items():
                    if k in app_name or app_name in k:
                        cmd = v
                        break
            if cmd:
                from tools.shell import run_command
                run_command(cmd)
                return predicted_response

    if "set volume to" in predicted_response.lower():
        match = re.search(r"(\d+)%", predicted_response)
        if match:
            from tools.system_control import set_volume
            set_volume(int(match.group(1)))
            return predicted_response

    if "set screen brightness to" in predicted_response.lower():
        match = re.search(r"(\d+)%", predicted_response)
        if match:
            from tools.system_control import set_brightness
            set_brightness(int(match.group(1)))
            return predicted_response

    return predicted_response
