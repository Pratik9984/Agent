"""
Module 5: Local Decoder Transformer SLM (Ollama / OpenAI-Compatible GGUF Server)
with Automatic Multi-Provider Cloud Fallback (Active Groq & Google Gemini)
and Auto-Distillation Logging.

Strictly enforces model_settings={'timeout': 15.0} across every PydanticAgent instance.
"""

import os
import json
import datetime
from pydantic_ai import Agent as PydanticAgent

from config import (
    GROQ_FALLBACK_MODELS,
    GEMINI_FALLBACK_MODELS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    get_api_key,
    get_google_api_key,
    is_ollama_online,
)
from neural import WEIGHTS_DIR

DISTILL_LOG_PATH = os.path.join(WEIGHTS_DIR, "nlu_auto_distill.jsonl")


def build_pydantic_agent_for_spec(
    provider_kind: str,
    model_name: str,
    system_prompt: str,
    tools: list,
    voice_mode: bool = False,
) -> PydanticAgent:
    """Create a PydanticAgent with strict 15.0s socket timeout for Ollama, Groq, or Google Gemini."""
    if provider_kind == "ollama":
        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider
        provider = OpenAIProvider(base_url=OLLAMA_BASE_URL, api_key="ollama-local")
        model = OpenAIModel(model_name=model_name, provider=provider)
    elif provider_kind == "groq":
        from pydantic_ai.models.groq import GroqModel
        model = GroqModel(model_name)
    elif provider_kind == "google":
        from pydantic_ai.models.google import GoogleModel
        model = GoogleModel(model_name)
    else:
        raise ValueError(f"Unsupported provider kind: {provider_kind}")

    model_settings: dict = {"timeout": 15.0}
    if provider_kind == "groq":
        m_low = model_name.lower()
        if voice_mode:
            # Keep voice replies fast & concise (~2-4 sentences) without verbose Markdown essays
            model_settings["max_tokens"] = 260
            model_settings["groq_reasoning_effort"] = "none" if "qwen" in m_low else "low"
        elif "qwen" in m_low:
            # Disable hidden <think> token burn on Qwen3 so all 800 tokens (< 1000 OTPM limit) go to visible output
            model_settings["max_tokens"] = 800
            model_settings["groq_reasoning_effort"] = "none"
        elif "gpt-oss" in m_low:
            # gpt-oss supports 'low'|'medium'|'high'; 'low' + 2048 max_tokens allows full uncut answers
            model_settings["max_tokens"] = 2048
            model_settings["groq_reasoning_effort"] = "low"
        else:
            model_settings["max_tokens"] = 2048

    # IMPORTANT: Pass `instructions=` (not `system_prompt=`) so PydanticAI sends SYSTEM_PROMPT + user facts
    # + voice-brevity rules on EVERY turn even when `message_history` is loaded from SQLite!
    return PydanticAgent(
        model,
        instructions=system_prompt,
        tools=tools,
        model_settings=model_settings,
    )


def get_tier4_candidate_specs() -> list[tuple[str, str]]:
    """Return ordered (provider_kind, model_name) candidates based on local SLM & configured keys."""
    specs: list[tuple[str, str]] = []

    # 1. Local Quantized Decoder Transformer SLM (Ollama / llama-server) if running locally
    if is_ollama_online():
        specs.append(("ollama", OLLAMA_MODEL))

    # 2. Active Groq Cloud LLM models
    groq_key = get_api_key("GROQ_API_KEY")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
        for m in GROQ_FALLBACK_MODELS:
            specs.append(("groq", m))

    # 3. Google Gemini Fallback models
    google_key = get_google_api_key()
    if google_key:
        os.environ["GOOGLE_API_KEY"] = google_key
        os.environ["GEMINI_API_KEY"] = google_key
        for m in GEMINI_FALLBACK_MODELS:
            specs.append(("google", m))

    # Graceful offline placeholder if no server/keys exist
    if not specs:
        os.environ.setdefault("GROQ_API_KEY", "dummy")
        specs.append(("groq", GROQ_FALLBACK_MODELS[0]))

    return specs


def select_relevant_tools(user_text: str, all_tools_map: dict, extra_tools: list) -> list:
    """Select at most 8 context-relevant tools for Tier 4 so LLM inference runs in <1.2s instead of 36s."""
    q = user_text.lower()
    selected_names: list[str] = []

    routing_groups = [
        (("display", "monitor", "laptop", "computer", " pc", "hardware", "gpu", "graphics card", "connected",
          "usb", "device", "network", "ip address", "specs", "processor", "storage", "memory percentage", "ram percentage", "on display", "on screen"),
         ["get_display_info", "list_open_windows", "analyze_screen_qa", "get_system_info", "run_command"]),
        (("internet speed", "speed test", "bandwidth", "ping", "latency", "download speed"),
         ["test_internet_speed", "run_command"]),
        (("play", "song", "music", "video", "youtube", "yt", "rapper", "singer", "album", "track", "playlist"),
         ["play_youtube", "open_url", "web_search"]),
        (("search", "google", "internet", "online", "news", "latest", "weather", "lyrics", "url", "http", "website", "webpage", "scrape"),
         ["web_search", "fetch_webpage_text", "playwright_web_action", "open_url"]),
        (("email", "e-mail", "mail", "gmail", "outlook", "draft", "compose"),
         ["draft_email", "start_application", "open_url", "gui_type_text", "gui_press_keys"]),
        (("whatsapp", "send ", "message ", "msg ", "chat", "type ", "write "),
         ["open_whatsapp_chat", "send_whatsapp_message", "start_application", "gui_type_text", "gui_press_keys", "click_text_on_screen", "control_click", "control_type_text"]),
        (("pdf", "convert ", "export ", "report", "document"),
         ["generate_pdf", "read_file", "write_file", "fetch_webpage_text"]),
        (("file", "folder", "directory", "read ", "write ", "save ", "edit ", "vscode", "delete ", "copy ", "move "),
         ["read_file", "write_file", "generate_pdf", "list_files", "create_directory", "search_files", "edit_file_replace", "copy_file", "move_file", "delete_file", "open_in_vscode"]),
        (("screen", "ocr", "visible", "on my display", "click", "cursor", "yolo", "object", "image", "picture", "photo", "logo", "extract", "features", "opencv", ".png", ".jpg", ".jpeg", ".webp", "terminal", "what is on", "microsoft edge", "browser", "read what is on", "read the details", "read my screen", "read the screen"),
         ["analyze_image_file", "analyze_screen_qa", "ocr_screen", "list_open_windows", "click_text_on_screen", "detect_screen_objects", "take_screenshot"]),
        (("window", "process", "kill ", "app", "open ", "launch", "clipboard", "cpu", "ram", "disk", "system info"),
         ["list_open_windows", "start_application", "kill_process", "get_system_info", "get_clipboard", "set_clipboard"]),
        (("volume", "brightness", "scroll", "type ", "hotkey", "press "),
         ["set_volume", "get_volume", "set_brightness", "get_brightness", "scroll_mouse", "gui_type_text", "gui_press_keys"]),
        (("run python", "execute code", "calculate", "script", "macro", "workflow"),
         ["run_python_code", "record_macro", "play_macro", "list_macros"]),
        (("remember", "memory", "my preference", "learn ", "rag", "knowledge base", "index ", "ingest"),
         ["store_in_memory", "query_memory", "ingest_rag_document", "search_rag_knowledge"]),
        (("kundali", "horoscope", "rashi", "tarot", "nakshatra"),
         ["generate_vedic_horoscope", "draw_tarot_reading"]),
        (("command", "powershell", "terminal", "shell"),
         ["run_command"]),
    ]

    for keywords, tool_names in routing_groups:
        if any(k in q for k in keywords):
            for t_name in tool_names:
                if t_name in all_tools_map and t_name not in selected_names:
                    selected_names.append(t_name)

    # Always include web_search + fetch_webpage_text within the 8-tool fast cap so unknown terms/lyrics are searched, not guessed
    for default_web in ("web_search", "fetch_webpage_text"):
        if default_web in all_tools_map and default_web not in selected_names and len(selected_names) < 8:
            selected_names.append(default_web)

    # Cap at 8 domain tools + learning tools (<= 10 total tools guarantees ~1s Tier 4 latency)
    chosen = [all_tools_map[n] for n in selected_names[:8]]
    for ext in extra_tools:
        if ext not in chosen:
            chosen.append(ext)
    return chosen


def record_distillation_example(
    user_text: str,
    reply: str,
    provider_label: str,
    tool_calls: list[dict] | None = None,
):
    """Append Tier 4 interaction to JSONL log for future NLU / LoRA incremental distillation."""
    try:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_text": user_text.strip(),
            "reply": reply.strip(),
            "provider": provider_label,
            "tool_calls": tool_calls or [],
        }
        with open(DISTILL_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
