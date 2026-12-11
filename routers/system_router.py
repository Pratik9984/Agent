"""
Modular System Intent Router.
Handles time, date, volume, brightness, battery, Wi-Fi/Bluetooth radio toggles,
app launching, window control, media playback, mouse clicks/hover/scroll, and screenshots.
"""

import os
import datetime
import re
import ctypes
import urllib.parse
from ctypes import wintypes
from tools.shell import run_command
from tools.system_control import (
    set_volume,
    get_volume,
    set_brightness,
    get_brightness,
    click_mouse,
    take_screenshot,
    scroll_mouse,
)
from tools.window_control import list_open_windows, start_application

COMMON_APPS = {
    "chrome": "start chrome",
    "google chrome": "start chrome",
    "brave": "start brave",
    "brave browser": "start brave",
    "browser": "start brave",
    "web browser": "start brave",
    "edge": "start msedge",
    "microsoft edge": "start msedge",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "settings": "start ms-settings:",
    "windows settings": "start ms-settings:",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "file manager": "explorer.exe",
    "task manager": "taskmgr.exe",
    "cmd": "start cmd",
    "command prompt": "start cmd",
    "powershell": "start powershell",
    "vscode": "code",
    "vs code": "code",
    "whatsapp": "start whatsapp:",
    "vlc": "start vlc",
    "youtube": "https://www.youtube.com/",
    "google": "https://www.google.com/",
    "github": "https://www.github.com/",
    "gmail": "https://mail.google.com/",
}


def launch_common_app(app_name: str) -> str:
    """Launch a known desktop app or open its web URL directly in Brave Browser."""
    cmd = COMMON_APPS[app_name]
    if cmd.startswith(("http://", "https://")):
        from config import open_url_in_brave
        open_url_in_brave(cmd)
        return f"I have opened {app_name.title()} in Brave Browser."
    if cmd == "start brave":
        from config import get_brave_executable
        import subprocess
        brave_exe = get_brave_executable()
        if brave_exe:
            subprocess.Popen([brave_exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "I have opened Brave Browser."
    run_command(cmd)
    return f"I have opened {app_name.title()}."


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("Reserved1", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


def normalize_phonetics(text: str) -> str:
    """Preprocess text to normalize emojis, common phonetic transcriptions, and spelling errors."""
    from config import normalize_emojis

    cleaned = normalize_emojis(text, strip_all=True, map_commands=True)
    text_lower = cleaned.lower().strip().rstrip(".?!")

    # Collapse elongated greeting/conversational words ('hii', 'hiiii' -> 'hi', 'heyyy' -> 'hey', 'hellooo' -> 'hello')
    text_lower = re.sub(r"\bh+i{2,}\b", "hi", text_lower)
    text_lower = re.sub(r"\bh+e+y{2,}\b", "hey", text_lower)
    text_lower = re.sub(r"\bh+e+l{2,}o{2,}\b", "hello", text_lower)
    text_lower = re.sub(r"\bhelo+\b", "hello", text_lower)

    # Strip spoken wake-word prefix ('Hey Baburao, open Brave' -> 'open brave') so Tier 1 handles voice commands in <5ms
    wake_m = re.match(
        r"^(?:(?:hey|hi|hello|ok|okay|yo)[\s,]+)?(?:baburao|babu\s*rao)(?:[\s,:;-]+)(.+)$",
        text_lower,
    )
    if wake_m:
        remainder = wake_m.group(1).strip()
        has_salutation_or_punct = bool(
            re.match(r"^(?:hey|hi|hello|ok|okay|yo)\b", text_lower)
            or re.match(r"^(?:baburao|babu\s*rao)\s*[,:;-]", text_lower)
        )
        if remainder and (
            has_salutation_or_punct
            or not re.match(
                r"^(?:is|was|are|vs|versus|and|or|has|have|uses|architecture|features|version)\b",
                remainder,
            )
        ):
            text_lower = remainder

    # Collapse Whisper mid-command pause commas after launch/send verbs ('open, hard, up' -> 'open hard up')
    # without stripping discourse commas after 'no'/'actually'/'wait'
    if re.match(r"^(?:open|launch|start|send)\b", text_lower):
        text_lower = re.sub(r"\s*,\s*", " ", text_lower).strip()
    text_lower = re.sub(r"\s+", " ", text_lower).strip()

    # Exact phrase-level phonetic repairs for Indian English ASR transcriptions
    phrase_repairs = [
        ("what do i low", "what do i love"),
        ("i liu yin bune", "i live in pune"),
        ("i liu in pune", "i live in pune"),
        ("level dllm", "enable llm"),
        ("youtube, jimin", "use gemini"),
        ("use jimin", "use gemini"),
        ("loss off newton", "laws of newton"),
        ("loss of newton", "laws of newton"),
        ("what times are currently open", "what tabs are currently open"),
        ("open orbs up", "open whatsapp"),
        ("open world 6", "open whatsapp"),
        ("open world's app", "open whatsapp"),
        ("open what's up", "open whatsapp"),
        ("open what's app", "open whatsapp"),
        ("open whats app", "open whatsapp"),
        ("open art sub", "open whatsapp"),
        ("open hard up", "open whatsapp"),
        ("open offset", "open whatsapp"),
        ("onwards up", "on whatsapp"),
        ("on what's app", "on whatsapp"),
        ("on whats app", "on whatsapp"),
    ]
    for src, dst in phrase_repairs:
        if text_lower == src or src in text_lower:
            text_lower = text_lower.replace(src, dst)

    if text_lower in ("what's app", "whats app"):
        text_lower = "open whatsapp"

    # Messaging ASR repair: 'send high to X' / 'send hai ...' -> 'send hi ...'
    text_lower = re.sub(r"\bsend\s+(?:a\s+)?(?:message\s+)?(?:high|hai)\b", "send hi", text_lower)
    text_lower = re.sub(r"\bsaying\s+(?:high|hai)\b", "saying hi", text_lower)

    cyrillic_brave = ["олпан брю", "опан брео", "брео", "брю", "опан бре брауза"]
    for cyr in cyrillic_brave:
        if cyr in text_lower:
            text_lower = text_lower.replace(cyr, "open brave")

    if "first song appeared" in text_lower or "first song" in text_lower or "first video" in text_lower:
        if not text_lower.startswith(("click ", "hover ", "move cursor")):
            text_lower = "click first song"
    elif "the video now" in text_lower or "video now" in text_lower:
        text_lower = "click first song"
    elif text_lower.startswith("on "):
        text_lower = "click " + text_lower[3:]
    elif text_lower.startswith("link on "):
        text_lower = "click " + text_lower[8:]
    elif text_lower.startswith("e on "):
        text_lower = "click " + text_lower[5:]
    elif text_lower.startswith("we on "):
        text_lower = "click " + text_lower[6:]

    move_phonetics = [
        "mu da karsar to", "mu da cursor to", "mo da cursor to", "mo da karsar to",
        "move the cursor to", "move the mouse to", "mu da karsar", "mu da cursor",
        "mu, da, kursar", "moo da cursor", "move da cursor", "mo da cursor", "mo da karsar",
    ]
    for ph in move_phonetics:
        if ph in text_lower:
            text_lower = text_lower.replace(ph, "move cursor to")

    text_lower = text_lower.replace("move cursor to to", "move cursor to")

    open_phonetics = ["opon", "opan", "олпан", "опън", "copan", "clopon"]
    for ph in open_phonetics:
        text_lower = re.sub(rf"\b{ph}\b", "open", text_lower)

    press_phonetics = ["preske on", "press on", "link on", "preske", "presk", "pres", "prez"]
    for ph in press_phonetics:
        text_lower = re.sub(rf"\b{ph}\b", "click", text_lower)

    brave_phonetics = ["breu", "brauw", "brausa", "брауза", "бреу", "braille", "breo", "brauv"]
    for ph in brave_phonetics:
        text_lower = re.sub(rf"\b{ph}\b", "brave", text_lower)

    youtube_phonetics = ["co-1, u2", "u-du", "u 2", "u2", "you do", "u du", "you too", "youdube", "u dub"]
    for ph in youtube_phonetics:
        if ph in text_lower:
            text_lower = text_lower.replace(ph, "youtube")

    marathi_commands = [
        ("आवाज वाढवा", "volume up"),
        ("व्हॉल्यूम वाढवा", "volume up"),
        ("आवाज कमी करा", "volume down"),
        ("व्हॉल्यूम कमी करा", "volume down"),
        ("आवाज बंद करा", "mute"),
        ("म्युट करा", "mute"),
        ("स्क्रीन ब्राइटनेस वाढवा", "brightness up"),
        ("स्क्रीन ब्राइटनेस कमी करा", "brightness down"),
        ("स्क्रीनशॉट घ्या", "take screenshot"),
        ("फोटो काढा", "take screenshot"),
        ("वेळ काय झाली आहे", "what time is it"),
        ("किती वाजले", "what time is it"),
        ("आजची तारीख", "what date is today"),
        ("तारीख काय आहे", "what date is today"),
    ]
    for mr_cmd, en_cmd in marathi_commands:
        if mr_cmd in text_lower:
            text_lower = text_lower.replace(mr_cmd, en_cmd)

    return text_lower


def get_local_battery_percentage() -> str:
    """Query Windows power API using ctypes to retrieve battery charge percent."""
    status = SYSTEM_POWER_STATUS()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.pointer(status)):
        if status.BatteryLifePercent != 255:
            plugged_in = status.ACLineStatus == 1
            status_text = "plugged in" if plugged_in else "discharging"
            return f"Your battery is at {status.BatteryLifePercent}% and is currently {status_text}."
        return "Unable to determine battery charge level."
    return "Failed to query system battery status."


def resolve_timezone_time(location: str) -> str | None:
    """Resolve and format target timezone time for the given location using zoneinfo."""
    from zoneinfo import ZoneInfo
    tz_mapping = {
        "america": "America/New_York", "us": "America/New_York", "usa": "America/New_York",
        "new york": "America/New_York", "ny": "America/New_York", "london": "Europe/London",
        "uk": "Europe/London", "england": "Europe/London", "tokyo": "Asia/Tokyo",
        "japan": "Asia/Tokyo", "india": "Asia/Kolkata", "ist": "Asia/Kolkata",
        "delhi": "Asia/Kolkata", "california": "America/Los_Angeles", "la": "America/Los_Angeles",
        "los angeles": "America/Los_Angeles", "pacific": "America/Los_Angeles",
        "paris": "Europe/Paris", "france": "Europe/Paris", "sydney": "Australia/Sydney",
        "australia": "Australia/Sydney",
    }
    clean_loc = location.lower().strip().rstrip("?.!")
    target_tz = None
    matched_name = clean_loc
    for key, val in tz_mapping.items():
        if key in clean_loc:
            target_tz = val
            matched_name = key
            break

    if target_tz:
        try:
            now_tz = datetime.datetime.now(ZoneInfo(target_tz))
            formatted = now_tz.strftime("%I:%M %p")
            return f"The current time in {matched_name.title()} is {formatted}."
        except Exception as tz_err:
            return f"Error retrieving timezone for {matched_name}: {tz_err}"
    return None


def toggle_system_radio(kind: str, state: str) -> str:
    """Toggle Wi-Fi or Bluetooth using tools/ToggleRadio.ps1, or open Windows settings."""
    script_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "ToggleRadio.ps1")
    ps_state = "On" if state.lower() in ("on", "enable", "enabled", "start") else "Off"
    ps_kind = "WiFi" if "wi" in kind.lower() else "Bluetooth"
    if os.path.exists(script_path):
        cmd = f'& "{script_path}" -Status {ps_state} -Kind {ps_kind}'
        out = run_command(cmd)
        if "error" not in out.lower():
            return f"I have turned {kind.lower()} {ps_state.lower()}."
    # Fallback to opening the relevant Windows quick settings page
    uri = "ms-settings:network-wifi" if ps_kind == "WiFi" else "ms-settings:bluetooth"
    run_command(f"start {uri}")
    return f"Opened {ps_kind} settings to turn {ps_state.lower()}."


_LAST_CONTROL_CONTEXT: dict[str, str | None] = {"target": None}


def set_last_control_target(target: str):
    """Remember the most recently adjusted hardware control ('volume', 'brightness', 'wifi', 'bluetooth')."""
    _LAST_CONTROL_CONTEXT["target"] = target


def get_last_control_target() -> str | None:
    return _LAST_CONTROL_CONTEXT["target"]


NON_APP_OPEN_PHRASES = (
    "chat", "message", "messages", "dm", "conversation", "folder", "directory",
    "file", "document", "tab", "link", "page", "website", "url", " of ", " with ", " for ", " from ",
    "draft", "compose", " to ",
)


def is_non_app_open_target(app_phrase: str) -> bool:
    """Return True if the target after 'open/launch/start' refers to a chat, file, folder, or descriptive phrase."""
    low = f" {app_phrase.lower().strip()} "
    if app_phrase.lower().strip() in COMMON_APPS:
        return False
    return any(tok in low for tok in NON_APP_OPEN_PHRASES)


def is_compound_command(text_lower: str) -> bool:
    """Return True if input chains multiple sequential actions (e.g. 'open whatsapp and send hi to uday')."""
    return bool(
        re.search(
            r"\b(?:and|then)\s+(?:send|message|msg|text|call|type|write|draft|compose|create|make|search|play|click|press|close|scroll|wait|take|open|launch|set|turn|reply|ask)\b",
            text_lower,
        )
        or ";" in text_lower
    )


def resolve_volume_brightness_intent(text_lower: str) -> str | None:
    """Alias for volume and brightness control intent resolution."""
    return resolve_system_intent(text_lower, text_lower)


def resolve_world_time_intent(text_lower: str) -> str | None:
    """Alias for time and date intent resolution."""
    return resolve_system_intent(text_lower, text_lower)


def _extract_local_source_for_pdf(raw_text: str) -> str | None:
    """Extract an existing or explicitly path-qualified image/text file from a PDF conversion request."""
    from tools.vision import extract_image_path_from_text

    img_p = extract_image_path_from_text(raw_text)
    if img_p:
        return img_p

    doc_ext = r"(?:txt|md|markdown|py|json|csv|log|html?|xml|ya?ml|ini|cfg)"
    q_m = re.findall(rf"['\"]([^'\"]+?\.{doc_ext})['\"]", raw_text, re.IGNORECASE)
    for cand in q_m:
        return os.path.normpath(cand.strip())

    win_m = re.search(rf"([a-zA-Z]:[\\/][^\r\n\"'<>|]+?\.{doc_ext})(?=$|\s|[,;\)])", raw_text, re.IGNORECASE)
    if win_m:
        return os.path.normpath(win_m.group(1).strip())

    rel_m = re.search(rf"\b([a-zA-Z0-9_\-./\\]+\.{doc_ext})\b", raw_text, re.IGNORECASE)
    if rel_m and os.path.exists(rel_m.group(1)):
        return os.path.normpath(rel_m.group(1))
    return None


def _resolve_pdf_intent(text_lower: str, user_text: str) -> str | None:
    """Handle direct offline PDF conversions (file/image -> PDF, inline text -> PDF, or context turn -> PDF)."""
    if "pdf" not in text_lower:
        return None
    if not re.search(r"\b(?:convert|save|export|turn|make|create|generate|write|print)\b", text_lower):
        return None

    from tools.pdf_generator import generate_pdf

    # Optional explicit output .pdf destination (e.g. "save as C:\...\out.pdf" or "to report.pdf")
    out_path = ""
    out_m = re.search(
        r"\b(?:save\s+(?:it\s+)?(?:to|as|at|in)|output\s+(?:to|as))\s+['\"]?([a-zA-Z]:[\\/][^'\"]+?\.pdf|[a-zA-Z0-9_\-./\\ ]+?\.pdf)['\"]?",
        user_text,
        re.IGNORECASE,
    )
    if out_m:
        out_path = out_m.group(1).strip()

    # 1. Local image or text/code file -> PDF
    src_file = _extract_local_source_for_pdf(user_text)
    if src_file:
        return generate_pdf(source_file=src_file, output_path=out_path)

    # 2. Inline text after colon or inside quotes (e.g., "convert this text to pdf: Hello world" or 'convert "Hello" to pdf')
    colon_m = re.match(
        r"^.*?\b(?:to|as|into|with\s+text)\s+a?\s*pdf\s*:\s*(.+)$|^.*?\bpdf\b[^:\n]*:\s*(.+)$",
        user_text.strip(),
        re.IGNORECASE | re.DOTALL,
    )
    if colon_m:
        inline_body = (colon_m.group(1) or colon_m.group(2) or "").strip()
        if inline_body:
            return generate_pdf(content=inline_body, title="Generated Document", output_path=out_path)

    quoted_m = re.match(
        r"^(?:please\s+)?(?:convert|save|export|turn|make|create|generate)\s+(?:the\s+text\s+)?[\"'](.+?)[\"']\s+(?:to|into|as)\s+(?:a\s+)?pdf\b",
        user_text.strip(),
        re.IGNORECASE | re.DOTALL,
    )
    if quoted_m:
        return generate_pdf(content=quoted_m.group(1).strip(), title="Generated Document", output_path=out_path)

    # 3. Open-ended topic authoring ("generate a summary pdf on Tesla", "create a pdf about AI") -> defer to Tier 4 LLM + generate_pdf tool
    if re.search(r"\bpdf\s+(?:on|about|regarding|for|explaining)\s+(?!this\b|that\b|it\b|my\s+text\b|the\s+above\b)", text_lower) or re.search(
        r"\b(?:summary|report|essay|notes?|guide|article)\s+(?:on|about)\s+.+\bpdf\b", text_lower
    ):
        return None

    # 4. Contextual conversion ("convert this text to pdf", "save that as pdf", "convert it to pdf", "save last answer as pdf")
    is_ctx_pdf = bool(
        re.search(
            r"\b(?:this|that|it|above|previous|last|recent|my\s+text|my\s+input|my\s+message|your\s+answer|your\s+response|your\s+output|conversation|chat)\b",
            text_lower,
        )
        or text_lower in ("convert to pdf", "export to pdf", "save as pdf", "make pdf", "generate pdf")
    )
    if not is_ctx_pdf:
        return None

    from local_router import get_recent_conversation_turns, is_gibberish_input
    from tools.vision import extract_image_path_from_text

    turns = get_recent_conversation_turns(limit=6)
    if not turns:
        return "Error: No previous text or file found in session context to convert. Paste your text or write 'convert this text to pdf: <your text>'."

    if any(k in text_lower for k in ("conversation", "chat history", "our chat")):
        lines = [f"You: {uq}\n\nBaburao: {ua}" for uq, ua in turns]
        return generate_pdf(content="\n\n---\n\n".join(lines), title="Baburao Conversation Transcript", output_path=out_path)

    last_q, last_a = turns[-1]

    # Check if user is referring to a recently shared image
    wants_image = bool(re.search(r"\b(?:image|logo|picture|photo|diagram)\b", text_lower))
    last_q_img = extract_image_path_from_text(last_q)
    if wants_image or (last_q_img and re.search(r"\b(?:convert|turn|save)\s+it\b", text_lower)):
        for pq, pa in reversed(turns):
            cand_img = extract_image_path_from_text(pq) or extract_image_path_from_text(pa)
            if cand_img and os.path.exists(cand_img):
                return generate_pdf(source_file=cand_img, output_path=out_path)

    wants_agent_reply = any(
        k in text_lower
        for k in ("your answer", "your response", "your output", "last answer", "last response", "previous response", "that answer", "that explanation", "that list")
    )
    wants_user_input = any(k in text_lower for k in ("my text", "my input", "my message"))

    unrecognized_markers = (
        "raw or unformatted text",
        "don't recognize that",
        "stray keyboard",
        "here's what i can do",
        "here’s what i can do",
    )
    last_q_is_raw_paste = (
        is_gibberish_input(last_q)
        or any(m in last_a.lower() for m in unrecognized_markers)
        or (
            len(last_q) >= 80
            and not re.match(r"^(?:what|who|where|when|why|how|can|could|should|is|are|do|does|explain|tell|write|draft)\b", last_q.lower())
        )
    )

    if wants_user_input or (not wants_agent_reply and last_q_is_raw_paste):
        return generate_pdf(content=last_q, title="Converted Text", output_path=out_path)

    doc_title = re.sub(r"^[#\s*]+", "", last_q).strip().title()[:64] or "Baburao Notes"
    return generate_pdf(content=last_a, title=doc_title, output_path=out_path)


_NEGATED_COMMAND_RE = re.compile(
    r"^(?:(?:no(?:\s*,\s*no)?|nope|nah|wait|please|hey|baburao)[\s,]+)*"
    r"(?:don'?t|do\s+not|never|avoid|please\s+don'?t|please\s+do\s+not)\b"
)

_DISCOURSE_CORRECTION_RE = re.compile(
    r"^(?:(?:no(?:\s*,\s*no)?|nope|nah|actually|wait|sorry|instead)\s*,\s+|(?:actually|instead)\s+)"
    r"(?=(?:play|open|launch|start|set|change|turn|switch|enable|disable|increase|decrease|raise|lower|"
    r"mute|unmute|search|take|capture|show|list|close|scroll|click|hover|move|send|draft|write)\s+\S+)"
)


def is_negated_command(text_lower: str) -> bool:
    """Return True when the user explicitly negates/prohibits an action ('don't open Brave', 'no, don't play')."""
    s = (text_lower or "").strip().lower()
    if not s:
        return False
    if _NEGATED_COMMAND_RE.match(s):
        return True
    # Catch mid-clause negation immediately before an action verb ('please do not mute', 'I said don't close')
    if re.search(
        r"\b(?:don'?t|do\s+not|never)\s+(?:open|launch|start|play|click|close|delete|mute|unmute|send|draft|turn|switch|set|increase|decrease|scroll|take|capture)\b",
        s,
    ):
        return True
    return False


def strip_discourse_correction(text_lower: str) -> str:
    """Strip ONLY a clause-initial discourse correction ('No, play ...') before a positive imperative verb.

    Never removes negation ('No, don't play'), quantifiers ('No sound', 'No wifi'), or mid-sentence 'no'.
    """
    s = (text_lower or "").strip()
    if not s or is_negated_command(s):
        return s
    return _DISCOURSE_CORRECTION_RE.sub("", s, count=1).strip()


def resolve_system_intent(text_lower: str, user_text: str) -> str | None:
    """Check for system control intents (time, volume, brightness, battery, radios, clicks, media, apps)."""
    # 0. Negation safety guard: never execute affirmative OS actions when negated ('don't open Brave', 'no, don't play')
    if is_negated_command(text_lower):
        return None
    text_lower = strip_discourse_correction(text_lower)

    # 1. Battery queries
    if any(q in text_lower for q in ("battery percentage", "battery level", "battery status", "charge percentage", "how much battery", "check battery")):
        return get_local_battery_percentage()

    # 1b. Live display / monitor queries (answered from real Win32 hardware state, never cached guesses)
    if (
        re.search(r"\b(?:how many|number of|count|list|show|which)\b.*\b(?:displays?|monitors?|screens)\b", text_lower)
        or re.search(r"\b(?:displays?|monitors?|screens)\b.*\b(?:connected|attached|plugged|detected|resolution|info|details)\b", text_lower)
        or text_lower in ("display info", "monitor info", "displays", "monitors")
    ):
        from tools.system_info import get_display_info
        return get_display_info()

    # 1c. Live CPU / RAM / disk / storage usage (real measured values, never LLM-generated)
    if (
        re.search(
            r"\b(?:cpu|processor|ram|memory|disk|storage)\b.*\b(?:usage|used|use|free|status|load|space|left|utili[sz]ation|percentage|percent|level|remaining|capacity)\b",
            text_lower,
        )
        or re.search(r"\b(?:what\s+is|check|show|how\s+much)\s+(?:my\s+|the\s+|current\s+)?(?:ram|memory|storage|disk|cpu)\b", text_lower)
        or re.search(r"\b(?:system|pc|laptop|computer)\s+(?:info|status|stats|diagnostics|health)\b", text_lower)
    ):
        from tools.system_info import get_system_info
        return get_system_info()

    # 1d. Live Internet Speed Test
    if re.search(r"\b(?:internet|network|wifi|wi-fi|connection|download)\s+speed\b", text_lower) or "speed test" in text_lower or "test the speed" in text_lower:
        from tools.system_info import test_internet_speed
        return test_internet_speed()

    # 2. Time & Date queries
    is_time_query = any(q in text_lower for q in ("what time is it", "current time", "tell the time", "what's the time", "time in", "time of"))
    is_date_query = any(q in text_lower for q in ("what date is today", "current date", "today's date", "what is the date"))
    is_general_time = text_lower in ("time", "date") or text_lower == "what is today"

    if is_time_query or is_date_query or is_general_time:
        tz_match = re.search(r"\b(?:time|clock)\s+(?:in|of|at)\s+([a-zA-Z\s]+)", text_lower)
        if tz_match:
            loc = tz_match.group(1).strip()
            tz_res = resolve_timezone_time(loc)
            if tz_res:
                return tz_res

        now_local = datetime.datetime.now()
        if is_date_query:
            return f"Today's date is {now_local.strftime('%A, %B %d, %Y')}."
        return f"The current local time is {now_local.strftime('%I:%M %p')} on {now_local.strftime('%A, %B %d, %Y')}."

    # 3. Volume & Brightness controls (including pronoun/omitted-subject follow-ups like "set it to 100" or "set to 100")
    pronoun_level = re.match(r"^(?:set|change|put|make)\s+(?:(?:it|that|this)\s+)?(?:to|at)\s*(\d+)%?$", text_lower)
    if pronoun_level and _LAST_CONTROL_CONTEXT["target"] in ("volume", "brightness"):
        lvl = max(0, min(100, int(pronoun_level.group(1))))
        if _LAST_CONTROL_CONTEXT["target"] == "brightness":
            return set_brightness(lvl)
        return set_volume(lvl)

    if re.match(r"^(?:increase|raise|turn\s+up)\s+(?:it|that)$", text_lower) and _LAST_CONTROL_CONTEXT["target"] in ("volume", "brightness"):
        text_lower = f"increase {_LAST_CONTROL_CONTEXT['target']}"
    elif re.match(r"^(?:decrease|reduce|lower|turn\s+down)\s+(?:it|that)$", text_lower) and _LAST_CONTROL_CONTEXT["target"] in ("volume", "brightness"):
        text_lower = f"decrease {_LAST_CONTROL_CONTEXT['target']}"

    pronoun_radio = re.match(r"^(?:turn\s+)?(?:it|that)\s+(on|off)$", text_lower)
    if pronoun_radio and _LAST_CONTROL_CONTEXT["target"] in ("wifi", "wi-fi", "bluetooth"):
        return toggle_system_radio(_LAST_CONTROL_CONTEXT["target"], pronoun_radio.group(1))

    if any(k in text_lower for k in ("increase volume", "volume up", "turn up volume", "raise volume", "higher volume", "make it louder")):
        set_last_control_target("volume")
        curr = get_volume()
        try:
            curr_val = int(re.search(r"\d+", curr).group())
            return set_volume(min(100, curr_val + 10))
        except Exception:
            return set_volume(70)

    if any(k in text_lower for k in ("decrease volume", "volume down", "turn down volume", "reduce volume", "lower volume", "lower the volume")):
        set_last_control_target("volume")
        curr = get_volume()
        try:
            curr_val = int(re.search(r"\d+", curr).group())
            return set_volume(max(0, curr_val - 10))
        except Exception:
            return set_volume(30)

    if any(k in text_lower for k in ("increase brightness", "brightness up", "turn up brightness", "raise brightness", "make screen brighter")):
        set_last_control_target("brightness")
        curr = get_brightness()
        try:
            curr_val = int(re.search(r"\d+", curr).group())
            return set_brightness(min(100, curr_val + 10))
        except Exception:
            return set_brightness(70)

    if any(k in text_lower for k in ("decrease brightness", "brightness down", "reduce brightness", "lower brightness", "make screen darker")):
        set_last_control_target("brightness")
        curr = get_brightness()
        try:
            curr_val = int(re.search(r"\d+", curr).group())
            return set_brightness(max(0, curr_val - 10))
        except Exception:
            return set_brightness(30)

    if text_lower == "unmute" or "unmute " in text_lower:
        set_last_control_target("volume")
        return set_volume(50)

    if "mute" in text_lower or "silence" in text_lower:
        set_last_control_target("volume")
        return set_volume(0)

    vol_match = re.search(r"(?:set|change)?\s*(?:master\s+)?(?:volume|sound)\s+(?:level\s+)?(?:to\s+)?(\d+)%?", text_lower)
    if vol_match:
        set_last_control_target("volume")
        return set_volume(int(vol_match.group(1)))

    bright_match = re.search(r"(?:set|change)?\s*(?:screen\s+|display\s+)?brightness\s+(?:level\s+)?(?:to\s+)?(\d+)%?", text_lower)
    if bright_match:
        set_last_control_target("brightness")
        return set_brightness(int(bright_match.group(1)))

    # 4. Wi-Fi, Bluetooth & System Feature Toggles
    radio_match = re.search(
        r"\b(?:(turn\s+on|turn\s+off|enable|disable|switch\s+on|switch\s+off)\s+(wifi|wi-fi|bluetooth|night\s+light|eye\s+protection|battery\s+saver|power\s+saver|airplane\s+mode)|(wifi|wi-fi|bluetooth|night\s+light|eye\s+protection|battery\s+saver|power\s+saver|airplane\s+mode)\s+(on|off))\b",
        text_lower,
    )
    if radio_match:
        if radio_match.group(1):
            action_word, feat = radio_match.group(1), radio_match.group(2)
            state = "on" if any(x in action_word for x in ("on", "enable")) else "off"
        else:
            feat, state = radio_match.group(3), radio_match.group(4)

        if feat in ("wifi", "wi-fi", "bluetooth"):
            set_last_control_target(feat)
            return toggle_system_radio(feat, state)
        elif feat in ("night light", "eye protection"):
            run_command("start ms-settings:nightlight")
            return f"Opened Night Light settings to turn {feat} {state}."
        elif feat in ("battery saver", "power saver"):
            run_command("start ms-settings:batterysaver")
            return f"Opened Battery Saver settings to turn {feat} {state}."
        elif "airplane" in feat:
            run_command("start ms-settings:network-airplanemode")
            return f"Opened Airplane Mode settings to turn {feat} {state}."

    # 5. Window Close & List Windows
    if any(q in text_lower for q in ("close window", "close active window", "close this window")):
        from tools.editor import gui_press_keys
        gui_press_keys(["alt", "f4"])
        return "I have closed the active window."

    if any(
        q in text_lower
        for q in (
            "list open windows", "show windows", "show open windows", "active windows",
            "running applications", "what tabs are currently open", "what windows are currently open",
            "what is currently open", "which windows are open",
        )
    ):
        return list_open_windows()

    if re.search(r"\b(?:list|show|what|which)\b.*\b(?:installed\s+apps?|installed\s+applications?|all\s+apps?|all\s+applications?|apps?\s+(?:in|on)\s+my\s+(?:laptop|pc|computer)|applications?\s+(?:in|on)\s+my\s+(?:laptop|pc|computer))\b", text_lower):
        from tools.window_control import list_installed_applications
        return list_installed_applications()

    # 6a. Local Offline PDF Generation & Conversion (before image analyzer so "convert img.png to pdf" converts rather than inspects)
    pdf_res = _resolve_pdf_intent(text_lower, user_text)
    if pdf_res is not None:
        return pdf_res

    # 6b. Screenshots & Local OpenCV + Deep Learning Image / Active-Tab Vision Analysis
    if any(q in text_lower for q in ("take a screenshot", "take screenshot", "capture screen", "capture display")):
        return take_screenshot()

    from tools.vision import extract_image_path_from_text, analyze_image_file, analyze_active_tab_or_screen

    img_path = extract_image_path_from_text(user_text)
    if img_path and "pdf" not in text_lower and not re.match(r"^(?:open|launch|show)\s+", text_lower):
        return analyze_image_file(img_path)

    # Direct live screen / terminal / open-browser-tab reading (never let Tier 4 hallucinate screen text)
    if (
        text_lower in ("ocr screen", "read screen", "extract text from screen", "read my screen")
        or re.search(r"\b(?:read|tell\s+me|show\s+me|what(?:'s|\s+is))\b.*\b(?:on\s+(?:my\s+)?(?:current\s+)?screen|from\s+(?:the\s+|my\s+)?terminal|in\s+(?:the\s+|my\s+)?terminal|on\s+(?:the\s+|my\s+)?(?:edge|browser|chrome|brave|tab|it))\b", text_lower)
    ):
        from tools.vision import analyze_active_tab_or_screen, ocr_screen
        if any(k in text_lower for k in ("terminal", "current screen", "my screen", "ocr screen", "read screen", "extract text")):
            return ocr_screen()
        return analyze_active_tab_or_screen(question=user_text)

    has_visual_noun = bool(
        re.search(r"\b(?:image|picture|photo|logo|diagram|graphic|screenshot|screen|tab|terminal)\b", text_lower)
        or img_path
    )
    has_visual_verb = bool(
        re.search(
            r"\b(?:extract|feature|features|detail|details|detect|analy[sz]e|describe|inspect|ocr|read|recogni[sz]e|opencv|yolo|deep\s+learning)\b",
            text_lower,
        )
    )
    is_conceptual_vision_qa = bool(
        re.match(r"^(?:what\s+(?:is|are)|define|explain|how\s+does|how\s+do|tell\s+me\s+about)\b", text_lower)
        and not re.search(r"\b(?:this|that|the|my|opened|other|current|screen|tab|from\s+it|from\s+this)\b", text_lower)
    )
    if has_visual_noun and has_visual_verb and not is_conceptual_vision_qa and "deep learning model" not in text_lower:
        if img_path:
            return analyze_image_file(img_path)
        if re.search(r"\bdetect\s+(?:screen\s+)?objects\b", text_lower) and "image" not in text_lower and "tab" not in text_lower:
            from tools.vision import detect_screen_objects
            return detect_screen_objects()
        if text_lower in ("ocr screen", "read screen", "extract text from screen"):
            from tools.vision import ocr_screen
            return ocr_screen()

        ctx_img = None
        try:
            from local_router import get_recent_conversation_turns
            for pq, pa in reversed(get_recent_conversation_turns(limit=5)):
                ctx_img = extract_image_path_from_text(pq) or extract_image_path_from_text(pa)
                if ctx_img:
                    break
        except Exception:
            pass
        return analyze_active_tab_or_screen(question=user_text, context_image_path=ctx_img)

    # 7. Mouse Clicks, Hover / Cursor Movement, and Scrolling
    if text_lower in ("double click", "double click mouse"):
        return click_mouse(button="left", click_type="double")
    if text_lower in ("right click", "right click mouse"):
        return click_mouse(button="right", click_type="single")
    if text_lower in ("click", "left click", "click mouse", "single click"):
        return click_mouse(button="left", click_type="single")

    if "scroll down" in text_lower or text_lower == "page down":
        return scroll_mouse(-300)
    if "scroll up" in text_lower or text_lower == "page up":
        return scroll_mouse(300)

    hover_match = re.match(r"^(?:move cursor to|move mouse to|hover on|hover over)\s+(.+)$", text_lower)
    if hover_match:
        target = hover_match.group(1).strip()
        from tools.vision import move_cursor_to_text
        return move_cursor_to_text(target)

    click_match = re.match(r"^(?:click on|click the|click|tap on|tap)\s+(.+)$", text_lower)
    if click_match:
        target = click_match.group(1).strip()
        from tools.vision import click_text_on_screen
        return click_text_on_screen(target)

    # 8. YouTube Search & Direct Playback (always opened in Brave Browser)
    yt_search = re.match(
        r"^search\s+(?:for\s+)?(.+?)(?:\s+(?:on|in)\s+(?:brave(?:\s+browser)?|you\s*tube|yt))+$",
        text_lower,
    )
    if yt_search:
        from config import open_url_in_brave
        q = re.sub(
            r"(?:\s+(?:on|in)\s+(?:brave(?:\s+browser)?|you\s*tube|yt|browser))+\s*$",
            "",
            yt_search.group(1).strip(),
        ).strip()
        open_url_in_brave(f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q)}")
        return f"I have opened YouTube in Brave Browser and searched for your query: {q}."

    if text_lower in ("next song", "next video", "play next", "skip song", "change the songs"):
        from tools.editor import gui_press_keys
        gui_press_keys(["shift", "n"])
        return "I have sent the media control command: shift+n."
    if text_lower in ("previous song", "play previous song", "prev song"):
        from tools.editor import gui_press_keys
        gui_press_keys(["shift", "p"])
        return "I have sent the media control command: shift+p."
    if text_lower in ("pause song", "pause music", "stop music", "resume song", "resume music"):
        from tools.editor import gui_press_keys
        gui_press_keys(["k"])
        return "I have sent the media control command: k."

    yt_play = re.match(
        r"^(?:open\s+(?:brave|you\s*tube)\s+(?:and\s+)?play|play)\s+(.+)$",
        text_lower,
    )
    if yt_play:
        from config import play_youtube_in_brave
        raw_q = yt_play.group(1).strip()
        stripped_q = re.sub(
            r"(?:\s+(?:on|in)\s+(?:brave(?:\s+browser)?|you\s*tube|yt|browser))+\s*$",
            "",
            raw_q,
        ).strip()
        if stripped_q and stripped_q not in COMMON_APPS and stripped_q not in ("next", "previous"):
            return play_youtube_in_brave(raw_q)

    # 8b. Open specific WhatsApp chat (e.g., 'open chat of uday', 'open whatsapp chat of raj lokare')
    wa_chat_match = re.match(
        r"^(?:open|show|go\s+to)\s+(?:the\s+)?(?:whatsapp\s+)?chat\s+(?:of|with|for)\s+(.+)$",
        text_lower,
    ) or re.match(
        r"^(?:open|show)\s+(.+?)(?:'s)?\s+(?:whatsapp\s+)?chat$",
        text_lower,
    )
    if wa_chat_match:
        contact = wa_chat_match.group(1).strip()
        if contact:
            from tools.window_control import open_whatsapp_chat
            return open_whatsapp_chat(contact)

    # 8c. Send WhatsApp message directly in Tier 1 (preserving original contact/message casing/spelling)
    if "whatsapp" in text_lower or re.match(
        r"^send\s+(?:a\s+)?message\s+to\s+.+?\s+(?:saying\s+.+|hi|hai|high|hello|hey)$",
        text_lower,
    ):
        from config import normalize_emojis

        src_text = re.sub(r"[.?!,\s]+$", "", normalize_emojis(user_text, strip_all=True).strip()) or text_lower
        # Repair ASR corruptions ('onwards up' -> 'on whatsapp', 'send high' -> 'send hi') while keeping contact casing
        src_text = re.sub(r"\bonwards\s+up\b", "on whatsapp", src_text, flags=re.IGNORECASE)
        src_text = re.sub(r"\bon\s+what'?s\s+app\b", "on whatsapp", src_text, flags=re.IGNORECASE)
        src_text = re.sub(r"\b(send(?:\s+a\s+message)?)\s+(?:high|hai)\b", r"\1 hi", src_text, flags=re.IGNORECASE)
        src_text = re.sub(r"\bsaying\s+(?:high|hai)\b", "saying hi", src_text, flags=re.IGNORECASE)
        wa_contact = None
        wa_msg = None

        m_saying = re.match(
            r"^(?:open\s+whatsapp\s+(?:and\s+)?)?(?:send\s+(?:a\s+)?(?:whatsapp\s+)?(?:message|msg|text)\s+to|message|msg|text)\s+(.+?)\s+(?:on\s+whatsapp\s+)?(?:saying|that|:|-)\s+(.+)$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_open_send = re.match(
            r"^open\s+whatsapp\s+(?:and\s+)?send\s+(?:a\s+)?(?:message\s+)?(.+?)\s+to\s+(.+)$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_send_on = re.match(
            r"^send\s+(?:a\s+)?(?:message\s+)?(.+?)\s+to\s+(.+?)\s+(?:on|via|in)\s+whatsapp$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_on_wa_to = re.match(
            r"^send\s+(?:a\s+)?(?:message\s+)?(.+?)\s+(?:on|via|in)\s+whatsapp\s+to\s+(.+)$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_to_on_wa_say = re.match(
            r"^(?:open\s+whatsapp\s+(?:and\s+)?)?send\s+(?:a\s+)?(?:message\s+)?to\s+(.+?)\s+(?:on|via|in)\s+whatsapp\s+(?:that\s+|saying\s+)?(.+)$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_msg_on = re.match(
            r"^(?:open\s+whatsapp\s+(?:and\s+)?)?(?:message|msg|whatsapp)\s+(.+?)\s+on\s+whatsapp\s+(.+)$",
            src_text,
            flags=re.IGNORECASE,
        )
        m_send_msg_greet = re.match(
            r"^send\s+(?:a\s+)?message\s+to\s+(.+?)\s+(?:saying\s+(.+)|(hi|hai|high|hello|hey))$",
            src_text,
            flags=re.IGNORECASE,
        )

        if m_saying:
            wa_contact, wa_msg = m_saying.group(1).strip(), m_saying.group(2).strip()
        elif m_open_send:
            wa_msg, wa_contact = m_open_send.group(1).strip(), m_open_send.group(2).strip()
        elif m_send_on:
            wa_msg, wa_contact = m_send_on.group(1).strip(), m_send_on.group(2).strip()
        elif m_on_wa_to:
            wa_msg, wa_contact = m_on_wa_to.group(1).strip(), m_on_wa_to.group(2).strip()
        elif m_to_on_wa_say:
            wa_contact, wa_msg = m_to_on_wa_say.group(1).strip(), m_to_on_wa_say.group(2).strip()
        elif m_msg_on:
            wa_contact, wa_msg = m_msg_on.group(1).strip(), m_msg_on.group(2).strip()
        elif m_send_msg_greet and not any(k in text_lower for k in ("mail", "email", "e-mail")):
            wa_contact = m_send_msg_greet.group(1).strip()
            wa_msg = (m_send_msg_greet.group(2) or m_send_msg_greet.group(3) or "").strip()
            if wa_msg.lower() in ("hai", "high"):
                wa_msg = "hi"

        if wa_contact and wa_msg:
            from tools.window_control import send_whatsapp_message
            return send_whatsapp_message(wa_contact, wa_msg)

    # 8d. LLM-drafted email ready-to-send or send via connected Mail app
    if text_lower in ("send this mail", "send this email", "send the mail", "send the email", "send drafted mail", "send draft"):
        from tools.window_control import send_open_mail_draft
        return send_open_mail_draft()

    if any(k in text_lower for k in ("mail", "email", "e-mail", "mai", "outlook", "gmail")):
        from config import normalize_emojis

        src_text = normalize_emojis(user_text, strip_all=True).strip() or text_lower
        src_clean = re.sub(
            r"\s+(?:using|via)\s+(?:the\s+)?(?:connected\s+)?(?:mail|outlook|gmail)(?:\s+connected)?$",
            "",
            src_text,
            flags=re.IGNORECASE,
        ).strip()

        action_verb = r"(?:draft\s+and\s+send|write\s+and\s+send|compose\s+and\s+send|write|draft|compose|create|send)"
        m_topic = re.match(
            rf"^(?:open\s+(?:mail|mai|outlook|gmail)\s+(?:and\s+)?)?{action_verb}\s+(?:an?\s+)?(?:e?-?mail|mai)\s+to\s+(.+?)\s+(?:about|regarding|on|for|saying|with\s+(?:the\s+)?topic(?:\s+is)?|(?:the\s+)?topic\s+is|topic\s*:?)\s+(.+)$",
            src_clean,
            flags=re.IGNORECASE,
        )
        m_simple = re.match(
            rf"^(?:open\s+(?:mail|mai|outlook|gmail)\s+(?:and\s+)?)?{action_verb}\s+(?:an?\s+)?(?:e?-?mail|mai)\s+to\s+([^\s]+@[^\s]+)(?:\s+(.+))?$",
            src_clean,
            flags=re.IGNORECASE,
        )
        email_recipient = None
        email_topic = None
        if m_topic:
            email_recipient = m_topic.group(1).strip().rstrip(",.")
            email_topic = m_topic.group(2).strip()
        elif m_simple:
            email_recipient = m_simple.group(1).strip().rstrip(",.")
            email_topic = (m_simple.group(2) or "General note").strip()

        if email_recipient and email_topic:
            from tools.window_control import compose_and_open_email_draft
            send_now = bool(re.search(r"\bsend\b", src_clean.split(" to ", 1)[0], flags=re.IGNORECASE))
            return compose_and_open_email_draft(email_recipient, email_topic, send_now=send_now)

    # 9. Single-app launching (never hijack multi-step commands or chat/file/folder phrases)
    if text_lower.startswith(("open ", "launch ", "start ")) and not is_compound_command(text_lower):
        app_name = re.sub(r"^(?:open|launch|start)\s+", "", text_lower).strip()
        if app_name in COMMON_APPS:
            return launch_common_app(app_name)
        if not is_non_app_open_target(app_name):
            return start_application(app_name)

    return None
