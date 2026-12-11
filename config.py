import os
import re
import time
import datetime
from pathlib import Path

# Active primary & fallback models
# Groq active models verified on account: qwen/qwen3.8-27b, openai/gpt-oss-120b, openai/gpt-oss-20b
MODEL = "qwen/qwen3.8-27b"
GROQ_FALLBACK_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
GEMINI_FALLBACK_MODELS = [
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b-instruct-q4_K_M")

MAX_TOKENS = 512
WAKE_WORD = "baburao"

# Fast Local-First Voice Engine Configuration (overridable via environment variables)
VOICE_SAMPLE_RATE = 16000
VOICE_WHISPER_MODEL = os.environ.get("BABURAO_WHISPER_MODEL", "base")
VOICE_WHISPER_CPU_THREADS = int(
    os.environ.get("BABURAO_WHISPER_THREADS", str(min(6, max(4, (os.cpu_count() or 4) // 2))))
)
VOICE_PIPER_INTRA_THREADS = int(os.environ.get("BABURAO_PIPER_THREADS", "6"))
VOICE_PIPER_LENGTH_SCALE = float(os.environ.get("BABURAO_TTS_SPEED", "0.92"))
VOICE_VAD_THRESHOLD = float(os.environ.get("BABURAO_VAD_THRESHOLD", "0.52"))
VOICE_SILENCE_MS = int(os.environ.get("BABURAO_SILENCE_MS", "850"))
VOICE_PRE_ROLL_MS = int(os.environ.get("BABURAO_PRE_ROLL_MS", "256"))
VOICE_GROQ_ASR_MODEL = os.environ.get("BABURAO_GROQ_ASR_MODEL", "whisper-large-v3-turbo")
VOICE_GROQ_ASR_TIMEOUT = min(15.0, float(os.environ.get("BABURAO_GROQ_ASR_TIMEOUT", "12.0")))


_ENV_CACHE: tuple[int | None, dict[str, str]] = (None, {})


def _read_env_dict() -> dict[str, str]:
    """Parse key=value pairs from workspace .env file (cached by file mtime to avoid per-turn disk reads)."""
    global _ENV_CACHE
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return {}
    try:
        mtime_ns = env_file.stat().st_mtime_ns
    except Exception:
        mtime_ns = None
    if mtime_ns is not None and _ENV_CACHE[0] == mtime_ns:
        return dict(_ENV_CACHE[1])

    values: dict[str, str] = {}
    content = env_file.read_text(encoding="utf-8")
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "setx" in line and "GROQ_API_KEY" in line:
            match = re.search(r'["\'](gsk_[a-zA-Z0-9_-]+)["\']', line)
            if match:
                values["GROQ_API_KEY"] = match.group(1)
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    _ENV_CACHE = (mtime_ns, values)
    return dict(values)


def get_api_key(key_name: str = "GROQ_API_KEY") -> str | None:
    """Retrieve an API key by name from .env, environment variables, or api_key.txt."""
    env_vals = _read_env_dict()
    if key_name in env_vals and env_vals[key_name]:
        return env_vals[key_name]

    api_key = os.environ.get(key_name)
    if api_key:
        return api_key

    if key_name == "GROQ_API_KEY":
        secrets_file = Path(__file__).parent / "api_key.txt"
        if secrets_file.exists():
            key = secrets_file.read_text(encoding="utf-8").strip()
            if key:
                return key
    return None


def get_google_api_key() -> str | None:
    """Retrieve GOOGLE_API_KEY / GEMINI_API_KEY if configured."""
    return get_api_key("GOOGLE_API_KEY") or get_api_key("GEMINI_API_KEY")


_OLLAMA_CACHE: tuple[float, bool] = (0.0, False)
_OLLAMA_CACHE_TTL_SEC = 30.0


def is_ollama_online(timeout_sec: float = 0.03, force_refresh: bool = False) -> bool:
    """Ultra-fast (<30ms) localhost socket check for local Ollama SLM server (cached 30s to avoid per-turn probes)."""
    global _OLLAMA_CACHE
    now = time.monotonic()
    if not force_refresh and (now - _OLLAMA_CACHE[0]) < _OLLAMA_CACHE_TTL_SEC:
        return _OLLAMA_CACHE[1]

    import socket
    from urllib.parse import urlparse
    parsed = urlparse(OLLAMA_BASE_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_sec)
    online = False
    try:
        sock.connect((host, port))
        online = True
    except Exception:
        online = False
    finally:
        sock.close()
    _OLLAMA_CACHE = (now, online)
    return online


_EMOJI_STATUS_MAP = {
    "\u2705": "[OK]",      # ✅
    "\u2714\ufe0f": "[OK]",
    "\u2714": "[OK]",      # ✔
    "\u274c": "[FAIL]",    # ❌
    "\u2716\ufe0f": "[FAIL]",
    "\u26a0\ufe0f": "[WARN]",
    "\u26a0": "[WARN]",    # ⚠
    "\u23f3": "...",       # ⏳
    "\u231b": "...",       # ⌛
    "\u2139\ufe0f": "[INFO]",
    "\u2139": "[INFO]",    # ℹ
    "\U0001f6d1": "[STOP]",
}

_EMOJI_INPUT_INTENT_MAP = {
    "\U0001f44b": "hello",          # 👋
    "\U0001f44d": "yes",            # 👍
    "\U0001f44e": "no",             # 👎
    "\U0001f507": "mute",           # 🔇
    "\U0001f50a": "volume up",      # 🔊
    "\U0001f509": "volume down",    # 🔉
    "\U0001f4f8": "take screenshot",# 📸
    "\U0001f4f7": "take screenshot",# 📷
    "\U0001f50b": "battery status", # 🔋
}

_EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F1E6-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000231A-\U0000231B"
    "\U000023E9-\U000023FA"
    "\U000025AA-\U000025AB"
    "\U000025B6\U000025C0"
    "\U000025FB-\U000025FE"
    "\U00002B05-\U00002B07"
    "\U00002B1B-\U00002B1C"
    "\U00002B50\U00002B55"
    "\U00003030\U0000303D"
    "\U00003297\U00003299"
    "\uFE0E\uFE0F\u20E3"
    "]+"
    "|(?<![\u0900-\u097F])\u200D(?![\u0900-\u097F])",
    flags=re.UNICODE,
)


def normalize_emojis(text: str, strip_all: bool = False, map_commands: bool = False) -> str:
    """Normalize or remove emojis while preserving ASCII, math symbols, and Devanagari script.

    Args:
        text: Input string to clean.
        strip_all: If True, removes all emojis (including status icons like ✅/❌).
                   If False, normalizes status icons to readable ASCII tokens like [OK]/[FAIL].
        map_commands: If True and stripping leaves empty text, maps common standalone emojis
                      (e.g. 👋 -> hello, 🔇 -> mute) to equivalent text commands.
    """
    if not text:
        return ""

    out = text
    if not strip_all:
        for em, token in _EMOJI_STATUS_MAP.items():
            if em in out:
                out = out.replace(em, f" {token} ")

    stripped = _EMOJI_STRIP_RE.sub("", out)

    if map_commands and not stripped.strip():
        mapped_parts = []
        for ch in text:
            if ch in _EMOJI_INPUT_INTENT_MAP:
                mapped_parts.append(_EMOJI_INPUT_INTENT_MAP[ch])
        if mapped_parts:
            return " ".join(mapped_parts)

    # Clean up extra horizontal spaces left by removed emojis while keeping newlines intact
    lines = []
    for line in stripped.splitlines():
        cleaned = re.sub(r"[ \t]{2,}", " ", line)
        cleaned = re.sub(r"\s+([!?,.;:])", r"\1", cleaned).strip()
        lines.append(cleaned)
    return "\n".join(lines).strip()


def get_brave_executable() -> str | None:
    """Locate the Brave Browser executable on Windows if installed."""
    import shutil

    which_brave = shutil.which("brave") or shutil.which("brave-browser")
    if which_brave and os.path.exists(which_brave):
        return which_brave

    candidates = [
        r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def open_url_in_brave(url: str) -> bool:
    """Open a URL in Brave Browser (always preferred), falling back cleanly to OS handler."""
    import subprocess
    import webbrowser

    url = (url or "").strip()
    if not url:
        return False
    if not url.startswith(("http://", "https://")) and ":" not in url and not os.path.exists(url):
        url = "https://" + url

    brave_exe = get_brave_executable()
    if brave_exe:
        try:
            subprocess.Popen(
                [brave_exe, url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception:
            pass

    try:
        subprocess.Popen(["cmd", "/c", "start", "", "brave", url], shell=False)
        return True
    except Exception:
        return bool(webbrowser.open(url))


def launch_playwright_browser(playwright_instance, headless: bool = True):
    """Launch headless/headed Playwright Chromium backed by Brave Browser when available."""
    brave_exe = get_brave_executable()
    if brave_exe:
        try:
            return playwright_instance.chromium.launch(headless=headless, executable_path=brave_exe)
        except Exception:
            pass
    return playwright_instance.chromium.launch(headless=headless)


def play_youtube_in_brave(query: str) -> str:
    """Resolve the top YouTube video for a query and open its direct /watch URL in Brave Browser."""
    import urllib.parse
    import urllib.request

    clean_q = re.sub(
        r"(?:\s+(?:on|in)\s+(?:brave(?:\s+browser)?|you\s*tube|yt|browser))+\s*$",
        "",
        (query or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not clean_q:
        clean_q = (query or "").strip()

    search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_q)}"
    try:
        req = urllib.request.Request(
            search_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            },
        )
        html = urllib.request.urlopen(req, timeout=4.0).read().decode("utf-8", "ignore")
        m = re.search(r'"videoRenderer"\s*:\s*\{\s*"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"', html)
        if not m:
            m = re.search(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"', html)
        if m:
            watch_url = f"https://www.youtube.com/watch?v={m.group(1)}"
            open_url_in_brave(watch_url)
            return f"Playing '{clean_q}' on YouTube in Brave Browser ({watch_url})."
    except Exception:
        pass

    open_url_in_brave(search_url)
    return f"Opened YouTube search in Brave Browser for: {clean_q}."


def get_timestamp() -> str:
    """Return current formatted timestamp for logging."""
    return f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"


_CANCEL_EXECUTION = False


def request_cancel():
    global _CANCEL_EXECUTION
    _CANCEL_EXECUTION = True


def reset_cancel():
    global _CANCEL_EXECUTION
    _CANCEL_EXECUTION = False


def is_cancel_requested() -> bool:
    return _CANCEL_EXECUTION
