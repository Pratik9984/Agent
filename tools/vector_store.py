import os
import threading
from collections import OrderedDict
from functools import cached_property
import chromadb

CHROMA_DIR = os.path.join(os.getcwd(), "chroma_db")

_CHROMA_LOCK = threading.RLock()
_CHROMA_CLIENTS: dict[str, object] = {}
_CHROMA_COLLECTIONS: dict[tuple[str, str], object] = {}

_EMBED_FN_LOCK = threading.Lock()
_SHARED_EMBED_FN = None

_EMBED_LOCK = threading.Lock()
_EMBED_CACHE: OrderedDict[str, list[float]] = OrderedDict()
_EMBED_CACHE_MAX = 128


def get_shared_embedding_function():
    """Return one thread-tuned ONNX MiniLM-L6-v2 embedder shared across ALL ChromaDB collections.

    Eliminates 5x duplicate ONNX model loads and 16-thread spinlock thrashing on hybrid Intel CPUs.
    """
    global _SHARED_EMBED_FN
    if _SHARED_EMBED_FN is not None:
        return _SHARED_EMBED_FN
    with _EMBED_FN_LOCK:
        if _SHARED_EMBED_FN is None:
            try:
                from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

                class _TunedONNXMiniLM(ONNXMiniLM_L6_V2):
                    @staticmethod
                    def name() -> str:
                        return "default"

                    @cached_property
                    def model(self):
                        so = self.ort.SessionOptions()
                        so.log_severity_level = 3
                        so.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        so.intra_op_num_threads = 4
                        so.inter_op_num_threads = 1
                        so.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
                        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
                        return self.ort.InferenceSession(
                            os.path.join(self.DOWNLOAD_PATH, self.EXTRACTED_FOLDER_NAME, "model.onnx"),
                            providers=["CPUExecutionProvider"],
                            sess_options=so,
                        )

                _SHARED_EMBED_FN = _TunedONNXMiniLM(preferred_providers=["CPUExecutionProvider"])
            except Exception:
                _SHARED_EMBED_FN = None
    return _SHARED_EMBED_FN


def get_chroma_client(path: str | None = None):
    """Return a thread-safe singleton ChromaDB PersistentClient per directory path."""
    target_path = os.path.abspath(path or CHROMA_DIR)
    client = _CHROMA_CLIENTS.get(target_path)
    if client is not None:
        return client
    with _CHROMA_LOCK:
        client = _CHROMA_CLIENTS.get(target_path)
        if client is None:
            os.makedirs(target_path, exist_ok=True)
            client = chromadb.PersistentClient(path=target_path)
            _CHROMA_CLIENTS[target_path] = client
    return client


def get_chroma_collection(name: str, path: str | None = None, reset_cache: bool = False):
    """Return a cached cosine-space ChromaDB collection handle backed by the shared tuned embedder."""
    target_path = os.path.abspath(path or CHROMA_DIR)
    key = (target_path, name)
    if not reset_cache:
        col = _CHROMA_COLLECTIONS.get(key)
        if col is not None:
            return col
    with _CHROMA_LOCK:
        client = get_chroma_client(target_path)
        if reset_cache or key not in _CHROMA_COLLECTIONS:
            ef = get_shared_embedding_function()
            kwargs = {"name": name, "metadata": {"hnsw:space": "cosine"}}
            if ef is not None:
                kwargs["embedding_function"] = ef
            _CHROMA_COLLECTIONS[key] = client.get_or_create_collection(**kwargs)
        return _CHROMA_COLLECTIONS[key]


def embed_query_cached(query_text: str, collection=None) -> list[float] | None:
    """Compute and LRU-cache a 384-D MiniLM query vector once using the shared tuned ONNX embedder."""
    key = (query_text or "").strip().lower()
    if not key:
        return None
    with _EMBED_LOCK:
        cached = _EMBED_CACHE.get(key)
        if cached is not None:
            _EMBED_CACHE.move_to_end(key)
            return cached
    try:
        ef = get_shared_embedding_function()
        if ef is None:
            col = collection or get_chroma_collection("learned_responses")
            ef = getattr(col, "_embedding_function", None)
        if ef is None:
            return None
        vecs = ef([query_text])
        if vecs is None or len(vecs) == 0:
            return None
        vec = vecs[0].tolist() if hasattr(vecs[0], "tolist") else list(vecs[0])
        with _EMBED_LOCK:
            _EMBED_CACHE[key] = vec
            _EMBED_CACHE.move_to_end(key)
            while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
        return vec
    except Exception:
        return None

SEMANTIC_COMMANDS = {
    "screenshot": {
        "description": "take a screenshot, capture screen, capture display, snap primary screen, save screenshot",
        "command_type": "screenshot"
    },
    "scroll_down": {
        "description": "scroll mouse down, page down, scroll display down, scroll wheel down",
        "command_type": "scroll_down"
    },
    "scroll_up": {
        "description": "scroll mouse up, page up, scroll display up, scroll wheel up",
        "command_type": "scroll_up"
    },
    "volume_get": {
        "description": "get volume level, current audio volume, retrieve system volume percentage",
        "command_type": "volume_get"
    },
    "brightness_get": {
        "description": "get brightness level, current screen brightness, retrieve display brightness percentage",
        "command_type": "brightness_get"
    },
    "list_windows": {
        "description": "list open windows, show active applications, show window titles, list running desktop frames",
        "command_type": "list_windows"
    },
    "hello": {
        "description": "hello, hi, hey, how are you",
        "command_type": "hello"
    },
    "time": {
        "description": "what time is it, current time, tell the time, what's the time",
        "command_type": "time"
    },
    "date": {
        "description": "what date is today, current date, today's date, what is the date",
        "command_type": "date"
    },
    "battery": {
        "description": "battery percentage, battery level, charge level, battery status, power percentage, percentage of the battery",
        "command_type": "battery"
    },
    "web_search": {
        "description": "search the web for python, search google for news, query google for weather, look up online, search the internet for help, google search",
        "command_type": "web_search"
    },
    "fetch_webpage_text": {
        "description": "read webpage from http, fetch webpage text, scrape website body content, read article from URL link",
        "command_type": "fetch_webpage_text"
    },
    "ocr_screen": {
        "description": "read my screen, parse screen text, ocr screen, get screen text, extract text from screen, find text on screen",
        "command_type": "ocr_screen"
    },
    "detect_objects": {
        "description": "detect screen objects, what is on my screen visually, run yolo on screen, find screen shapes, detect windows",
        "command_type": "detect_objects"
    },
    "system_info": {
        "description": "get system info, system diagnostics, cpu ram status, check disk space, check computer metrics, pc status",
        "command_type": "system_info"
    },
    "get_clipboard": {
        "description": "get clipboard text, read clipboard, what is copied on my clipboard, clipboard content",
        "command_type": "get_clipboard"
    },
    "click_mouse": {
        "description": "click mouse, single click, left click, click button, tap button, click mouse button",
        "command_type": "click_mouse"
    },
    "double_click": {
        "description": "double click, double click mouse, double tap, double click button",
        "command_type": "double_click"
    },
    "right_click": {
        "description": "right click, right click mouse, right click button, show context menu",
        "command_type": "right_click"
    }
}


def init_vector_store():
    """Initialize persistent local ChromaDB and seed command collections."""
    try:
        os.makedirs(CHROMA_DIR, exist_ok=True)
        client = get_chroma_client(CHROMA_DIR)

        # Recreate collection to guarantee vector embeddings are refreshed
        try:
            client.delete_collection(name="local_commands")
        except Exception:
            pass

        collection = get_chroma_collection("local_commands", path=CHROMA_DIR, reset_cache=True)

        # Upsert all semantic commands to keep DB synchronized
        print("Synchronizing local commands in ChromaDB...")
        ids = []
        documents = []
        metadatas = []

        for key, val in SEMANTIC_COMMANDS.items():
            ids.append(key)
            documents.append(val["description"])
            metadatas.append({"command_type": val["command_type"]})

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        print("ChromaDB synchronization complete.")
    except Exception as e:
        print(f"[ChromaDB Error] Initialization failed: {e}")


def query_semantic_command(user_query: str) -> str | None:
    """Query ChromaDB for closest semantic matches and return command type if similarity threshold is met."""
    try:
        collection = get_chroma_collection("local_commands", path=CHROMA_DIR)
        emb = embed_query_cached(user_query, collection)
        if emb is not None:
            results = collection.query(query_embeddings=[emb], n_results=1)
        else:
            results = collection.query(query_texts=[user_query], n_results=1)

        if results and results["ids"] and results["ids"][0]:
            match_id = results["ids"][0][0]
            distance = results["distances"][0][0] if results["distances"] else 1.0

            print(f"[ChromaDB Router] Query: '{user_query}' | Closest: '{match_id}' | Distance: {distance:.4f}")
            if distance < 0.65:
                return match_id
    except Exception as e:
        print(f"[ChromaDB Error] Query failed: {e}")
    return None
