import os
import sqlite3
import datetime
import threading
import chromadb
from tools.database import DB_PATH
from tools.vector_store import CHROMA_DIR, get_chroma_collection, embed_query_cached

_MEM_COUNT_LOCK = threading.Lock()
_MEM_COUNT_CACHE: int | None = None
_MEM_COUNT_PATH: str | None = None


def _get_memory_count(collection) -> int:
    global _MEM_COUNT_CACHE, _MEM_COUNT_PATH
    if _MEM_COUNT_CACHE is not None and _MEM_COUNT_PATH == CHROMA_DIR:
        return _MEM_COUNT_CACHE
    with _MEM_COUNT_LOCK:
        _MEM_COUNT_CACHE = int(collection.count())
        _MEM_COUNT_PATH = CHROMA_DIR
        return _MEM_COUNT_CACHE


def _bump_memory_count():
    global _MEM_COUNT_CACHE, _MEM_COUNT_PATH
    with _MEM_COUNT_LOCK:
        if _MEM_COUNT_CACHE is not None and _MEM_COUNT_PATH == CHROMA_DIR:
            _MEM_COUNT_CACHE += 1
        else:
            _MEM_COUNT_CACHE = None

# --- SCHEMAS -------------------------------------------------------------

STORE_IN_MEMORY_SCHEMA = {
    "name": "store_in_memory",
    "description": "Store personal facts, preferences, routines, project details, or information about people in long-term vector memory.",
    "input_schema": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The exact fact or details to remember (e.g. 'John is Pratik's manager', 'Brave is my favorite browser').",
            },
            "category": {
                "type": "string",
                "enum": ["preference", "routine", "project", "person", "general"],
                "description": "The category of memory for organization.",
            }
        },
        "required": ["content"],
    },
}

QUERY_MEMORY_SCHEMA = {
    "name": "query_memory",
    "description": "Search long-term memory semantically using the vector database to retrieve details about preferences, routines, projects, or people.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The semantic query term or question to search for.",
            },
            "category": {
                "type": "string",
                "enum": ["preference", "routine", "project", "person", "general"],
                "description": "Optional category filter to restrict search scope.",
            }
        },
        "required": ["query"],
    },
}

# --- IMPLEMENTATION FUNCTIONS --------------------------------------------

def store_in_memory(content: str, category: str = "general") -> str:
    """Store personal facts, preferences, routines, project details, or information about people in long-term vector memory.

    Args:
        content: The fact or details to remember.
        category: The category of memory for organization. Defaults to 'general'.
    """
    content = content.strip()
    category = category.lower().strip()
    
    if not content:
        return "Error: Memory content cannot be empty."
        
    now = datetime.datetime.now().isoformat()
    
    # 1. Save to SQLite
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO long_term_memory (timestamp, category, content) VALUES (?, ?, ?)",
            (now, category, content)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB Error] Failed to save long-term memory: {e}")
        return f"Error storing memory in SQLite: {e}"
        
    # 2. Save/Upsert to singleton ChromaDB Vector DB
    try:
        collection = get_chroma_collection("long_term_memory", path=CHROMA_DIR)

        import uuid
        mem_id = str(uuid.uuid4())

        collection.upsert(
            ids=[mem_id],
            documents=[content],
            metadatas=[{"category": category, "timestamp": now}]
        )
        _bump_memory_count()
        print(f"[ChromaDB Memory] Successfully indexed memory: '{content}'")
    except Exception as e:
        print(f"[ChromaDB Error] Failed to index memory: {e}")
        return f"Error storing memory in vector database: {e}"
        
    return f"I have successfully stored that in my long-term memory under '{category}'."


def query_memory(query: str, category: str = None) -> str:
    """Search long-term memory semantically using singleton ChromaDB + shared cached 384-D embeddings."""
    query = query.strip()
    if not query:
        return "Error: Search query cannot be empty."

    try:
        collection = get_chroma_collection("long_term_memory", path=CHROMA_DIR)
        count = _get_memory_count(collection)
        if count == 0:
            return "No long-term memories have been stored yet."

        where_filter = None
        if category:
            where_filter = {"category": category.lower().strip()}

        n_res = min(5, count)
        emb = embed_query_cached(query, collection)
        if emb is not None:
            results = collection.query(
                query_embeddings=[emb],
                n_results=n_res,
                where=where_filter,
            )
        else:
            results = collection.query(
                query_texts=[query],
                n_results=n_res,
                where=where_filter,
            )
        
        if not results or not results["documents"] or not results["documents"][0]:
            return f"No memories found matching '{query}'."
            
        output = ["Here is what I remember:"]
        for idx, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][idx] if results["metadatas"] else {}
            cat = meta.get("category", "general")
            output.append(f"- [{cat.upper()}] {doc}")
            
        return "\n".join(output)
    except Exception as e:
        print(f"[ChromaDB Error] Query memory failed: {e}")
        return f"Error searching vector memory: {e}"
