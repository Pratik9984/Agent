"""
Knowledge Base Updater Utility.
Allows dynamic additions, edits, and live reloading of external JSON knowledge bases in data/ directory.
"""

import os
import json
from routers.knowledge_router import DATA_DIR, clear_knowledge_cache


def update_knowledge_entry(domain: str, key: str, value: str) -> str:
    """Add or update a knowledge key-value pair in a JSON knowledge base in data/ directory.

    Args:
        domain: The domain name (e.g., 'science', 'python', 'world_leaders', 'indian_ministers', 'pune').
        key: The query topic phrase.
        value: The answer string.
    """
    domain = domain.lower().strip().replace(".json", "")
    filename = f"{domain}.json"
    filepath = os.path.join(DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        return f"Error: Knowledge domain file '{filename}' does not exist in {DATA_DIR}."
        
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        clean_key = key.lower().strip().rstrip("?.!")
        data[clean_key] = value.strip()
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        # Invalidate in-memory cache so next query reads updated JSON
        clear_knowledge_cache(filename)
        
        print(f"[Knowledge Updater] Updated '{clean_key}' in {filename}")
        return f"Successfully updated '{clean_key}' in {filename}."
    except Exception as e:
        print(f"[Knowledge Updater Error] Failed to update {filename}: {e}")
        return f"Error updating knowledge file {filename}: {e}"


def reload_all_knowledge_bases() -> str:
    """Reload all JSON knowledge bases into memory."""
    clear_knowledge_cache()
    return "All JSON knowledge bases cleared and ready to reload on demand."
