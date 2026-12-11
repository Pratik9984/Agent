import os
import shutil

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
TARGETS_FILES = [
    os.path.join(BASE_DIR, "agent_history.db"),
    os.path.join(BASE_DIR, "local_brain_model.pt"),
    os.path.join(BASE_DIR, "local_brain_vocab.json"),
]
TARGETS_DIRS = [
    os.path.join(BASE_DIR, "chroma_db"),
    os.path.join(BASE_DIR, "neural", "weights"),
]

print("=== DELETING TRAINED MODELS, DATABASES, AND CHROMADB FROM DISK ===")

for filepath in TARGETS_FILES:
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
            print(f"[Cleaned] Deleted file: {filepath}")
        except Exception as e:
            print(f"[Warning] Could not remove file {filepath}: {e}")

for dirpath in TARGETS_DIRS:
    if os.path.exists(dirpath):
        try:
            shutil.rmtree(dirpath, ignore_errors=True)
            print(f"[Cleaned] Deleted directory: {dirpath}")
        except Exception as e:
            print(f"[Warning] Could not remove directory {dirpath}: {e}")

print("=== Removal Complete ===")
