# Workspace Rules & Architectural Constraints

This document outlines the strict architectural rules that must be followed for any changes, refactoring, or feature implementations on the Baburao Desktop Agent.

---

## 1. Hybrid Local-First Cascading Routing
All incoming user queries MUST be processed through the following cascading pipeline, from lowest latency to fallback:

1. **Tier 1 — Local Router (`local_router.py`):** Match regexes and hardcoded intents (volume, brightness, application launching, Bluetooth/Wi-Fi toggles, clicks) instantly.
2. **Tier 2 — Local PyTorch Brain (`agent.py`):** Query the local model classifier. Execute the predicted response only if:
   - **Vocabulary Check:** The query contains at least one non-stop word present in the local training vocabulary (`word_index`).
   - **High Confidence:** The classification confidence score is $\ge 0.55$.
3. **Tier 3 — Semantic Search (`tools/learning.py`):** Perform ChromaDB/SQLite lookup. Match and execute if the cosine distance is $< 0.85$.
4. **Tier 4 — Cloud Fallback (`agent.py`):** Use the active cloud provider (Gemini/Groq/Ollama) to generate responses.

---

## 2. Auto-Learning Pipeline
- Every successful text response returned by the Tier 4 Cloud Fallback MUST be intercepted and saved automatically using `learn_response(user_text, reply)`.
- This ensures the Q&A transaction is cached in SQLite and ChromaDB so that on the next retraining pass, the local PyTorch model learns the response pattern and resolves it locally (Tier 2) in future sessions.

---

## 3. API & Model Connection Safety
- **Timeouts:** All cloud model requests (PydanticAgent) must have a strict timeout limit configured in `model_settings` (maximum `15.0` seconds) to prevent infinite socket read hangs.
- **Offline-First Loading:** When initializing local Whisper and Piper models, always try `local_files_only=True` first. If local caches are missing or incomplete, the loaders must fail instantly (in under 5ms) and cache the failure state to prevent turn-by-turn connection checks.
- **Independent Pre-loading:** Background warm-loading threads must initialize Piper and Whisper in separate, decoupled `try/except` blocks.
