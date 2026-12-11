"""
Baburao 2.0 — Neural Desktop Agent CLI & Voice Entrypoint.

Run:
    py main.py           # Text console mode
    py main.py --voice   # Always-listening neural voice mode + floating orb
"""

import os
import sys
import warnings
import threading
import subprocess

warnings.filterwarnings("ignore")

from agent import Agent
from voice import (
    speak,
    listen_and_transcribe,
    preload_voice_engines_parallel,
    close_voice_engines,
    set_voice_mode_active,
)
from config import get_timestamp
from tools.database import init_db, log_conversation, log_command, DB_PATH
from tools.vector_store import init_vector_store, CHROMA_DIR
from tools.proactive import start_proactive_monitor


def _spawn_background_retrain():
    """Spawn non-blocking background retraining of local brain on session exit."""
    try:
        print(f"\n{get_timestamp()} [Local Brain] Launching background auto-training on latest history...")
        subprocess.Popen(
            [sys.executable, "tools/train_brain.py"],
            cwd=os.getcwd(),
            creationflags=0x00000008,
            close_fds=True,
        )
    except Exception as e:
        print(f"{get_timestamp()} [Local Brain Warning] Failed to spawn background training: {e}")


def run_voice_loop(agent: Agent, stop_event: threading.Event | None = None):
    print("\nVoice Mode Activated! Always listening and ready.")
    print("To quit, say 'exit', 'quit', or 'stop'.\n")
    set_voice_mode_active(True)
    if stop_event is None or not stop_event.is_set():
        speak("Voice mode activated. I am listening for your commands.")

    try:
        while stop_event is None or not stop_event.is_set():
            try:
                user_text = listen_and_transcribe(agent.client, stop_event=stop_event)
            except (KeyboardInterrupt, EOFError):
                print()
                break

            if stop_event is not None and stop_event.is_set():
                break
            if not user_text:
                continue

            clean_text = user_text.lower().strip().rstrip(".")
            if clean_text in ("exit", "quit", "stop", "goodbye"):
                speak("Goodbye!")
                _spawn_background_retrain()
                break

            command = user_text.strip()
            if clean_text in ("sleep", "go to sleep", "stop listening", "thank you", "thanks", "that's it", "that is it"):
                response = "Alright! Let me know if you need anything else."
                speak(response)
                log_conversation("user", command)
                log_conversation("agent", response)
                continue

            print(f"\n{get_timestamp()} User Command: {command}")
            try:
                reply, tier_label = agent.send_with_meta(command)
                print(f"\n{get_timestamp()} Agent [{tier_label}]: {reply}")
                if stop_event is not None and stop_event.is_set():
                    break
                speak(reply)
                success = 0 if reply.startswith("Error") else 1
                log_command(command, reply, success=success)
            except Exception as e:
                err_msg = f"Error: {e}"
                print(f"\n{get_timestamp()} [Error] {err_msg}")
                speak("Sorry, I encountered an error.")
                log_conversation("agent", "Sorry, I encountered an error.")
                log_command(command, err_msg, success=0)
    finally:
        set_voice_mode_active(False)
        close_voice_engines()


def start_voice_session(agent: Agent):
    """Start voice loop in background thread and floating visualizer orb in main thread (cleanly stops thread on exit)."""
    from tools.visualizer import start_visualizer_window, vis_state
    vis_state.set_state("listening")

    stop_event = threading.Event()
    voice_thread = threading.Thread(
        target=run_voice_loop,
        args=(agent, stop_event),
        daemon=True,
        name="baburao-voice-loop",
    )
    voice_thread.start()

    print("\n[Visualizer] Launching floating assistant orb...")
    try:
        start_visualizer_window()
    except KeyboardInterrupt:
        print("\nExiting Baburao voice mode.")
    finally:
        stop_event.set()
        set_voice_mode_active(False)
        close_voice_engines()
        voice_thread.join(timeout=1.5)
        vis_state.set_state("idle")


def main():
    init_db()
    init_vector_store()

    # Self-heal: Auto-sync ChromaDB if out of sync with SQLite
    try:
        import sqlite3
        import chromadb
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT phrase FROM learned_responses")
        sqlite_phrases = {row[0] for row in cursor.fetchall()}
        sqlite_count = len(sqlite_phrases)
        conn.close()

        from tools.vector_store import get_chroma_collection
        collection = get_chroma_collection("learned_responses", path=CHROMA_DIR)
        chroma_count = collection.count()

        if chroma_count > sqlite_count:
            existing_ids = collection.get(include=[]).get("ids", [])
            orphans = [cid for cid in existing_ids if cid not in sqlite_phrases]
            if orphans:
                collection.delete(ids=orphans)
                chroma_count = collection.count()

        if sqlite_count > 0 and chroma_count < (sqlite_count * 0.5):
            print(f"[Self-Heal] ChromaDB out of sync ({chroma_count}/{sqlite_count}). Triggering background sync...")

            def bg_sync():
                from tools.generate_huge_dataset import sync_sqlite_to_chromadb
                sync_sqlite_to_chromadb()

            threading.Thread(target=bg_sync, daemon=True).start()
        else:
            print(f"[ChromaDB Cosine Health] Synced: {chroma_count}/{sqlite_count} records.")
    except Exception as sync_check_err:
        print(f"[Self-Heal Warning] ChromaDB sync check skipped: {sync_check_err}")

    # Launch ProactiveHealthFNN background companion monitor
    start_proactive_monitor()

    print("=" * 55)
    print(" Baburao 2.0 — Neural Desktop Agent")
    print(" Run with '--voice' to start in neural voice mode.")
    print(" Type '/voice' in text mode to switch to voice.")
    print(" Type 'exit' to quit.")
    print("=" * 55)

    try:
        agent = Agent()
    except RuntimeError as e:
        print(f"\n{e}")
        return

    if "--voice" in sys.argv:
        # Independent Pre-loading Rule: initialize Piper, Whisper, and Silero VAD in separate decoupled try/except threads
        preload_voice_engines_parallel()
        start_voice_session(agent)
        return

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            _spawn_background_retrain()
            break
        if user_text.lower() == "/voice":
            preload_voice_engines_parallel()
            start_voice_session(agent)
            continue

        try:
            reply, tier_label = agent.send_with_meta(user_text)
            print(f"\n{get_timestamp()} Agent [{tier_label}]: {reply}")
            success = 0 if reply.startswith("Error") else 1
            log_command(user_text, reply, success=success)
        except Exception as e:
            print(f"\n{get_timestamp()} [Error] {e}")
            log_conversation("agent", f"Error: {e}")
            log_command(user_text, str(e), success=0)


if __name__ == "__main__":
    main()
