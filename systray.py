import os
import sys
import threading
import time
from PIL import Image, ImageDraw

_systray_icon = None
_tray_agent = None
_tray_agent_lock = threading.Lock()
_tray_voice_busy = threading.Lock()


def _get_tray_agent():
    """Lazily initialize and reuse a singleton Agent for instant system-tray voice turns."""
    global _tray_agent
    if _tray_agent is None:
        with _tray_agent_lock:
            if _tray_agent is None:
                from agent import Agent
                from voice import preload_voice_engines_parallel

                preload_voice_engines_parallel()
                _tray_agent = Agent()
    return _tray_agent


def _create_tray_image():
    """Generate a simple 64x64 icon image in memory for system tray."""
    image = Image.new('RGB', (64, 64), color=(15, 23, 42))
    d = ImageDraw.Draw(image)
    # Draw blue glowing circle
    d.ellipse([12, 12, 52, 52], fill=(59, 130, 246), outline=(96, 165, 250), width=3)
    # Draw center robot core
    d.ellipse([24, 24, 40, 40], fill=(255, 255, 255))
    return image


def _open_dashboard():
    """Open the local web control dashboard in Brave Browser."""
    from config import open_url_in_brave
    open_url_in_brave("http://127.0.0.1:8000")


def _trigger_voice_input():
    """Trigger immediate non-blocking voice listening turn reusing the warm singleton Agent."""
    if not _tray_voice_busy.acquire(blocking=False):
        return

    def _worker():
        try:
            from voice import listen_and_transcribe, speak

            ag = _get_tray_agent()
            sp = listen_and_transcribe(ag.client)
            if sp:
                reply = ag.send(sp)
                speak(reply)
        except Exception as e:
            print(f"[SysTray Error] Voice trigger error: {e}")
        finally:
            _tray_voice_busy.release()

    threading.Thread(target=_worker, daemon=True, name="systray-voice-turn").start()


def _on_exit(icon, item):
    try:
        from voice import close_voice_engines

        close_voice_engines()
    except Exception:
        pass
    icon.stop()
    sys.exit(0)


def start_system_tray():
    """Start the system tray icon application."""
    global _systray_icon
    try:
        import pystray
        
        menu = pystray.Menu(
            pystray.MenuItem("Open Dashboard (Web UI)", lambda icon, item: _open_dashboard()),
            pystray.MenuItem("Trigger Voice Input", lambda icon, item: _trigger_voice_input()),
            pystray.MenuItem("Exit Baburao Agent", _on_exit)
        )
        
        img = _create_tray_image()
        _systray_icon = pystray.Icon("Baburao", img, "Baburao Desktop AI Companion", menu)
        
        print("[System Tray] System tray application started.")
        _systray_icon.run()
    except Exception as e:
        print(f"[System Tray Info] System tray startup skipped: {e}")


if __name__ == "__main__":
    start_system_tray()
