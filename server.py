import os
import sys
import time
import asyncio
import sqlite3
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from tools.database import DB_PATH, init_db, log_command
from tools.vector_store import init_vector_store
from agent import Agent
from voice import (
    speak,
    speak_async,
    stop_speaking,
    listen_and_transcribe,
    get_voice_metrics,
    preload_voice_engines_parallel,
    close_voice_engines,
)
from tools.system_info import get_system_info
from tools.visualizer import vis_state

# Ensure database & vector store tables exist even after a full clean reset
init_db()
init_vector_store()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if "unittest" not in sys.modules:
        preload_voice_engines_parallel()
    try:
        yield
    finally:
        close_voice_engines()


app = FastAPI(
    title="Baburao Desktop Agent Control Server",
    description="Glassmorphic Web Dashboard Backend & Real-time WebSocket Control Service.",
    lifespan=_lifespan,
)

_voice_listen_lock = asyncio.Lock()

STATIC_DIR = os.path.join(os.path.abspath(os.path.dirname(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Global Agent Instance
agent = Agent()


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)


manager = ConnectionManager()


class ChatRequest(BaseModel):
    text: str


class SpeakRequest(BaseModel):
    text: str


class VoiceListenRequest(BaseModel):
    speak_reply: bool = True


class LevelRequest(BaseModel):
    level: int = Field(..., ge=0, le=100)


class FactRequest(BaseModel):
    fact: str


class RunCodeRequest(BaseModel):
    code: str


class PlayMacroRequest(BaseModel):
    macro_name: str


@app.get("/")
def read_root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "online", "message": "Baburao Web Control Backend Active."}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        import psutil
        import ctypes
        from ctypes import wintypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", wintypes.BYTE),
                ("BatteryFlag", wintypes.BYTE),
                ("BatteryLifePercent", wintypes.BYTE),
                ("Reserved1", wintypes.BYTE),
                ("BatteryLifeTime", wintypes.DWORD),
                ("BatteryFullLifeTime", wintypes.DWORD),
            ]

        while True:
            status = SYSTEM_POWER_STATUS()
            bat_pct = 100
            if hasattr(ctypes, "windll") and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.pointer(status)):
                if status.BatteryLifePercent != 255:
                    bat_pct = status.BatteryLifePercent

            cpu_pct = psutil.cpu_percent(interval=None)
            ram_pct = psutil.virtual_memory().percent

            await websocket.send_json({
                "type": "state_update",
                "state": vis_state.get_state(),
                "battery": bat_pct,
                "cpu": cpu_pct,
                "ram": ram_pct,
                "voice": get_voice_metrics(),
                "timestamp": getattr(vis_state, "last_update", time.time()),
            })
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


@app.get("/api/status")
def api_status():
    return {
        "status": "online",
        "agent_name": "Baburao",
        "state": vis_state.get_state(),
    }


@app.get("/api/metrics")
def api_metrics():
    import psutil
    info = get_system_info()
    return {
        "metrics": info,
        "cpu": psutil.cpu_percent(),
        "ram": psutil.virtual_memory().percent,
        "disk": psutil.disk_usage("/").percent,
    }


@app.get("/api/screenshot")
def api_screenshot():
    from io import BytesIO
    from mss import mss
    from PIL import Image

    try:
        with mss() as sct:
            monitor = sct.monitors[0]
            sct_img = sct.grab(monitor)
            img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
            img.thumbnail((800, 600))
            buf = BytesIO()
            img.save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Screenshot error: {e}")


@app.get("/api/windows")
def api_windows():
    from tools.window_control import list_open_windows
    return {"windows": list_open_windows()}


@app.post("/api/run_code")
def api_run_code(payload: RunCodeRequest):
    from tools.code_runner import run_python_code
    return {"output": run_python_code(payload.code)}


@app.get("/api/macros")
def api_list_macros():
    from tools.macro_recorder import MACROS_DIR
    if not os.path.exists(MACROS_DIR):
        return {"macros": []}
    names = sorted([f[:-5] for f in os.listdir(MACROS_DIR) if f.endswith(".json")])
    return {"macros": names}


@app.post("/api/macros/play")
def api_play_macro(payload: PlayMacroRequest):
    from tools.macro_recorder import play_macro
    return {"output": play_macro(payload.macro_name)}


@app.post("/api/chat")
async def api_chat(payload: ChatRequest):
    user_text = payload.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    start_time = time.perf_counter()
    if hasattr(agent, "send_with_meta"):
        reply, tier_label = agent.send_with_meta(user_text)
    else:
        reply = agent.send(user_text)
        tier_label = "Tier 4 (Cloud/SLM)"

    elapsed_ms = max(1, int((time.perf_counter() - start_time) * 1000))
    success = 0 if reply.startswith("Error") else 1
    log_command(user_text, reply, success=success)

    await manager.broadcast({"type": "chat", "speaker": "user", "text": user_text})
    await manager.broadcast({
        "type": "chat",
        "speaker": "agent",
        "text": reply,
        "tier": tier_label,
        "latency_ms": elapsed_ms,
    })
    return {"reply": reply, "tier": tier_label, "latency_ms": elapsed_ms}


@app.get("/api/voice/status")
def api_voice_status():
    return {
        "status": "online",
        "state": vis_state.get_state(),
        **get_voice_metrics(),
    }


@app.post("/api/voice/listen")
async def api_voice_listen(payload: VoiceListenRequest | None = None):
    speak_reply = True if payload is None else bool(payload.speak_reply)
    if _voice_listen_lock.locked():
        return {"status": "busy", "message": "Voice listener is already active.", "voice_metrics": get_voice_metrics()}

    async with _voice_listen_lock:
        transcript = await asyncio.to_thread(listen_and_transcribe, getattr(agent, "client", None))
        if not transcript:
            vis_state.set_state("idle")
            return {
                "status": "no_speech",
                "transcript": "",
                "reply": "",
                "tier": "",
                "latency_ms": 0,
                "voice_metrics": get_voice_metrics(),
            }

        start_time = time.perf_counter()
        if hasattr(agent, "send_with_meta"):
            reply, tier_label = await asyncio.to_thread(agent.send_with_meta, transcript)
        else:
            reply = await asyncio.to_thread(agent.send, transcript)
            tier_label = "Tier 4 (Cloud/SLM)"

        elapsed_ms = max(1, int((time.perf_counter() - start_time) * 1000))
        success = 0 if reply.startswith("Error") else 1
        log_command(transcript, reply, success=success)

        await manager.broadcast({"type": "chat", "speaker": "user", "text": transcript})
        await manager.broadcast({
            "type": "chat",
            "speaker": "agent",
            "text": reply,
            "tier": tier_label,
            "latency_ms": elapsed_ms,
        })

        if speak_reply and reply:
            speak_async(reply)
        else:
            vis_state.set_state("idle")

        return {
            "status": "ok",
            "transcript": transcript,
            "reply": reply,
            "tier": tier_label,
            "latency_ms": elapsed_ms,
            "voice_metrics": get_voice_metrics(),
        }


@app.post("/api/speak")
def api_speak(payload: SpeakRequest):
    speak(payload.text)
    return {"status": "success", "message": f"Spoke: '{payload.text}'"}


@app.post("/api/stop_speech")
def api_stop_speech():
    stop_speaking()
    return {"status": "success", "message": "Speech playback interrupted."}


@app.post("/api/stop_execution")
def api_stop_execution():
    from config import request_cancel
    stop_speaking()
    request_cancel()
    return {"status": "success", "message": "Emergency abort signal sent. Speech interrupted and tool execution halted."}


@app.get("/api/facts")
def api_get_facts():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, timestamp, fact FROM learned_facts ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        return {"facts": [{"id": r[0], "timestamp": r[1], "fact": r[2]} for r in rows]}
    except Exception as e:
        return {"facts": [], "error": str(e)}


@app.post("/api/facts")
def api_add_fact(payload: FactRequest):
    from tools.learning import learn_fact
    return {"message": learn_fact(payload.fact)}


@app.delete("/api/facts/{fact_id}")
def api_delete_fact(fact_id: int):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM learned_facts WHERE id = ?", (fact_id,))
        conn.commit()
        conn.close()
        from tools.learning import bump_facts_version
        bump_facts_version()
        return {"message": f"Deleted fact #{fact_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
def api_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT speaker, text, timestamp FROM conversation_history ORDER BY id ASC LIMIT 50")
        rows = cursor.fetchall()
        conn.close()
        return {"history": [{"speaker": r[0], "text": r[1], "timestamp": r[2]} for r in rows]}
    except Exception as e:
        return {"history": [], "error": str(e)}


@app.get("/api/learned")
def api_get_learned():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, phrase, response FROM learned_responses ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        return {"learned": [{"id": r[0], "input": r[1], "response": r[2]} for r in rows]}
    except Exception as e:
        return {"learned": [], "error": str(e)}


@app.get("/api/rag/status")
def api_rag_status():
    from tools.rag_engine import get_rag_stats

    return {"status": "online", **get_rag_stats()}


@app.get("/api/rag/search")
def api_rag_search(q: str, top_k: int = 4):
    from tools.rag_engine import get_rag_engine

    q_clean = (q or "").strip()
    if not q_clean:
        raise HTTPException(status_code=400, detail="Query parameter 'q' cannot be empty.")
    k = max(1, min(8, int(top_k)))
    hits = get_rag_engine().retrieve(q_clean, top_k=k, include_memory=True)
    return {"query": q_clean, "hits": hits}


@app.delete("/api/learned/{learned_id}")
def api_delete_learned(learned_id: int):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT phrase FROM learned_responses WHERE id = ?", (learned_id,))
        row = cursor.fetchone()
        cursor.execute("DELETE FROM learned_responses WHERE id = ?", (learned_id,))
        conn.commit()
        conn.close()
        from tools.learning import invalidate_learned_cache
        invalidate_learned_cache()
        if row and row[0]:
            try:
                from tools.rag_engine import get_rag_engine

                get_rag_engine().remove_qa_pair(row[0])
            except Exception:
                pass
        return {"message": f"Deleted learned Q&A pair #{learned_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/command_logs")
def api_command_logs():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT timestamp, command, result, success FROM command_logs ORDER BY id DESC LIMIT 30")
        rows = cursor.fetchall()
        conn.close()
        return {"logs": [{"timestamp": r[0], "input": r[1], "action": r[2], "success": r[3]} for r in rows]}
    except Exception as e:
        return {"logs": [], "error": str(e)}
