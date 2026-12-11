import math
import time
import datetime
import threading
import ctypes
from ctypes import wintypes
import torch

from voice import speak_async

_proactive_thread = None
_proactive_running = False

_last_battery_alert_time = 0.0
_last_ram_alert_time = 0.0
_prev_bat_pct = None
_prev_ram_pct = None


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("Reserved1", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


def _check_system_health():
    """Evaluate 8-D PC telemetry through ProactiveHealthFNN to issue smart companion alerts."""
    global _last_battery_alert_time, _last_ram_alert_time, _prev_bat_pct, _prev_ram_pct
    now = time.time()

    bat_pct = 100.0
    plugged_in = 1.0
    status = SYSTEM_POWER_STATUS()
    if hasattr(ctypes, "windll") and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.pointer(status)):
        if status.BatteryLifePercent != 255:
            bat_pct = float(status.BatteryLifePercent)
            plugged_in = 1.0 if status.ACLineStatus == 1 else 0.0

    cpu_pct = 20.0
    ram_pct = 50.0
    try:
        import psutil
        cpu_pct = float(psutil.cpu_percent(interval=None))
        ram_pct = float(psutil.virtual_memory().percent)
    except Exception:
        pass

    bat_delta = 0.0 if _prev_bat_pct is None else (bat_pct - _prev_bat_pct) / 100.0
    ram_delta = 0.0 if _prev_ram_pct is None else (ram_pct - _prev_ram_pct) / 100.0
    _prev_bat_pct = bat_pct
    _prev_ram_pct = ram_pct

    dt = datetime.datetime.now()
    angle = 2.0 * math.pi * (dt.hour + dt.minute / 60.0) / 24.0
    feats = torch.tensor(
        [[bat_pct / 100.0, bat_delta, plugged_in, cpu_pct / 100.0, ram_pct / 100.0, ram_delta, math.sin(angle), math.cos(angle)]],
        dtype=torch.float32,
    )

    state_id = 0
    try:
        from neural.meta_router_fnn import get_proactive_fnn
        fnn = get_proactive_fnn()
        if fnn is not None:
            with torch.no_grad():
                probs = fnn(feats).squeeze(0)
                conf, pred = torch.max(probs, dim=-1)
                if float(conf.item()) >= 0.60:
                    state_id = int(pred.item())
    except Exception:
        pass

    # Deterministic safety floor alongside FNN prediction
    if bat_pct <= 20.0 and plugged_in < 0.5:
        state_id = 1
    elif ram_pct >= 92.0:
        state_id = 2

    if state_id == 1 and plugged_in < 0.5 and bat_pct <= 22.0 and (now - _last_battery_alert_time > 600.0):
        _last_battery_alert_time = now
        alert_msg = f"Warning: Your laptop battery is at {int(bat_pct)}%. Please connect your charger."
        print(f"[Proactive FNN Alert] {alert_msg}")
        speak_async(alert_msg)
    elif state_id == 2 and ram_pct >= 90.0 and (now - _last_ram_alert_time > 900.0):
        _last_ram_alert_time = now
        alert_msg = f"Notice: System memory usage is very high at {ram_pct:.0f}%."
        print(f"[Proactive FNN Alert] {alert_msg}")
        speak_async(alert_msg)


def _proactive_worker():
    global _proactive_running
    print("[Proactive Health FNN] Background telemetry monitor active.")
    while _proactive_running:
        try:
            _check_system_health()
        except Exception as e:
            print(f"[Proactive Companion Error] Health check error: {e}")
        time.sleep(30)


def start_proactive_monitor():
    """Start the non-blocking background proactive companion monitoring thread."""
    global _proactive_thread, _proactive_running
    if _proactive_thread is None or not _proactive_thread.is_alive():
        _proactive_running = True
        _proactive_thread = threading.Thread(target=_proactive_worker, daemon=True)
        _proactive_thread.start()


def stop_proactive_monitor():
    """Stop the background proactive monitor thread."""
    global _proactive_running
    _proactive_running = False
