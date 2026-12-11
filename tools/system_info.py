import os
import subprocess
import json
import win32clipboard

def get_system_info() -> str:
    """Retrieve live system metrics (CPU usage, RAM, and C: drive disk space) measured directly from this PC."""
    try:
        import psutil
        cpu_val = psutil.cpu_percent(interval=0.2)
        vm = psutil.virtual_memory()
        gb = 1024 ** 3
        ram_str = f"RAM: {(vm.total - vm.available) / gb:.2f} GB used / {vm.total / gb:.2f} GB total ({vm.available / gb:.2f} GB free)"
        du = psutil.disk_usage("C:\\")
        disk_str = f"C: Drive: {du.used / gb:.2f} GB used / {du.total / gb:.2f} GB total ({du.free / gb:.2f} GB free)"
        return f"System Diagnostics:\n- CPU Usage: {cpu_val:.0f}%\n- {ram_str}\n- {disk_str}"
    except Exception:
        pass
    return _get_system_info_powershell()


def _get_system_info_powershell() -> str:
    """Fallback: retrieve basic system metrics via PowerShell CIM queries."""
    try:
        # 1. CPU Usage
        cpu_cmd = "Get-CimInstance Win32_Processor | Select-Object -ExpandProperty LoadPercentage"
        cpu_res = subprocess.run(["powershell", "-Command", cpu_cmd], capture_output=True, text=True)
        cpu_val = cpu_res.stdout.strip()
        cpu_str = f"CPU Usage: {cpu_val}%" if cpu_val else "CPU Usage: Unknown"

        # 2. RAM Info
        ram_cmd = "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory, TotalVisibleMemorySize | ConvertTo-Json"
        ram_res = subprocess.run(["powershell", "-Command", ram_cmd], capture_output=True, text=True)
        try:
            ram_data = json.loads(ram_res.stdout)
            free_kb = ram_data.get("FreePhysicalMemory", 0)
            total_kb = ram_data.get("TotalVisibleMemorySize", 0)
            free_gb = free_kb / (1024 * 1024)
            total_gb = total_kb / (1024 * 1024)
            used_gb = total_gb - free_gb
            ram_str = f"RAM: {used_gb:.2f} GB used / {total_gb:.2f} GB total ({free_gb:.2f} GB free)"
        except Exception:
            ram_str = "RAM Info: Unknown"

        # 3. Disk Space
        disk_cmd = 'Get-CimInstance Win32_LogicalDisk -Filter "DeviceID=\'C:\'" | Select-Object FreeSpace, Size | ConvertTo-Json'
        disk_res = subprocess.run(["powershell", "-Command", disk_cmd], capture_output=True, text=True)
        try:
            disk_data = json.loads(disk_res.stdout)
            free_bytes = disk_data.get("FreeSpace", 0)
            total_bytes = disk_data.get("Size", 0)
            free_gb = free_bytes / (1024 * 1024 * 1024)
            total_gb = total_bytes / (1024 * 1024 * 1024)
            used_gb = total_gb - free_gb
            disk_str = f"C: Drive: {used_gb:.2f} GB used / {total_gb:.2f} GB total ({free_gb:.2f} GB free)"
        except Exception:
            disk_str = "Disk Info: Unknown"

        return f"System Diagnostics:\n- {cpu_str}\n- {ram_str}\n- {disk_str}"
    except Exception as e:
        return f"Error retrieving system diagnostics: {e}"


def get_display_info() -> str:
    """Report how many displays/monitors are connected to this PC, with each one's resolution, position, and primary status."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", RECT),
                ("rcWork", RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        monitors = []
        MonitorEnumProc = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HANDLE, wintypes.HDC, ctypes.POINTER(RECT), wintypes.LPARAM)

        def _callback(hmon, hdc, lprect, lparam):
            info = MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                r = info.rcMonitor
                monitors.append({
                    "device": info.szDevice,
                    "width": r.right - r.left,
                    "height": r.bottom - r.top,
                    "x": r.left,
                    "y": r.top,
                    "primary": bool(info.dwFlags & 1),
                })
            return 1

        callback_ref = MonitorEnumProc(_callback)  # keep reference alive during enumeration
        # Enumerate in per-monitor DPI-aware mode so sizes are physical pixels, not DPI-scaled values
        old_ctx = None
        try:
            user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            old_ctx = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        except Exception:
            old_ctx = None
        try:
            user32.EnumDisplayMonitors(None, None, callback_ref, 0)
        finally:
            if old_ctx:
                user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))

        if not monitors:
            count = int(user32.GetSystemMetrics(80))  # SM_CMONITORS
            return f"There {'is' if count == 1 else 'are'} {count} display{'s' if count != 1 else ''} connected to this PC."

        monitors.sort(key=lambda m: (not m["primary"], m["x"], m["y"]))
        count = len(monitors)
        lines = [f"There {'is' if count == 1 else 'are'} {count} display{'s' if count != 1 else ''} connected to this PC:"]
        for i, m in enumerate(monitors, 1):
            tag = " (Primary)" if m["primary"] else ""
            lines.append(f"- Display {i}{tag}: {m['width']}x{m['height']} at position ({m['x']}, {m['y']})")
        return "\n".join(lines)
    except Exception as e:
        return f"Error reading display information: {e}"


def test_internet_speed() -> str:
    """Measure live internet ping latency (ms) and download throughput (Mbps)."""
    import time
    import socket
    import urllib.request

    ping_ms = None
    try:
        t0 = time.perf_counter()
        s = socket.create_connection(("1.1.1.1", 443), timeout=3.0)
        ping_ms = (time.perf_counter() - t0) * 1000.0
        s.close()
    except Exception:
        pass

    dl_mbps = None
    bytes_read = 0
    elapsed = 0.0
    test_url = "https://speed.cloudflare.com/__down?bytes=5000000"
    try:
        req = urllib.request.Request(test_url, headers={"User-Agent": "BaburaoAgent/2.0"})
        t_start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                bytes_read += len(chunk)
        elapsed = max(0.001, time.perf_counter() - t_start)
        dl_mbps = (bytes_read * 8.0) / (elapsed * 1_000_000.0)
    except Exception as e:
        if ping_ms is None:
            return f"Internet speed test failed (offline or unreachable): {e}"
        return f"Internet Latency: {ping_ms:.1f} ms | Download test failed: {e}"

    ping_str = f"{ping_ms:.1f} ms" if ping_ms is not None else "N/A"
    mb_read = bytes_read / (1024 * 1024)
    return (
        f"Live Internet Speed Test:\n"
        f"- Download Speed: {dl_mbps:.2f} Mbps ({mb_read:.2f} MB in {elapsed:.2f}s)\n"
        f"- Ping Latency: {ping_str}"
    )


def get_clipboard() -> str:
    """Read and return the text currently stored in the system clipboard."""
    try:
        win32clipboard.OpenClipboard()
        try:
            data = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
            return f"Clipboard Content:\n{data}"
        finally:
            win32clipboard.CloseClipboard()
    except Exception as e:
        return f"Error reading clipboard: {e} (Note: The clipboard might not contain text)."


def set_clipboard(text: str) -> str:
    """Copy a text string to the system clipboard.

    Args:
        text: The text content to copy to the clipboard.
    """
    try:
        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            return "Successfully copied text to clipboard."
        finally:
            win32clipboard.CloseClipboard()
    except Exception as e:
        return f"Error copying text to clipboard: {e}"


PROTECTED_PROCESSES = {"explorer.exe", "csrss.exe", "lsass.exe", "svchost.exe", "smss.exe", "wininit.exe", "services.exe", "python.exe"}

def kill_process(name_or_pid: str) -> str:
    """Terminate a running process or application by name or Process ID (PID) with system safeguards.

    Args:
        name_or_pid: The name of the process (e.g. 'notepad') or its PID (e.g. '1234').
    """
    name_or_pid = name_or_pid.strip()
    proc_clean = name_or_pid.lower()
    if not proc_clean.endswith(".exe") and not proc_clean.isdigit():
        proc_clean += ".exe"

    if proc_clean in PROTECTED_PROCESSES:
        return f"Security Restriction: Process '{name_or_pid}' is a critical system process and cannot be killed."

    try:
        if name_or_pid.isdigit():
            cmd = ["taskkill", "/F", "/PID", name_or_pid]
        else:
            if not name_or_pid.lower().endswith(".exe"):
                name_or_pid += ".exe"
            cmd = ["taskkill", "/F", "/IM", name_or_pid]
            
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return f"Successfully terminated process '{name_or_pid}'."
        else:
            return f"Failed to terminate process: {result.stderr.strip()}"
    except Exception as e:
        return f"Error terminating process: {e}"


def open_url(url: str) -> str:
    """Open a web URL in Brave Browser (preferred) or a local file path via Windows shell.

    Args:
        url: The web URL (e.g. 'https://www.google.com') or file path to open.
    """
    from config import open_url_in_brave

    url = url.strip()
    if not url:
        return "Error: URL cannot be empty."
    try:
        if os.path.exists(url):
            os.startfile(url)
            return f"Successfully opened target: {url}"
        open_url_in_brave(url)
        return f"Successfully opened target in Brave Browser: {url}"
    except Exception as e:
        return f"Error opening target: {e}"
