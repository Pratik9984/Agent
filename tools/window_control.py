import io
import os
import sys
import json
import subprocess
from difflib import SequenceMatcher
from pywinauto import Application
from pywinauto.findwindows import find_elements

_START_APPS_CACHE: dict[str, tuple[str, str]] | None = None


def _get_start_apps_index(refresh: bool = False) -> dict[str, tuple[str, str]]:
    """Discover installed Windows Start Menu & Store/UWP apps via Get-StartApps and cache them."""
    global _START_APPS_CACHE
    if _START_APPS_CACHE is not None and not refresh:
        return _START_APPS_CACHE

    index: dict[str, tuple[str, str]] = {}
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True,
            text=True,
            timeout=6,
        )
        raw = res.stdout.strip()
        if raw:
            items = json.loads(raw)
            if isinstance(items, dict):
                items = [items]
            for item in items:
                name = str(item.get("Name", "")).strip()
                app_id = str(item.get("AppID", "")).strip()
                if name and app_id:
                    index[name.lower()] = (name, app_id)
    except Exception:
        pass

    _START_APPS_CACHE = index
    return index


def list_installed_applications(refresh: bool = True, limit: int = 80) -> str:
    """Return a clean sorted list of installed Start Menu & Store/UWP applications on this PC."""
    apps = _get_start_apps_index(refresh=refresh)
    if not apps:
        return "Could not retrieve installed applications from Windows Start Menu."
    names = sorted({display for display, _ in apps.values()}, key=str.lower)
    preview = "\n".join(f"- {n}" for n in names[:limit])
    extra = f"\n... and {len(names) - limit} more." if len(names) > limit else ""
    return f"Installed Applications ({len(names)} total):\n{preview}{extra}"


def launch_installed_app(app_query: str) -> str | None:
    """Resolve an installed Win32 or UWP/Store app by exact or fuzzy name and launch it via shell:AppsFolder."""
    q = app_query.lower().strip()
    if not q:
        return None

    apps = _get_start_apps_index()
    if not apps:
        return None

    matched = apps.get(q)
    if not matched:
        # Substring priority (prefer shorter exact-ish app name like 'WhatsApp' over 'WhatsApp Web')
        substr_hits = [val for key, val in apps.items() if q in key]
        if substr_hits:
            substr_hits.sort(key=lambda item: len(item[0]))
            matched = substr_hits[0]

    if not matched:
        # Typo-tolerant fuzzy match (e.g. 'whatsap' -> 'WhatsApp')
        best_ratio = 0.0
        for key, val in apps.items():
            ratio = SequenceMatcher(None, q, key).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                matched = val
        if best_ratio < 0.76:
            matched = None

    if not matched:
        return None

    display_name, app_id = matched
    try:
        subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id}"])
        return f"I have opened {display_name}."
    except Exception as e:
        return f"Error launching '{display_name}': {e}"

# --- SCHEMAS -------------------------------------------------------------

LIST_OPEN_WINDOWS_SCHEMA = {
    "name": "list_open_windows",
    "description": "List all active desktop window titles, handles, and process IDs to identify target applications.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}

START_APPLICATION_SCHEMA = {
    "name": "start_application",
    "description": "Launch a Windows application executable program.",
    "input_schema": {
        "type": "object",
        "properties": {
            "cmd": {
                "type": "string",
                "description": "The command or executable path to start (e.g. 'notepad.exe', 'calc.exe')."
            },
            "backend": {
                "type": "string",
                "enum": ["win32", "uia"],
                "description": "The pywinauto accessibility backend to use. Defaults to 'win32'. Use 'uia' for modern UWP/WPF apps."
            }
        },
        "required": ["cmd"]
    }
}

PRINT_WINDOW_CONTROLS_SCHEMA = {
    "name": "print_window_controls",
    "description": "Inspect and return the nested tree structure of UI controls (buttons, menus, inputs) inside a window by title regex.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title_re": {
                "type": "string",
                "description": "Regular expression matching the target window title (e.g. '.*Notepad.*', '.*Calculator.*')."
            },
            "backend": {
                "type": "string",
                "enum": ["win32", "uia"],
                "description": "The pywinauto backend. Use 'win32' for traditional apps, or 'uia' for modern/System settings/Chrome windows. Defaults to 'win32'."
            }
        },
        "required": ["title_re"]
    }
}

CONTROL_CLICK_SCHEMA = {
    "name": "control_click",
    "description": "Locate and click a child UI control (button, tab, checkbox) inside a window using selectors (auto_id, title, or control_type).",
    "input_schema": {
        "type": "object",
        "properties": {
            "title_re": {
                "type": "string",
                "description": "Regular expression matching the window title."
            },
            "auto_id": {
                "type": "string",
                "description": "The Automation ID of the control (common in 'uia' backend)."
            },
            "title": {
                "type": "string",
                "description": "The visible text title of the control (e.g. 'OK', 'Close', 'File')."
            },
            "control_type": {
                "type": "string",
                "description": "The type of the control (e.g. 'Button', 'MenuItem', 'TabItem')."
            },
            "backend": {
                "type": "string",
                "enum": ["win32", "uia"],
                "description": "The pywinauto backend to use. Defaults to 'win32'."
            }
        },
        "required": ["title_re"]
    }
}

CONTROL_TYPE_TEXT_SCHEMA = {
    "name": "control_type_text",
    "description": "Focus and type text into a specific input/edit control inside a window.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title_re": {
                "type": "string",
                "description": "Regular expression matching the window title."
            },
            "text": {
                "type": "string",
                "description": "The text string to type into the input field."
            },
            "auto_id": {
                "type": "string",
                "description": "The Automation ID of the input control."
            },
            "title": {
                "type": "string",
                "description": "The label title of the input control."
            },
            "control_type": {
                "type": "string",
                "description": "The control type, e.g. 'Edit', 'Document'."
            },
            "backend": {
                "type": "string",
                "enum": ["win32", "uia"],
                "description": "The pywinauto backend to use. Defaults to 'win32'."
            }
        },
        "required": ["title_re", "text"]
    }
}

# --- IMPLEMENTATION FUNCTIONS --------------------------------------------

def list_open_windows() -> str:
    """List all active desktop window titles, handles, and process IDs to identify target applications."""
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            elements = find_elements()
            results = []
            for el in elements:
                if el.name and el.handle:
                    results.append(
                        f"Window: '{el.name}' | Process ID: {el.process_id} | Class: {el.class_name} | Handle: {el.handle}"
                    )
            if not results:
                return "No active desktop windows found."
            return "\n".join(results)
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return f"Error listing open windows: {e}"


def start_application(cmd: str, backend: str = "win32") -> str:
    """Launch a Windows application (Win32 executable or Microsoft Store / UWP app).

    Args:
        cmd: The application name, executable path, or command to start (e.g. 'notepad.exe', 'WhatsApp').
        backend: The pywinauto accessibility backend ('win32' or 'uia'). Defaults to 'win32'.
    """
    # 1. Try installed Start Menu / UWP Store apps first (handles WhatsApp, Store apps, fuzzy names)
    if not cmd.lower().endswith(".exe") and "\\" not in cmd and "/" not in cmd:
        launched = launch_installed_app(cmd)
        if launched and not launched.startswith("Error"):
            return launched

    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            app = Application(backend=backend).start(cmd)
            return f"Successfully started application '{cmd}' (Process ID: {app.process_id})."
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        # 2. Fallback to Start Menu fuzzy match + cmd start
        launched = launch_installed_app(cmd)
        if launched and not launched.startswith("Error"):
            return launched
        err_low = str(e).lower()
        if "cannot find the file" in err_low or "winerror 2" in err_low or "createprocess" in err_low:
            return f"I couldn't find an installed application named '{cmd}'. Please try saying the exact app name."
        return f"Error starting application '{cmd}': {e}"


def print_window_controls(title_re: str, backend: str = "win32") -> str:
    """Inspect and return the nested tree structure of UI controls (buttons, menus, inputs) inside a window by title regex.

    Args:
        title_re: Regular expression matching the target window title (e.g. '.*Notepad.*', '.*Calculator.*').
        backend: The pywinauto backend. Must be 'win32' or 'uia'. Use 'win32' for traditional apps, or 'uia' for modern/System settings/Chrome windows. Defaults to 'win32'.
    """
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            elements = find_elements(title_re=title_re)
            if not elements:
                return f"Error: No window matching title regex '{title_re}' found."
            handle = elements[0].handle
            app = Application(backend=backend).connect(handle=handle, timeout=5)
            dlg = app.window(handle=handle)
            
            # Redirect stdout to capture control identifiers string structure
            old_stdout = sys.stdout
            sys.stdout = buffer = io.StringIO()
            try:
                dlg.print_control_identifiers()
            finally:
                sys.stdout = old_stdout
                
            output = buffer.getvalue()
            # Truncate to protect the token limit
            if len(output) > 10000:
                output = output[:10000] + "\n\n[...truncated, output is longer than 10,000 characters]"
            return output
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return (
            f"Error retrieving window controls: {e}. Check if title_re '{title_re}' "
            f"is open, and verify you are using the correct backend ('win32' vs 'uia')."
        )


def control_click(
    title_re: str,
    auto_id: str = None,
    title: str = None,
    control_type: str = None,
    backend: str = "win32"
) -> str:
    """Locate and click a child UI control (button, tab, checkbox) inside a window using selectors (auto_id, title, or control_type).

    Args:
        title_re: Regular expression matching the window title.
        auto_id: The Automation ID of the control (common in 'uia' backend).
        title: The visible text title of the control (e.g. 'OK', 'Close', 'File').
        control_type: The type of the control (e.g. 'Button', 'MenuItem', 'TabItem').
        backend: The pywinauto backend to use. Must be 'win32' or 'uia'. Defaults to 'win32'.
    """
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            elements = find_elements(title_re=title_re)
            if not elements:
                return f"Error: No window matching title regex '{title_re}' found."
            handle = elements[0].handle
            app = Application(backend=backend).connect(handle=handle, timeout=5)
            dlg = app.window(handle=handle)
            
            selector = {}
            if auto_id:
                selector["auto_id"] = auto_id
            if title:
                selector["title"] = title
            if control_type:
                selector["control_type"] = control_type
                
            if not selector:
                return "Error: You must provide at least one selector (auto_id, title, or control_type) to target a control."
                
            ctrl = dlg.child_window(**selector)
            # click_input performs a physical click, which is generally more compatible
            ctrl.click_input()
            return f"Successfully clicked control matching: {selector} inside window '{title_re}'."
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return f"Error executing control click: {e}"


def control_type_text(
    title_re: str,
    text: str,
    auto_id: str = None,
    title: str = None,
    control_type: str = None,
    backend: str = "win32"
) -> str:
    """Focus and type text into a specific input/edit control inside a window.

    Args:
        title_re: Regular expression matching the window title.
        text: The text string to type into the input field.
        auto_id: The Automation ID of the input control.
        title: The label title of the input control.
        control_type: The control type, e.g. 'Edit', 'Document'.
        backend: The pywinauto backend to use. Must be 'win32' or 'uia'. Defaults to 'win32'.
    """
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            elements = find_elements(title_re=title_re)
            if not elements:
                return f"Error: No window matching title regex '{title_re}' found."
            handle = elements[0].handle
            app = Application(backend=backend).connect(handle=handle, timeout=5)
            dlg = app.window(handle=handle)
            
            selector = {}
            if auto_id:
                selector["auto_id"] = auto_id
            if title:
                selector["title"] = title
            if control_type:
                selector["control_type"] = control_type
                
            if not selector:
                return "Error: You must provide at least one selector (auto_id, title, or control_type) to target an input control."
                
            ctrl = dlg.child_window(**selector)
            ctrl.click_input() # click to focus target
            ctrl.type_keys(text, with_spaces=True, clear=True)
            return f"Successfully typed '{text}' into control matching: {selector} inside window '{title_re}'."
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return f"Error typing text: {e}"


def _pick_whatsapp_window_element():
    """Find open WhatsApp Desktop window, preferring native WinUI/UWP over browser tabs."""
    elements = find_elements(title_re=".*WhatsApp.*")
    if not elements:
        return None
    for el in elements:
        cls = getattr(el, "class_name", "") or ""
        name = (getattr(el, "name", "") or "").strip().lower()
        if cls in ("WinUIDesktopWin32WindowClass", "ApplicationFrameWindow") or name == "whatsapp":
            return el
    return elements[0]


def _open_and_select_whatsapp_contact(contact: str) -> tuple[bool, str]:
    """Focus/launch WhatsApp Desktop, search for contact, and click the matching chat via fast cropped OCR."""
    import time
    import ctypes
    import pyautogui

    contact = contact.strip()
    if not contact:
        return False, "Error: Contact name is required."

    target_el = _pick_whatsapp_window_element()
    if target_el is None:
        launch_res = launch_installed_app("WhatsApp")
        if not launch_res or launch_res.startswith("Error"):
            return False, f"Error: Could not launch WhatsApp Desktop ({launch_res})."
        for _ in range(12):
            time.sleep(0.5)
            target_el = _pick_whatsapp_window_element()
            if target_el is not None:
                break

    if target_el is None:
        return False, "Opened WhatsApp, but its window did not appear in time. Please check WhatsApp."

    handle = target_el.handle
    try:
        ctypes.windll.user32.ShowWindow(handle, 9)  # SW_RESTORE
        ctypes.windll.user32.SetForegroundWindow(handle)
    except Exception:
        pass
    time.sleep(0.5)

    # Focus search bar (Ctrl+F), clear previous query, and type contact name
    pyautogui.hotkey("ctrl", "f")
    time.sleep(0.25)
    pyautogui.hotkey("ctrl", "a")
    pyautogui.press("backspace")
    pyautogui.write(contact, interval=0.02)
    time.sleep(0.85)

    # Determine WhatsApp window bounds so we crop strictly to the left chat sidebar
    class _WIN_RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    win_rect = _WIN_RECT()
    has_rect = bool(ctypes.windll.user32.GetWindowRect(handle, ctypes.byref(win_rect)))
    try:
        dpi = ctypes.windll.user32.GetDpiForWindow(handle)
        dpi_scale = max(1.0, float(dpi) / 96.0) if dpi else 1.0
    except Exception:
        dpi_scale = 1.0

    chat_pane = None
    win_h = max(600, win_rect.bottom - win_rect.top) if has_rect else 900
    win_w = max(800, win_rect.right - win_rect.left) if has_rect else 1200
    search_cutoff_y = (win_rect.top + max(int(win_h * 0.25), int(220 * dpi_scale))) if has_rect else 240
    if has_rect and win_w > 200 and win_h > 200:
        pane_left = win_rect.left
        # Start below the top "Chats" heading (~13% down) so OCR captures filter chips + "Chats" section anchor
        pane_top = win_rect.top + max(int(win_h * 0.13), int(105 * dpi_scale))
        pane_right = min(win_rect.right, win_rect.left + min(win_w // 2, int(460 * dpi_scale)))
        pane_bottom = min(win_rect.bottom, win_rect.top + max(int(win_h * 0.72), int(620 * dpi_scale)))
        if pane_right > pane_left + 80 and pane_bottom > pane_top + 80:
            chat_pane = (pane_left, pane_top, pane_right, pane_bottom)

    from tools.vision import _grab_and_ocr, _win32_move_and_click

    contact_low = contact.lower()
    contact_words = [w for w in contact_low.split() if len(w) >= 2]
    ignored_headers = {"unread", "all", "chats", "messages", "favorites", "groups", "contacts"}

    def _match_score(txt_low: str) -> float:
        if contact_low in txt_low or (len(contact_words) > 1 and all(w in txt_low for w in contact_words)):
            return 3.0
        if contact_words and contact_words[0] in txt_low:
            return 2.0
        if len(contact_low) >= 4 and len(txt_low) >= 3 and txt_low not in ignored_headers and not txt_low.startswith("unread"):
            ratio = SequenceMatcher(None, contact_low, txt_low).ratio()
            if ratio >= 0.74:
                return ratio
        return 0.0

    # Fast cropped left-pane OCR (WinRT ~35ms, skips 45-second UIA WebView2 COM traversal!)
    try:
        ocr_scale = (0.85 if dpi_scale >= 1.5 else 1.0) if chat_pane else 0.55
        ocr_results = _grab_and_ocr(crop_rect=chat_pane, scale=ocr_scale)

        effective_cutoff_y = search_cutoff_y
        messages_section_y = None
        for bbox, text, _ in ocr_results:
            lbl = text.strip().lower()
            ay = int((bbox[0][1] + bbox[2][1]) / 2)
            if lbl.startswith("unread") or lbl == "all":
                effective_cutoff_y = max(effective_cutoff_y, ay + int(18 * dpi_scale))
            elif lbl == "chats" and ay > (win_rect.top + int(win_h * 0.22) if has_rect else 180):
                effective_cutoff_y = max(effective_cutoff_y, ay + int(10 * dpi_scale))
            elif lbl == "messages" and ay > (win_rect.top + int(win_h * 0.35) if has_rect else 280):
                messages_section_y = ay if messages_section_y is None else min(messages_section_y, ay)

        candidates = []
        for bbox, text, prob in ocr_results:
            txt_clean = text.strip()
            txt_low = txt_clean.lower()
            score = _match_score(txt_low)
            if not score:
                continue
            cx = int((bbox[0][0] + bbox[2][0]) / 2)
            cy = int((bbox[0][1] + bbox[2][1]) / 2)
            if cy <= effective_cutoff_y:
                continue
            in_chats_section = 1 if (messages_section_y is None or cy < messages_section_y) else 0
            candidates.append((in_chats_section, score, cy, cx, txt_clean))

        if candidates:
            candidates.sort(key=lambda c: (c[0], c[1], -c[2]), reverse=True)
            _, _, cy, cx, matched_txt = candidates[0]
            _win32_move_and_click(cx, cy)
            return True, f"Opened WhatsApp chat for '{contact}' (matched '{matched_txt}')."
    except Exception:
        pass

    return False, (
        f"Opened WhatsApp and searched for '{contact}', but could not confidently locate that contact on screen."
    )


def open_whatsapp_chat(contact: str) -> str:
    """Open WhatsApp Desktop and open a specific contact or group's chat without sending a message.

    Args:
        contact: The contact or group name to open in WhatsApp (e.g. 'Uday', 'Raj Lokare').
    """
    _, msg = _open_and_select_whatsapp_contact(contact)
    return msg


def _focus_whatsapp_composer():
    """Ensure keyboard focus is inside the right-pane WhatsApp message composer in <50ms without slow UIA scans."""
    import ctypes
    from tools.vision import _win32_move_and_click

    target_el = _pick_whatsapp_window_element()
    if target_el is None:
        return
    handle = target_el.handle

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    rect = _RECT()
    if not ctypes.windll.user32.GetWindowRect(handle, ctypes.byref(rect)):
        return
    win_w = rect.right - rect.left
    win_h = rect.bottom - rect.top
    if win_w <= 600 or win_h <= 300:
        return

    try:
        dpi = ctypes.windll.user32.GetDpiForWindow(handle)
        dpi_scale = max(1.0, float(dpi) / 96.0) if dpi else 1.0
    except Exception:
        dpi_scale = 1.0

    # Direct right-pane bottom composer click (~62% width, ~42 DIP above bottom) avoids 7.5s UIA COM hang
    cx = rect.left + int(win_w * 0.62)
    cy = rect.bottom - int(42 * dpi_scale)
    _win32_move_and_click(cx, cy)


def send_whatsapp_message(contact: str, message: str) -> str:
    """Open WhatsApp Desktop, search for a contact, click the matching chat, and send a message.

    Args:
        contact: The contact or group name to search in WhatsApp (e.g. 'Uday').
        message: The exact text message to send.
    """
    import time
    import pyautogui

    contact = contact.strip()
    message = message.strip()
    if not contact or not message:
        return "Error: Both contact name and message text are required."

    ok, status_msg = _open_and_select_whatsapp_contact(contact)
    if not ok:
        if "could not confidently locate" in status_msg.lower():
            return f"{status_msg} No message was sent. Please click the contact manually."
        return status_msg

    time.sleep(0.45)
    _focus_whatsapp_composer()
    time.sleep(0.12)
    if message.isascii():
        pyautogui.write(message, interval=0.01)
        time.sleep(0.12)
        pyautogui.press("enter")
    else:
        _paste_text_into_focused(message, press_enter=True)
    return f"Opened WhatsApp and sent '{message}' to {contact}."


def _paste_text_into_focused(text: str, press_enter: bool = False):
    """Copy text to Win32 clipboard and paste via Ctrl+V into the currently focused control."""
    import time
    import pyautogui
    from tools.system_info import set_clipboard

    clip_res = set_clipboard(text)
    if clip_res.startswith("Error"):
        pyautogui.write(text, interval=0.01)
    else:
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
    if press_enter:
        time.sleep(0.25)
        pyautogui.press("enter")


def _click_uia_control(ctrl) -> bool:
    """Click the center of a pywinauto UIA control using Win32 cursor placement."""
    import time
    from tools.vision import _win32_move_and_click

    try:
        r = ctrl.rectangle()
        if r.right > r.left and r.bottom > r.top:
            _win32_move_and_click(int((r.left + r.right) / 2), int((r.top + r.bottom) / 2))
            time.sleep(0.12)
            return True
    except Exception:
        pass
    try:
        ctrl.set_focus()
        time.sleep(0.12)
        return True
    except Exception:
        return False


def _compose_in_connected_mail_app(recipient: str, subject: str, body: str, send_now: bool = False) -> tuple[bool, str]:
    """Open/focus the connected Windows Mail or Outlook app, paste To/Subject/Body, and optionally Send."""
    import time
    import ctypes
    import pyautogui

    elements = find_elements(title_re=".*(?:Mail|Outlook).*")
    if not elements:
        for app_target in ("Mail", "Outlook"):
            res = launch_installed_app(app_target)
            if res and not res.startswith("Error"):
                for _ in range(12):
                    time.sleep(0.5)
                    elements = find_elements(title_re=".*(?:Mail|Outlook).*")
                    if elements:
                        break
            if elements:
                break

    if not elements:
        return False, "Connected Mail app window did not appear."

    handle = elements[0].handle
    try:
        ctypes.windll.user32.ShowWindow(handle, 9)  # SW_RESTORE
        ctypes.windll.user32.SetForegroundWindow(handle)
    except Exception:
        pass
    time.sleep(0.5)

    try:
        win_uia = Application(backend="uia").connect(handle=handle, timeout=1.5).window(handle=handle)
    except Exception:
        win_uia = None

    class _MAIL_RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    def _get_win_crop_and_dpi(hwnd):
        mr = _MAIL_RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(mr)):
            return None, 1.0
        try:
            d = ctypes.windll.user32.GetDpiForWindow(hwnd)
            ds = max(1.0, float(d) / 96.0) if d else 1.0
        except Exception:
            ds = 1.0
        if (mr.right - mr.left) <= 200 or (mr.bottom - mr.top) <= 200:
            return None, ds
        return (mr.left, mr.top, mr.right, mr.bottom), ds

    def _ctrl_type_and_label(ctrl) -> tuple[str, str]:
        try:
            info = getattr(ctrl, "element_info", None)
            ctype = (getattr(info, "control_type", None) or ctrl.friendly_class_name() or "").strip()
            lbl = (getattr(info, "name", None) or ctrl.window_text() or "").strip().lower()
            return ctype, lbl
        except Exception:
            return "", ""

    def _scan_mail_compose_controls(uia_win):
        found = {"new_btn": None, "to": None, "subj": None, "body": None, "send": None}
        if uia_win is None:
            return found
        try:
            for ctrl in uia_win.descendants():
                ctype, name_low = _ctrl_type_and_label(ctrl)
                if not name_low and ctype != "Document":
                    continue

                if ctype == "Button":
                    if found["new_btn"] is None and (
                        name_low in ("new mail", "new email", "new message", "compose")
                        or name_low.startswith("new mail")
                    ):
                        found["new_btn"] = ctrl
                    elif found["send"] is None and (
                        name_low == "send"
                        or (
                            name_low.startswith("send ")
                            and not any(bad in name_low for bad in ("smile", "feedback", "undo", "later", "to "))
                        )
                    ):
                        found["send"] = ctrl
                elif ctype in ("Edit", "ComboBox", "Pane", "Text"):
                    if ctype in ("Edit", "ComboBox") and found["to"] is None and (
                        name_low in ("to", "to:", "to recipients", "add recipients")
                        or (name_low.startswith("to ") and "subject" not in name_low and "attach" not in name_low)
                    ):
                        found["to"] = ctrl
                    elif ctype in ("Edit", "ComboBox") and found["subj"] is None and "subject" in name_low:
                        found["subj"] = ctrl
                    elif found["body"] is None and any(
                        k in name_low for k in ("message body", "email body", "body", "compose", "type / to insert")
                    ):
                        found["body"] = ctrl
                elif ctype == "Document" and found["body"] is None:
                    found["body"] = ctrl
        except Exception:
            pass
        return found

    # Wait briefly for cold-launched Mail splash UI to expose "New mail" before clicking / Ctrl+N
    clicked_new = False
    for _ in range(5):
        ctrls_pre = _scan_mail_compose_controls(win_uia)
        if ctrls_pre["new_btn"] is not None and _click_uia_control(ctrls_pre["new_btn"]):
            clicked_new = True
            break
        if ctrls_pre["to"] is not None or ctrls_pre["subj"] is not None:
            clicked_new = True
            break
        time.sleep(0.35)

    if not clicked_new:
        # Try OCR on the Mail window for a visible "New mail" button before Ctrl+N
        crop_rect, dpi_scale = _get_win_crop_and_dpi(handle)
        try:
            from tools.vision import _grab_and_ocr, _win32_move_and_click
            if crop_rect is not None:
                ocr_pre = _grab_and_ocr(crop_rect=crop_rect, scale=0.80 if dpi_scale >= 1.5 else 1.0)
                for bbox, txt, _ in ocr_pre:
                    if txt.strip().lower() in ("new mail", "new email", "new message"):
                        _win32_move_and_click(
                            int((bbox[0][0] + bbox[2][0]) / 2),
                            int((bbox[0][1] + bbox[2][1]) / 2),
                        )
                        clicked_new = True
                        break
        except Exception:
            pass
    if not clicked_new:
        pyautogui.hotkey("ctrl", "n")

    # Poll up to ~2.2s until compose To/Subject fields appear (checking any popped-out Mail window too)
    to_ctrl = subj_ctrl = body_ctrl = send_btn = None
    for _ in range(5):
        time.sleep(0.4)
        cur_elements = find_elements(title_re=".*(?:Mail|Outlook).*")
        if cur_elements and cur_elements[-1].handle != handle:
            try:
                handle = cur_elements[-1].handle
                win_uia = Application(backend="uia").connect(handle=handle, timeout=1.0).window(handle=handle)
            except Exception:
                pass
        scanned = _scan_mail_compose_controls(win_uia)
        to_ctrl, subj_ctrl, body_ctrl, send_btn = scanned["to"], scanned["subj"], scanned["body"], scanned["send"]
        if to_ctrl is not None or subj_ctrl is not None:
            break

    if to_ctrl is not None or subj_ctrl is not None:
        pasted_to = False
        if to_ctrl is not None and _click_uia_control(to_ctrl):
            _paste_text_into_focused(recipient, press_enter=True)
            pasted_to = True

        if subj_ctrl is not None and _click_uia_control(subj_ctrl):
            _paste_text_into_focused(subject, press_enter=False)

        pasted_body = False
        if body_ctrl is not None and _click_uia_control(body_ctrl):
            _paste_text_into_focused(body, press_enter=False)
            pasted_body = True
        elif subj_ctrl is not None:
            try:
                from tools.vision import _win32_move_and_click
                sr = subj_ctrl.rectangle()
                _win32_move_and_click(int((sr.left + sr.right) / 2), sr.bottom + 70)
                time.sleep(0.15)
                _paste_text_into_focused(body, press_enter=False)
                pasted_body = True
            except Exception:
                pass

        if pasted_to or pasted_body:
            if send_now and pasted_to and pasted_body:
                time.sleep(0.25)
                if send_btn is not None and _click_uia_control(send_btn):
                    return True, "Sent via connected Mail app."
                pyautogui.hotkey("ctrl", "return")
                return True, "Sent via connected Mail app shortcut."
            return True, "Pasted into connected Mail app compose window ready to send."

    # Visual OCR fallback inside ONLY the connected Mail window (handles WebView2/custom compose canvases)
    crop_rect, dpi_scale = _get_win_crop_and_dpi(handle)
    if crop_rect is not None:
        try:
            from tools.vision import _grab_and_ocr, _win32_move_and_click
            ocr_res = _grab_and_ocr(crop_rect=crop_rect, scale=0.80 if dpi_scale >= 1.5 else 1.0)
            to_box = subj_box = send_box = None
            for bbox, txt, _ in ocr_res:
                lbl = txt.strip().lower()
                if to_box is None and lbl in ("to", "to:", "to recipients"):
                    to_box = bbox
                elif subj_box is None and ("add a subject" in lbl or lbl in ("subject", "subject:")):
                    subj_box = bbox
                elif send_box is None and lbl == "send":
                    send_box = bbox

            if to_box is not None or subj_box is not None:
                pasted_to = False
                pasted_body = False
                if to_box is not None:
                    # Click to the right of the "To" button/label into the input row
                    _win32_move_and_click(int(to_box[2][0] + 90 * dpi_scale), int((to_box[0][1] + to_box[2][1]) / 2))
                    time.sleep(0.15)
                    _paste_text_into_focused(recipient, press_enter=True)
                    pasted_to = True
                if subj_box is not None:
                    sx = int((subj_box[0][0] + subj_box[2][0]) / 2)
                    sy = int((subj_box[0][1] + subj_box[2][1]) / 2)
                    _win32_move_and_click(sx, sy)
                    time.sleep(0.15)
                    _paste_text_into_focused(subject, press_enter=False)
                    # Click body editor below Subject row
                    _win32_move_and_click(sx, int(subj_box[2][1] + 55 * dpi_scale))
                    time.sleep(0.15)
                    _paste_text_into_focused(body, press_enter=False)
                    pasted_body = True

                if pasted_to or pasted_body:
                    if send_now and pasted_to and pasted_body:
                        time.sleep(0.25)
                        if send_box is not None:
                            _win32_move_and_click(
                                int((send_box[0][0] + send_box[2][0]) / 2),
                                int((send_box[0][1] + send_box[2][1]) / 2),
                            )
                            return True, "Sent via connected Mail app."
                        pyautogui.hotkey("ctrl", "return")
                        return True, "Sent via connected Mail app shortcut."
                    return True, "Pasted into connected Mail app compose window ready to send."
        except Exception:
            pass

    return False, "Could not detect Mail compose fields (To/Subject) via UIA or OCR."


def send_open_mail_draft() -> str:
    """Click Send (or press Ctrl+Enter) in the currently open Mail/Outlook compose window."""
    import time
    import ctypes
    import pyautogui

    elements = find_elements(title_re=".*(?:Mail|Outlook).*")
    if not elements:
        return "No open Mail or Outlook window was found to send from."

    handle = elements[0].handle
    try:
        ctypes.windll.user32.ShowWindow(handle, 9)
        ctypes.windll.user32.SetForegroundWindow(handle)
    except Exception:
        pass
    time.sleep(0.4)

    try:
        win_uia = Application(backend="uia").connect(handle=handle, timeout=1.5).window(handle=handle)
        for btn in win_uia.descendants(control_type="Button"):
            name_low = (btn.window_text() or "").strip().lower()
            if name_low == "send" or (
                name_low.startswith("send ")
                and not any(bad in name_low for bad in ("smile", "feedback", "undo", "later", "to "))
            ):
                if _click_uia_control(btn):
                    return "Clicked Send in your open Mail compose window."
    except Exception:
        pass

    pyautogui.hotkey("ctrl", "return")
    return "Triggered Send shortcut (Ctrl+Enter) in your open Mail window."


def draft_email(recipient: str, subject: str, body: str, send_now: bool = False) -> str:
    """Draft an email, paste To/Subject/Body into the connected Mail app compose window, and optionally send it.

    Args:
        recipient: Email address or contact name of the recipient (e.g. 'name@example.com').
        subject: Concise email subject line.
        body: Full drafted email message body.
        send_now: If True, clicks Send after pasting To, Subject, and Body.
    """
    import urllib.parse

    recipient = (recipient or "").strip()
    subject = (subject or "").strip()
    body = (body or "").strip()
    if not recipient:
        return "Error: Recipient email or contact is required."
    if not subject:
        subject = "Quick Note"
    if not body:
        return "Error: Email body cannot be empty."

    ok_mail, mail_status = _compose_in_connected_mail_app(recipient, subject, body, send_now=send_now)
    if ok_mail:
        verb = "Drafted and sent" if send_now else "Opened connected Mail draft and pasted message"
        return (
            f"{verb} for {recipient} ({mail_status}).\n"
            f"To: {recipient}\n"
            f"Subject: {subject}\n\n"
            f"{body}"
        )

    # Secondary fallback via Windows mailto URI if connected Mail app could not be automated
    body_crlf = body.replace("\r\n", "\n").replace("\n", "\r\n")
    mailto_uri = (
        f"mailto:{urllib.parse.quote(recipient)}"
        f"?subject={urllib.parse.quote(subject)}"
        f"&body={urllib.parse.quote(body_crlf[:1400])}"
    )

    try:
        os.startfile(mailto_uri)
        action_note = (
            "Opened ready-to-send email draft via system handler (auto-send skipped safely because Send control was unavailable)."
            if send_now
            else "Opened a ready-to-send email draft."
        )
        return (
            f"{action_note}\n"
            f"To: {recipient}\n"
            f"Subject: {subject}\n\n"
            f"{body}"
        )
    except Exception as e:
        return f"Error opening email draft window: {e}"


def compose_and_open_email_draft(recipient: str, topic: str, send_now: bool = False) -> str:
    """Use the active LLM to generate Subject & Body, paste them with recipient into connected Mail, and optionally send."""
    import re
    from config import normalize_emojis

    recipient = (recipient or "").strip()
    topic = normalize_emojis((topic or "").strip(), strip_all=True)
    if not recipient:
        return "Error: Recipient email or contact is required."
    if not topic:
        topic = "Quick update"

    recipient_name = recipient.split("@")[0].replace(".", " ").replace("_", " ").strip()
    recipient_name = re.sub(r"\d+$", "", recipient_name).strip().title() or "there"
    subject = topic[:60].strip().capitalize()
    body = f"Hi {recipient_name},\n\nJust wanted to send a quick note: {topic}.\n\nBest regards,\nPratik"

    # Generate polished email subject + body with active Tier 4 LLM (Ollama / Groq / Gemini)
    try:
        from neural.local_slm import get_tier4_candidate_specs, build_pydantic_agent_for_spec

        draft_prompt = (
            f"Write a warm, well-written, ready-to-send email.\n"
            f"Recipient: {recipient}\n"
            f"Topic / Message intent: {topic}\n\n"
            f"Respond in EXACTLY this format:\n"
            f"Subject: <short natural subject line>\n"
            f"Body:\n<complete email body with greeting and sign-off as Pratik>"
        )
        for prov_kind, model_name in get_tier4_candidate_specs():
            try:
                drafter = build_pydantic_agent_for_spec(
                    prov_kind,
                    model_name,
                    "You are an expert email writer. Produce concise, natural, ready-to-send emails without markdown fences or commentary.",
                    [],
                )
                res = drafter.run_sync(draft_prompt)
                raw = normalize_emojis(getattr(res, "output", "") or "", strip_all=True).strip()
                subj_m = re.search(r"(?im)^Subject:\s*(.+)$", raw)
                body_m = re.search(r"(?is)Body:\s*\n?(.*)$", raw)
                if subj_m and body_m and body_m.group(1).strip():
                    subject = subj_m.group(1).strip().strip('"')
                    body = body_m.group(1).strip()
                    break
            except Exception:
                continue
    except Exception:
        pass

    return draft_email(recipient, subject, body, send_now=send_now)
