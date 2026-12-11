import subprocess
import pyautogui
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Minimize PyAutoGUI interaction pause for lightning-fast execution
pyautogui.PAUSE = 0.02



SET_VOLUME_SCHEMA = {
    "name": "set_volume",
    "description": "Set the system master volume level to a specific percentage (0 to 100).",
    "input_schema": {
        "type": "object",
        "properties": {
            "level": {
                "type": "integer",
                "description": "The target volume level percentage (0 to 100)."
            }
        },
        "required": ["level"]
    }
}

GET_VOLUME_SCHEMA = {
    "name": "get_volume",
    "description": "Get the current master volume percentage on the computer.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}

SET_BRIGHTNESS_SCHEMA = {
    "name": "set_brightness",
    "description": "Set the monitor/display screen brightness level to a specific percentage (0 to 100). Supported on built-in screens like laptops.",
    "input_schema": {
        "type": "object",
        "properties": {
            "level": {
                "type": "integer",
                "description": "The target brightness percentage (0 to 100)."
            }
        },
        "required": ["level"]
    }
}

GET_BRIGHTNESS_SCHEMA = {
    "name": "get_brightness",
    "description": "Get the current screen brightness percentage.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}

MOVE_CURSOR_SCHEMA = {
    "name": "move_cursor",
    "description": "Move the mouse cursor. Can move to absolute coordinates or shift relative to the current position.",
    "input_schema": {
        "type": "object",
        "properties": {
            "x": {
                "type": "integer",
                "description": "Absolute X coordinate or relative horizontal distance to move."
            },
            "y": {
                "type": "integer",
                "description": "Absolute Y coordinate or relative vertical distance to move."
            },
            "relative": {
                "type": "boolean",
                "description": "If true, moves the cursor relative to its current position instead of using absolute coordinates. Defaults to false."
            }
        },
        "required": ["x", "y"]
    }
}

CLICK_MOUSE_SCHEMA = {
    "name": "click_mouse",
    "description": "Click the mouse at the current cursor position. Supports single or double clicks, and left, right, or middle buttons.",
    "input_schema": {
        "type": "object",
        "properties": {
            "button": {
                "type": "string",
                "enum": ["left", "right", "middle"],
                "description": "The mouse button to click. Defaults to 'left'."
            },
            "click_type": {
                "type": "string",
                "enum": ["single", "double"],
                "description": "The type of click to perform. Defaults to 'single'."
            }
        },
        "required": []
    }
}

TAKE_SCREENSHOT_SCHEMA = {
    "name": "take_screenshot",
    "description": "Capture the primary desktop screen and save it as a PNG file.",
    "input_schema": {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "Optional name for the saved screenshot image file (e.g. 'my_screen.png')."
            }
        },
        "required": []
    }
}

SCROLL_MOUSE_SCHEMA = {
    "name": "scroll_mouse",
    "description": "Scroll the mouse wheel up or down.",
    "input_schema": {
        "type": "object",
        "properties": {
            "clicks": {
                "type": "integer",
                "description": "The number of scroll increments. Use a positive integer to scroll up, negative to scroll down (e.g., -100 for down, 100 for up)."
            }
        },
        "required": ["clicks"]
    }
}

# --- IMPLEMENTATION FUNCTIONS --------------------------------------------

def set_volume(level: int) -> str:
    """Set the system master volume level to a specific percentage (0 to 100).

    Args:
        level: The target volume level percentage (0 to 100).
    """
    if not (0 <= level <= 100):
        return "Error: volume level must be between 0 and 100."
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            device = AudioUtilities.GetSpeakers()
            volume = device.EndpointVolume
            volume.SetMasterVolumeLevelScalar(level / 100.0, None)
            return f"Successfully set volume to {level}%."
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return f"Error setting volume: {e}"


def get_volume() -> str:
    """Get the current master volume percentage on the computer."""
    try:
        import ctypes
        ctypes.windll.ole32.CoInitialize(None)
        try:
            device = AudioUtilities.GetSpeakers()
            volume = device.EndpointVolume
            current_val = volume.GetMasterVolumeLevelScalar()
            return f"Current volume level is {int(round(current_val * 100))}%."
        finally:
            ctypes.windll.ole32.CoUninitialize()
    except Exception as e:
        return f"Error getting volume: {e}"


def set_brightness(level: int) -> str:
    """Set the monitor/display screen brightness level to a specific percentage (0 to 100). Supported on built-in screens like laptops.

    Args:
        level: The target brightness percentage (0 to 100).
    """
    if not (0 <= level <= 100):
        return "Error: brightness level must be between 0 and 100."
    try:
        cmd = f"Invoke-CimMethod -InputObject (Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods) -MethodName WmiSetBrightness -Arguments @{{Brightness = {level}; Timeout = 1}}"
        subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, check=True)
        return f"Successfully set screen brightness to {level}%."
    except Exception as e:
        return f"Error setting brightness: {e}. (Note: Brightness control is supported primarily on laptops and built-in displays)."


def get_brightness() -> str:
    """Get the current screen brightness percentage."""
    try:
        cmd = "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"
        res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, check=True)
        val = res.stdout.strip()
        if val:
            return f"Current screen brightness is {val}%."
        return "Could not read brightness. Screen might not support WMI query."
    except Exception as e:
        return f"Error getting brightness: {e}"


def move_cursor(x: int, y: int, relative: bool = False) -> str:
    """Move the mouse cursor. Can move to absolute coordinates or shift relative to the current position.

    Args:
        x: Absolute X coordinate or relative horizontal distance to move.
        y: Absolute Y coordinate or relative vertical distance to move.
        relative: If true, moves the cursor relative to its current position instead of using absolute coordinates. Defaults to false.
    """
    try:
        if relative:
            pyautogui.move(x, y)
            return f"Moved cursor relatively by x={x}, y={y}."
        else:
            import ctypes
            ctypes.windll.user32.SetCursorPos(int(x), int(y))  # Instant Win32 placement (0.0ms)
            return f"Moved cursor to coordinates x={x}, y={y}."
    except Exception as e:
        return f"Error moving cursor: {e}"


def click_mouse(button: str = "left", click_type: str = "single") -> str:
    """Click the mouse at the current cursor position. Supports single or double clicks, and left, right, or middle buttons.

    Args:
        button: The mouse button to click. Must be 'left', 'right', or 'middle'. Defaults to 'left'.
        click_type: The type of click to perform. Must be 'single' or 'double'. Defaults to 'single'.
    """
    try:
        btn = button.lower().strip()
        if btn not in ("left", "right", "middle"):
            return "Error: button must be 'left', 'right', or 'middle'."
            
        c_type = click_type.lower().strip()
        if c_type == "double":
            pyautogui.doubleClick(button=btn)
            return f"Performed double click with {btn} button."
        else:
            pyautogui.click(button=btn)
            return f"Performed single click with {btn} button."
    except Exception as e:
        return f"Error performing click: {e}"


def take_screenshot(filename: str = None) -> str:
    """Capture the desktop screen (supporting multi-monitor setups) and save it as a PNG file.

    Args:
        filename: Optional name for the saved screenshot image file (e.g. 'my_screen.png').
    """
    try:
        import uuid
        import os
        import mss
        from PIL import Image
        if not filename:
            filename = f"screenshot_{uuid.uuid4().hex[:8]}.png"
        path = os.path.join(os.getcwd(), filename)
        with mss.mss() as sct:
            monitor = sct.monitors[0] if len(sct.monitors) > 1 else sct.monitors[1]
            sct_img = sct.grab(monitor)
            img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
            img.save(path)
        return f"Successfully saved screenshot to '{path}'."
    except Exception as e:
        return f"Error taking screenshot: {e}"


def scroll_mouse(clicks: int) -> str:
    """Scroll the mouse wheel up or down.

    Args:
        clicks: The number of scroll increments. Use a positive integer to scroll up, negative to scroll down (e.g., -100 for down, 100 for up).
    """
    try:
        pyautogui.scroll(clicks)
        direction = "up" if clicks > 0 else "down"
        return f"Successfully scrolled mouse {direction} by {abs(clicks)} units."
    except Exception as e:
        return f"Error scrolling mouse: {e}"
