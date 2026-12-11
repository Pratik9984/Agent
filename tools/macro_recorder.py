import os
import json
import time
import pyautogui
from tools.vision import _win32_move_and_click

MACROS_DIR = os.path.join(os.getcwd(), "macros")
os.makedirs(MACROS_DIR, exist_ok=True)

# --- SCHEMAS -------------------------------------------------------------

RECORD_MACRO_SCHEMA = {
    "name": "record_macro",
    "description": "Save a new named desktop GUI macro workflow step sequence (clicks, typing, hotkeys, delays) to a JSON recipe file.",
    "input_schema": {
        "type": "object",
        "properties": {
            "macro_name": {
                "type": "string",
                "description": "Unique identifier name for the macro (e.g. 'morning_setup', 'open_email').",
            },
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["click", "type", "hotkey", "delay", "app"],
                            "description": "The type of action to perform.",
                        },
                        "x": {"type": "integer", "description": "X coordinate for click action."},
                        "y": {"type": "integer", "description": "Y coordinate for click action."},
                        "text": {"type": "string", "description": "Text to type or app command to run."},
                        "keys": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of keys for hotkey action (e.g. ['ctrl', 's']).",
                        },
                        "seconds": {"type": "number", "description": "Pause duration in seconds for delay action."},
                    },
                    "required": ["action"],
                },
                "description": "Sequential list of step objects to execute.",
            }
        },
        "required": ["macro_name", "steps"],
    },
}

PLAY_MACRO_SCHEMA = {
    "name": "play_macro",
    "description": "Execute a previously recorded desktop GUI macro workflow recipe by name.",
    "input_schema": {
        "type": "object",
        "properties": {
            "macro_name": {
                "type": "string",
                "description": "The name of the macro workflow recipe to execute.",
            }
        },
        "required": ["macro_name"],
    },
}

LIST_MACROS_SCHEMA = {
    "name": "list_macros",
    "description": "List all recorded desktop GUI macro workflow recipes saved on the system.",
    "input_schema": {
        "type": "object",
        "properties": {},
    },
}

# --- IMPLEMENTATIONS -----------------------------------------------------

def record_macro(macro_name: str, steps: list) -> str:
    """Save a list of GUI step actions into a named JSON macro file in macros/ directory.

    Args:
        macro_name: Unique name for the macro.
        steps: List of step dictionaries.
    """
    clean_name = macro_name.strip().lower().replace(" ", "_")
    if not clean_name:
        return "Error: Macro name cannot be empty."
    if not steps:
        return "Error: Macro steps list cannot be empty."
        
    path = os.path.join(MACROS_DIR, f"{clean_name}.json")
    try:
        data = {
            "macro_name": clean_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "steps": steps
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return f"Successfully recorded macro '{clean_name}' with {len(steps)} steps."
    except Exception as e:
        return f"Error recording macro: {e}"


def play_macro(macro_name: str) -> str:
    """Read a macro JSON recipe and execute its actions sequentially.

    Args:
        macro_name: The name of the macro to execute.
    """
    clean_name = macro_name.strip().lower().replace(" ", "_")
    path = os.path.join(MACROS_DIR, f"{clean_name}.json")
    if not os.path.exists(path):
        return f"Error: Macro recipe '{clean_name}' was not found."
        
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        steps = data.get("steps", [])
        if not steps:
            return f"Macro '{clean_name}' contains no steps."
            
        executed_count = 0
        from config import is_cancel_requested
        for step in steps:
            if is_cancel_requested():
                return f"Macro '{clean_name}' execution cancelled by user after {executed_count} steps."
            action = step.get("action", "").lower()
            if action == "click":
                x = step.get("x", 0)
                y = step.get("y", 0)
                _win32_move_and_click(x, y)
            elif action == "type":
                txt = step.get("text", "")
                if txt:
                    pyautogui.write(txt, interval=0.0)
            elif action == "hotkey":
                keys = step.get("keys", [])
                if keys:
                    pyautogui.hotkey(*keys)
            elif action == "delay":
                secs = float(step.get("seconds", 0.5))
                time.sleep(secs)
            elif action == "app":
                cmd = step.get("text", "")
                if cmd:
                    import subprocess
                    subprocess.Popen(cmd, shell=True)
            executed_count += 1
            
        return f"Successfully executed macro '{clean_name}' ({executed_count} steps completed)."
    except Exception as e:
        return f"Error playing macro '{clean_name}': {e}"


def list_macros() -> str:
    """List all saved macro JSON recipes in the macros/ directory."""
    try:
        if not os.path.exists(MACROS_DIR):
            return "No macros have been recorded yet."
            
        files = [f[:-5] for f in os.listdir(MACROS_DIR) if f.endswith(".json")]
        if not files:
            return "No macros have been recorded yet."
            
        return "Saved Desktop Macro Workflows:\n" + "\n".join(f"- {m}" for m in files)
    except Exception as e:
        return f"Error listing macros: {e}"
