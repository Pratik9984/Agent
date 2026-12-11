import subprocess
from pathlib import Path
import pyautogui

# Set PyAutoGUI pause to 0.0 for zero-latency C-kernel event execution
pyautogui.PAUSE = 0.0


OPEN_VSCODE_SCHEMA = {
    "name": "open_in_vscode",
    "description": "Open a file or directory in VS Code editor.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file or directory.",
            }
        },
        "required": ["path"],
    },
}

EDIT_FILE_REPLACE_SCHEMA = {
    "name": "edit_file_replace",
    "description": (
        "Make a search-and-replace edit to an existing file. This is safer than "
        "rewriting the whole file. Specify the exact target text block to search "
        "for and the replacement text block."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            },
            "old_content": {
                "type": "string",
                "description": "The exact string block in the file to be replaced.",
            },
            "new_content": {
                "type": "string",
                "description": "The replacement string block.",
            },
        },
        "required": ["path", "old_content", "new_content"],
    },
}

GUI_TYPE_TEXT_SCHEMA = {
    "name": "gui_type_text",
    "description": (
        "Type text directly at the current active cursor position on the computer "
        "(e.g., inside an open editor or browser input)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to type.",
            },
            "press_enter": {
                "type": "boolean",
                "description": "Whether to press Enter after typing the text. Defaults to false.",
            },
        },
        "required": ["text"],
    },
}

GUI_PRESS_KEYS_SCHEMA = {
    "name": "gui_press_keys",
    "description": (
        "Press a key or key combination (hotkey) on the keyboard (e.g. to save a file, "
        "copy, paste, or trigger shortcuts)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "keys": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "A list of keys to press together as a hotkey combination (e.g. ['ctrl', 's'], "
                    "['ctrl', 'c']) or a single key (e.g., ['enter'], ['tab'], ['f5'])."
                ),
            }
        },
        "required": ["keys"],
    },
}


def open_in_vscode(path: str) -> str:
    """Open a file or directory in VS Code editor.

    Args:
        path: Absolute or relative path to the file or directory.
    """
    p = Path(path).resolve()
    try:
        # Runs the system 'code' command to open in VS Code.
        # shell=True is useful on Windows to find it in PATH.
        subprocess.Popen(f'code "{p}"', shell=True)
        return f"Successfully opened {path} in VS Code."
    except Exception as e:
        return f"Error opening VS Code: {e}. Make sure VS Code is installed and 'code' is in your PATH."


def edit_file_replace(path: str, old_content: str, new_content: str) -> str:
    """Make a search-and-replace edit to an existing file. This is safer than rewriting the whole file. Specify the exact target text block to search for and the replacement text block.

    Args:
        path: Absolute or relative path to the file.
        old_content: The exact string block in the file to be replaced.
        new_content: The replacement string block.
    """
    p = Path(path)
    if not p.exists():
        return f"Error: file '{path}' does not exist."

    try:
        content = p.read_text(encoding="utf-8")
        
        # Verify the target string is in the file
        occurrences = content.count(old_content)
        if occurrences == 0:
            return (
                f"Error: Target block 'old_content' not found in file. "
                "Make sure your spelling, formatting, and indentation match exactly."
            )
        elif occurrences > 1:
            return (
                f"Error: Target block 'old_content' is ambiguous and matches {occurrences} times. "
                "Please specify a larger/more unique block of code around it."
            )

        updated_content = content.replace(old_content, new_content, 1)
        p.write_text(updated_content, encoding="utf-8")
        return f"Successfully updated '{path}': replaced 1 occurrence."
    except Exception as e:
        return f"Error modifying file: {e}"


def gui_type_text(text: str, press_enter: bool = False) -> str:
    """Type text directly at the current active cursor position on the computer (e.g., inside an open editor or browser input).

    Args:
        text: The text to type.
        press_enter: Whether to press Enter after typing the text. Defaults to false.
    """
    try:
        pyautogui.write(text, interval=0.0)
        if press_enter:
            pyautogui.press("enter")
        return f"Typed: '{text}'"
    except Exception as e:
        return f"Error typing text via GUI: {e}"


def gui_press_keys(keys: list[str]) -> str:
    """Press a key or key combination (hotkey) on the keyboard (e.g. to save a file, copy, paste, or trigger shortcuts).

    Args:
        keys: A list of keys to press together as a hotkey combination (e.g. ['ctrl', 's'], ['ctrl', 'c']) or a single key (e.g., ['enter'], ['tab'], ['f5']).
    """
    try:
        if not keys:
            return "Error: no keys specified."
        
        # Strip and convert to lowercase for safety
        keys_clean = [k.strip().lower() for k in keys]
        
        if len(keys_clean) > 1:
            pyautogui.hotkey(*keys_clean)
            return f"Pressed key combination: {' + '.join(keys_clean)}"
        else:
            pyautogui.press(keys_clean[0])
            return f"Pressed key: {keys_clean[0]}"
    except Exception as e:
        return f"Error pressing keys via GUI: {e}"
