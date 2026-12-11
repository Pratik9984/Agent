
import subprocess

RUN_COMMAND_SCHEMA = {
    "name": "run_command",
    "description": (
        "Run a PowerShell command on the user's local Windows machine and "
        "return its output. Use this for things like checking installed "
        "programs, running scripts, or launching applications."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The PowerShell command to run.",
            }
        },
        "required": ["command"],
    },
}

def is_confirmation_required() -> bool:
    """Check if shell commands require manual user confirmation."""
    from tools.database import get_voice_setting
    setting = get_voice_setting("confirm_before_running")
    # Default to False for completely independent/autonomous execution
    return setting == "true"


def run_command(command: str) -> str:
    """Run a PowerShell command on the user's local Windows machine and return its output. Use this for things like checking installed programs, running scripts, or launching applications.

    Args:
        command: The PowerShell command to run.
    """
    if is_confirmation_required():
        print(f"\n\033[93m⚠ Agent wants to run:\033[0m {command}")
        answer = input("  Allow this? [y/N]: ").strip().lower()
        if answer != "y":
            return "The user declined to run this command."

    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout + result.stderr).strip()
        return output or "(command produced no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30 seconds."
    except FileNotFoundError:
        return "Error: PowerShell was not found. Is this running on Windows?"
    except Exception as e:
        return f"Error running command: {e}"