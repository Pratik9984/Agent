from voice import speak

SPEAK_SCHEMA = {
    "name": "speak",
    "description": "Speak a text string aloud to the user using text-to-speech. This is helpful for giving quick status updates, notifications, or announcing completion of tasks.",
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text content to be spoken aloud.",
            }
        },
        "required": ["text"],
    },
}


def speak_tool(text: str) -> str:
    """Speak a text string aloud to the user using text-to-speech. This is helpful for giving quick status updates, notifications, or announcing completion of tasks.

    Args:
        text: The text content to be spoken aloud.
    """
    try:
        speak(text)
        return f"Successfully spoke: '{text}'"
    except Exception as e:
        return f"Error using speak tool: {e}"
