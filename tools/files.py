"""
File tools: let the agent read, write, and list files on your computer.

Each tool has two parts:
  1. A SCHEMA dict — this is what gets sent to Claude so it knows the tool
     exists, what it's for, and what arguments to pass.
  2. A plain Python function with the matching logic, returning a string
     that gets fed back to Claude as the tool's result.
"""

from pathlib import Path

READ_FILE_SCHEMA = {
    "name": "read_file",
    "description": "Read the text contents of a file on the local computer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            }
        },
        "required": ["path"],
    },
}

WRITE_FILE_SCHEMA = {
    "name": "write_file",
    "description": (
        "Write text content to a file on the local computer. Creates the "
        "file (and any parent folders) if it doesn't exist, and overwrites "
        "it if it does."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            },
            "content": {
                "type": "string",
                "description": "Text content to write to the file.",
            },
        },
        "required": ["path", "content"],
    },
}

LIST_FILES_SCHEMA = {
    "name": "list_files",
    "description": "List the files and folders inside a directory.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory to list. Defaults to the current directory.",
            }
        },
        "required": [],
    },
}

CREATE_DIRECTORY_SCHEMA = {
    "name": "create_directory",
    "description": "Create a new folder or directory at the specified path, including any intermediate parent folders.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the new directory to create.",
            }
        },
        "required": ["path"],
    },
}

SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Search for files and folders matching a filename pattern or query starting from a root folder.",
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Filename pattern to search for (e.g. '*.py', '*notes*', 'project*'). Uses glob matching.",
            },
            "root_path": {
                "type": "string",
                "description": "The root folder to start searching from. Defaults to the current directory.",
            }
        },
        "required": ["pattern"],
    },
}


def read_file(path: str) -> str:
    """Read the text contents of a file on the local computer.

    Args:
        path: Absolute or relative path to the file.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
        # Keep huge files from blowing up the context window.
        if len(text) > 8_000:
            return text[:8_000] + "\n\n[...truncated, file is longer than 8,000 characters]"
        return text
    except Exception as e:
        return f"Error reading file: {e}"


def write_file(path: str, content: str) -> str:
    """Write text content to a file on the local computer. Creates the file (and any parent folders) if it doesn't exist, and overwrites it if it does.

    Args:
        path: Absolute or relative path to the file.
        content: Text content to write to the file.
    """
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def list_files(path: str = ".") -> str:
    """List the files and folders inside a directory.

    Args:
        path: Directory to list. Defaults to the current directory.
    """
    try:
        entries = sorted(Path(path).iterdir(), key=lambda e: (e.is_file(), e.name.lower()))
        if not entries:
            return "(empty directory)"
        return "\n".join(f"{'[DIR]  ' if e.is_dir() else '[FILE] '}{e.name}" for e in entries)
    except Exception as e:
        return f"Error listing directory: {e}"


def create_directory(path: str) -> str:
    """Create a new folder or directory at the specified path, including intermediate parent folders.

    Args:
        path: Absolute or relative path to the new directory to create.
    """
    try:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        return f"Successfully created directory '{path}'."
    except Exception as e:
        return f"Error creating directory: {e}"


def search_files(pattern: str, root_path: str = ".") -> str:
    """Search for files and folders matching a filename pattern or query starting from a root folder.

    Args:
        pattern: Filename pattern to search for (e.g. '*.py', '*notes*', 'project*'). Uses glob matching.
        root_path: The root folder to start searching from. Defaults to the current directory.
    """
    try:
        root = Path(root_path)
        if not root.exists():
            return f"Error: root path '{root_path}' does not exist."
        
        matches = list(root.rglob(pattern))
        if not matches:
            return f"No files or folders matching '{pattern}' were found in '{root_path}'."
        
        # Limit results to keep context size manageable
        MAX_RESULTS = 50
        results = [str(m) for m in matches[:MAX_RESULTS]]
        if len(matches) > MAX_RESULTS:
            results.append(f"\n[...and {len(matches) - MAX_RESULTS} more matches, truncated]")
        
        return "\n".join(results)
    except Exception as e:
        return f"Error searching files: {e}"