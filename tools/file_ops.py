import os
import shutil
from pathlib import Path

def copy_file(src: str, dst: str) -> str:
    """Copy a file or directory to a target destination.

    Args:
        src: The path to the source file or directory to copy.
        dst: The target destination path.
    """
    try:
        s = Path(src)
        if not s.exists():
            return f"Error: source path '{src}' does not exist."
        if s.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return f"Successfully copied directory '{src}' to '{dst}'."
        else:
            
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return f"Successfully copied file '{src}' to '{dst}'."
    except Exception as e:
        return f"Error copying file/directory: {e}"


def move_file(src: str, dst: str) -> str:
    """Move or rename a file or directory to a target destination.

    Args:
        src: The path to the source file or directory to move/rename.
        dst: The target destination path.
    """
    try:
        s = Path(src)
        if not s.exists():
            return f"Error: source path '{src}' does not exist."
        # Ensure parent directories of destination exist
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dst)
        return f"Successfully moved '{src}' to '{dst}'."
    except Exception as e:
        return f"Error moving file/directory: {e}"


TRASH_DIR = Path(os.getcwd()) / ".trash_backup"

def delete_file(path: str) -> str:
    """Safely move a specified file or directory to .trash_backup folder before removal.

    Args:
        path: The path to the file or directory to delete.
    """
    try:
        p = Path(path)
        if not p.exists():
            return f"Error: path '{path}' does not exist."
            
        TRASH_DIR.mkdir(parents=True, exist_ok=True)
        import time
        timestamp = int(time.time())
        trash_target = TRASH_DIR / f"{timestamp}_{p.name}"
        
        shutil.move(str(p), str(trash_target))
        return f"Successfully moved '{path}' to trash backup safety folder (.trash_backup/{trash_target.name})."
    except Exception as e:
        return f"Error deleting file/directory: {e}"
