import os
import sys
import subprocess
import ast

SCRATCH_DIR = os.path.join(os.getcwd(), "scratch")
os.makedirs(SCRATCH_DIR, exist_ok=True)

FORBIDDEN_IMPORTS = {"os", "subprocess", "sys", "shutil", "importlib", "ctypes", "socket", "urllib"}
FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile"}


def validate_ast_safety(code_str: str) -> tuple[bool, str]:
    """Inspect Python code AST prior to execution to block dangerous imports and system calls."""
    try:
        parsed_ast = ast.parse(code_str)
    except SyntaxError as syn_err:
        return False, f"Syntax Error in code snippet: {syn_err}"
        
    for node in ast.walk(parsed_ast):
        # 1. Check Import statements (e.g. import os, import subprocess)
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_IMPORTS:
                    return False, f"Security Violation: Import of module '{alias.name}' is forbidden in sandbox."
                    
        # 2. Check ImportFrom statements (e.g. from os import system)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg in FORBIDDEN_IMPORTS:
                    return False, f"Security Violation: Import from module '{node.module}' is forbidden in sandbox."
                    
        # 3. Check Function Calls (e.g. eval(), exec(), __import__())
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    return False, f"Security Violation: Function call '{node.func.id}()' is forbidden in sandbox."
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in ("system", "popen", "rmtree"):
                    return False, f"Security Violation: Dangerous method call '{node.func.attr}()' is forbidden in sandbox."
                    
    return True, "Code AST is clean."


RUN_PYTHON_CODE_SCHEMA = {
    "name": "run_python_code",
    "description": "Execute a block of Python code safely in a scratch environment and return stdout/stderr logs. Useful for calculations, data processing, or automated file manipulation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "The executable Python script block.",
            }
        },
        "required": ["code"],
    },
}


def run_python_code(code: str) -> str:
    """Execute Python code in a controlled scratch execution environment after AST safety validation.

    Args:
        code: The Python script code to execute.
    """
    code = code.strip()
    if not code:
        return "Error: Python code block cannot be empty."
        
    # AST Static Security Check
    is_safe, msg = validate_ast_safety(code)
    if not is_safe:
        return f"Error: [AST Security Sandbox] {msg}"
        
    script_path = os.path.join(SCRATCH_DIR, "temp_code_run.py")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
            
        res = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=5.0
        )
        
        output = []
        if res.stdout and res.stdout.strip():
            output.append(f"STDOUT:\n{res.stdout.strip()}")
        if res.stderr and res.stderr.strip():
            output.append(f"STDERR:\n{res.stderr.strip()}")
            
        if not output:
            return "Code executed successfully with no output."
        return "\n\n".join(output)
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out after 5.0 seconds."
    except Exception as e:
        return f"Error executing Python code: {e}"
    finally:
        try:
            if os.path.exists(script_path):
                os.remove(script_path)
        except Exception:
            pass

