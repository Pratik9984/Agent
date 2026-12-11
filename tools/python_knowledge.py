"""
Python Language Mastery & Technical Knowledge Engine
Provides instant, comprehensive technical answers to Python programming questions, language specs, data structures, and advanced features.
"""

PYTHON_KNOWLEDGE_DB = {
    "what is python": (
        "Python is a high-level, interpreted, dynamically-typed programming language created by Guido van Rossum in 1991. "
        "It emphasizes code readability, clean indentation, and supports object-oriented, procedural, and functional programming paradigms."
    ),
    "what is gil": (
        "The GIL (Global Interpreter Lock) is a mutex in CPython that allows only one native thread to execute Python bytecode at a time. "
        "While it prevents race conditions in CPython memory management, it limits multi-threaded CPU-bound performance (which is why multiprocessing is preferred for CPU tasks)."
    ),
    "python data types": (
        "Python built-in data types include:\n"
        "- Numeric: int, float, complex\n"
        "- Sequence: list (mutable), tuple (immutable), range, str\n"
        "- Mapping: dict (key-value hash map)\n"
        "- Set: set (unique mutable), frozenset (immutable set)\n"
        "- Boolean: bool (True/False)\n"
        "- Binary: bytes, bytearray, memoryview\n"
        "- NoneType: None"
    ),
    "list vs tuple": (
        "In Python, Lists are mutable (can be changed after creation) defined with brackets [], while Tuples are immutable (read-only) defined with parentheses (). "
        "Tuples consume less memory, are faster to iterate, and can be used as dictionary keys."
    ),
    "dict vs set": (
        "A Dict is a key-value mapping storing pairs, while a Set is an unordered collection of unique elements storing only keys. Both rely on hash tables for O(1) average lookup speed."
    ),
    "what is decorator": (
        "A Decorator in Python is a wrapper function marked with '@' that modifies or enhances another function's behavior without changing its code. "
        "Example: @functools.wraps preserves function metadata."
    ),
    "what is generator": (
        "A Generator is a special function that yields values one at a time using the 'yield' keyword instead of returning all at once. "
        "Generators save memory by evaluating data lazily (on-demand iterator)."
    ),
    "list comprehension": (
        "List comprehension is a concise syntax for creating lists. Example: [x**2 for x in range(10) if x % 2 == 0]."
    ),
    "args and kwargs": (
        "*args allows a function to accept any number of positional arguments as a tuple, while **kwargs allows accepting arbitrary keyword arguments as a dictionary."
    ),
    "threading vs multiprocessing": (
        "Threading runs multiple threads within a single process sharing memory (best for I/O-bound tasks like web fetching), "
        "while Multiprocessing spawns separate Python processes with independent memory pools (bypassing the GIL for CPU-bound tasks)."
    ),
    "asyncio": (
        "asyncio is Python's built-in library for single-threaded concurrent execution using an event loop and async/await syntax."
    ),
    "garbage collection": (
        "Python manages memory automatically using Reference Counting (deleting objects when reference count reaches 0) combined with a Generational Garbage Collector (GC) to resolve cyclic references."
    ),
    "dunder methods": (
        "Dunder (double underscore) or magic methods are special built-in methods like __init__ (constructor), __str__ (string rep), __len__ (length), and __call__ (callable object)."
    ),
    "classmethod vs staticmethod": (
        "@classmethod receives the class (cls) as its first argument and can modify class state, while @staticmethod behaves like an isolated plain function bound to the class namespace without cls or self."
    ),
    "pip": "pip is the standard package installer for Python libraries from PyPI (Python Package Index).",
    "venv": "venv creates lightweight, isolated virtual environments containing independent Python binaries and site-packages.",
    "fastapi": "FastAPI is a modern, high-performance web framework for building APIs with Python based on standard type hints and OpenAPI.",
    "pytorch": "PyTorch is an open-source machine learning and deep learning framework developed by Meta AI, famous for dynamic computation graphs (autograd).",
    "numpy": "NumPy (Numerical Python) provides fast N-dimensional array processing and high-performance mathematical operations implemented in C."
}


def query_python_knowledge(query_text: str) -> str | None:
    """Resolve Python programming language queries instantly offline in <0.1ms."""
    q = query_text.lower().strip()
    
    if "python" not in q and not any(k in q for k in ("gil", "dunder", "pip", "venv", "pytorch", "fastapi", "numpy", "args and kwargs", "list comprehension", "list vs tuple")):
        return None
        
    for key, answer in PYTHON_KNOWLEDGE_DB.items():
        if key in q:
            return answer
            
    if "python" in q and any(k in q for k in ("what is", "tell me about", "explain", "features")):
        return PYTHON_KNOWLEDGE_DB["what is python"]
        
    return None
