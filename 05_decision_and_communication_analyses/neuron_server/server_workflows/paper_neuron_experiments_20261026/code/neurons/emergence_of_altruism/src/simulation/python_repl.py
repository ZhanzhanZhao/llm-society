from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from typing import Any, Dict


DEFAULT_MAX_CODE_CHARS = 1500
DEFAULT_MAX_OUTPUT_CHARS = 1200


def _contains_unsafe_tokens(code: str) -> bool:
    lowered = code.lower()
    blocked_tokens = [
        "import ",
        "__import__",
        "open(",
        "exec(",
        "eval(",
        "compile(",
        "globals(",
        "locals(",
        "input(",
        "breakpoint(",
        "os.",
        "sys.",
        "subprocess",
        "socket",
        "pathlib",
        "shutil",
        "threading",
        "__",
    ]
    return any(token in lowered for token in blocked_tokens)


def run_python_repl(
    code: str,
    *,
    timeout_ms: int = 1500,
    max_code_chars: int = DEFAULT_MAX_CODE_CHARS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> Dict[str, Any]:
    if not isinstance(code, str):
        return {"ok": False, "error": "code must be a string"}
    if len(code) > int(max_code_chars):
        return {"ok": False, "error": f"code too long (>{max_code_chars} chars)"}
    if _contains_unsafe_tokens(code):
        return {"ok": False, "error": "unsafe code pattern blocked by policy"}

    wrapped = textwrap.dedent(
        f"""
        import json
        import math
        import traceback

        allowed_builtins = {{
            "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range,
            "enumerate": enumerate, "sorted": sorted, "round": round, "pow": pow,
            "print": print, "int": int, "float": float, "str": str, "bool": bool,
            "list": list, "dict": dict, "set": set, "tuple": tuple, "zip": zip,
            "all": all, "any": any
        }}
        safe_globals = {{"__builtins__": allowed_builtins, "math": math}}
        safe_locals = {{}}
        user_code = {json.dumps(code)}
        try:
            exec(user_code, safe_globals, safe_locals)
        except Exception:
            traceback.print_exc()
        """
    )

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", wrapped],
            capture_output=True,
            text=True,
            timeout=max(float(timeout_ms) / 1000.0, 0.1),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"execution timeout ({timeout_ms} ms)"}
    except Exception as exc:
        return {"ok": False, "error": f"repl runtime error: {exc}"}

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if len(stdout) > max_output_chars:
        stdout = stdout[:max_output_chars] + "...(truncated)"
    if len(stderr) > max_output_chars:
        stderr = stderr[:max_output_chars] + "...(truncated)"

    ok = completed.returncode == 0 and not stderr
    return {
        "ok": ok,
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": completed.returncode,
    }
