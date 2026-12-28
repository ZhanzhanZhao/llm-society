"""Load secrets from the environment or an untracked local file."""

import os
from pathlib import Path


def load_local_env(path):
    file_path = Path(path)
    if not file_path.exists():
        return
    for line in file_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_setting(env_name, fallback=None):
    value = os.environ.get(env_name) or fallback
    if not value:
        raise RuntimeError(
            f"{env_name} is not set. Put it in the environment or secrets/local.env."
        )
    return value
