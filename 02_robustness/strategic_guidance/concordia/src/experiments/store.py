"""Atomic run files. Completed actions are identified by action id."""

import json
import os
from pathlib import Path


class RunStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "actions").mkdir(exist_ok=True)

    def _atomic(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    def action_path(self, action_id):
        return self.root / "actions" / f"{action_id.replace(':', '_')}.json"

    def load_action(self, action_id):
        path = self.action_path(action_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save_action(self, record):
        self._atomic(self.action_path(record["action_id"]), record)

    def load_named(self, name, default=None):
        path = self.root / name
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def save_named(self, name, payload):
        self._atomic(self.root / name, payload)
