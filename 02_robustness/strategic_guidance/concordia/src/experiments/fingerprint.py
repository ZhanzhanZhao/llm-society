"""Identity of the decision protocol. Resume refuses a different fingerprint."""

import hashlib
import json

from experiments.paths import project_root


def protocol_fingerprint(spec):
    root = project_root()
    digest = hashlib.sha256()
    paths = sorted((root / "prompts").glob("*.txt"))
    if spec.get("prompt_file") and root / spec["prompt_file"] not in paths:
        paths.append(root / spec["prompt_file"])
    paths.extend(sorted((root / "src").rglob("*.py")))
    paths.extend(sorted((root / "scripts").glob("*.py")))
    paths.extend(root / name for name in ("requirements.txt", "pyproject.toml"))
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    digest.update(json.dumps(spec, ensure_ascii=False, sort_keys=True, default=str).encode())
    return digest.hexdigest()
