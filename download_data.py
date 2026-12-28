"""Download verified study assets into this checkout. Python 3.9+, no dependencies."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/ZhanzhanZhao/llm-society/releases/download/data-v1/"
DATA = json.loads((ROOT / "DATASETS.json").read_text(encoding="utf-8"))
CHUNK = 1024 * 1024


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(CHUNK), b""):
            h.update(buf)
    return h.hexdigest()


def safe_path(name):
    path = ROOT / name
    if path.is_symlink() or ROOT not in path.resolve().parents:
        raise ValueError(f"Unsafe destination {name}")
    return path


def fetch(name, size, sha, target, local):
    target.parent.mkdir(exist_ok=True, parents=True)
    if local:
        source = local / name
        if not source.is_file() or source.stat().st_size != size or checksum(source) != sha:
            raise ValueError(f"Local asset failed verification: {name}")
        return source
    partial = target.with_name(target.name + ".part")
    if partial.is_symlink():
        raise ValueError("Refusing to write through a link")
    for attempt in range(4):
        try:
            pos = partial.stat().st_size if partial.exists() else 0
            if pos >= size:
                pos = 0
            req = Request(URL + name, headers={"Range": f"bytes={pos}-"} if pos else {})
            with urlopen(req, timeout=150) as res:
                mode = "ab" if pos and res.status == 206 else "wb"
                with partial.open(mode) as dst:
                    shutil.copyfileobj(res, dst, CHUNK)
            if partial.stat().st_size == size and checksum(partial) == sha:
                return partial
            raise IOError(f"Size or SHA-256 mismatch for {name}")
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def install(name, item, verify, local):
    paths = item["files"] if "files" in item else {item["path"]: item["sha256"]}
    missing = {}
    for path, sha in paths.items():
        dest = safe_path(path)
        if dest.exists():
            if checksum(dest) != sha:
                raise ValueError(f"Existing file differs, leaving it unchanged: {path}")
        else:
            missing[path] = dest
    if not missing:
        print("Verified", name)
        return
    if verify:
        raise ValueError(f"Missing {len(missing)} file(s) for {name}")
    print("Installing", name, flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp) / name if "files" in item else next(iter(missing.values()))
        src = fetch(name, item["size"], item["sha256"], target, local)
        if "files" not in item:
            if local:
                with src.open("rb") as f, target.open("xb") as g:
                    shutil.copyfileobj(f, g, CHUNK)
            else:
                os.replace(src, target)
            return
        with ZipFile(src) as bundle:
            if set(bundle.namelist()) != set(paths):
                raise ValueError(f"Unexpected contents in {name}")
            for path, dest in missing.items():
                dest.parent.mkdir(exist_ok=True, parents=True)
                extracted = Path(tmp) / "item"
                with bundle.open(path) as f, extracted.open("wb") as g:
                    shutil.copyfileobj(f, g, CHUNK)
                if checksum(extracted) != paths[path]:
                    raise ValueError(f"SHA-256 mismatch for {path}")
                os.replace(extracted, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="Section codes 01 to 05. Defaults to all.")
    parser.add_argument("--list", action="store_true", help="Show available files and sizes")
    parser.add_argument("--verify", action="store_true", help="Verify installed data only")
    parser.add_argument("--from-dir", type=Path, help="Use previously downloaded assets")
    args = parser.parse_args()
    groups = set(args.groups or ["01","02","03","04","05"])
    if groups - {"01","02","03","04","05"}:
        parser.error("Specify section numbers from 01 to 05")
    for name, item in DATA.items():
        group = (item["path"] if "path" in item else next(iter(item["files"])))[:2]
        if group in groups:
            if args.list:
                print(group, name, f"{item['size'] / 1e6:.2f} MB")
            else:
                install(name, item, args.verify, args.from_dir)


if __name__ == "__main__":
    main()
