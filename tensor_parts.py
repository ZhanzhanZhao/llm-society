"""Upload one verified neuron feature archive in parts or rejoin downloaded parts.

The upload command uses the authenticated GitHub CLI with an *existing* release.
It does not create or publish a release, replace mismatches, or read login secrets.
The plan and join commands are fully offline. Python 3.8 or later.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

# Compressed sizes and digests, from ARCHIVE_REPORT.json and SHA256SUMS.
DATA = {
    "dataset_qwen3.pt.zst":
        (2789607368, "98efc75511c6dd9c1e3800a54b2fcb5bfcf78eb0f5d598942ac163c5586732fc"),
    "token_dataset_social_stream_200_qwen3.pt.zst":
        (7727559286, "aa30392ecdb4b1f7a7cfd53ffca1c24be2ce421fa865f75e375f57fb57fd6af4"),
}
PART_SIZE = 1 << 30
BUFFER = 4 << 20
RESERVE = 1 << 30


def parts(name):
    size = DATA[name][0]
    for i, start in enumerate(range(0, size, PART_SIZE), 1):
        yield f"{name}.part{i:03d}", min(PART_SIZE, size - start)


def transfer(inp, size, digest, out=None):
    part_hash = hashlib.sha256()
    while size:
        buf = inp.read(min(size, BUFFER))
        if not buf:
            raise ValueError("Short read from " + str(inp.name))
        digest.update(buf)
        part_hash.update(buf)
        if out is not None:
            out.write(buf)
        size -= len(buf)
    return part_hash.hexdigest()


def ensure_space(folder, required):
    if shutil.disk_usage(folder).free < required + RESERVE:
        raise ValueError(f"Insufficient free space in {folder}. Need {required + RESERVE:,} bytes including reserve.")


def join(name, directory, output):
    size, expected = DATA[name]
    output.mkdir(parents=True, exist_ok=True)
    final = output / name
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    for part, count in parts(name):
        file = directory / part
        if not file.is_file() or file.stat().st_size != count:
            raise ValueError(f"Missing or wrong-sized part: {file}")
    ensure_space(output, size)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=output) as work:
        tmp = Path(work) / name
        with tmp.open("xb") as dest:
            for part, count in parts(name):
                with (directory / part).open("rb") as inp:
                    transfer(inp, count, digest, dest)
        if digest.hexdigest() != expected:
            raise ValueError("Combined SHA-256 mismatch. No archive created.")
        if final.exists() or final.is_symlink():
            raise FileExistsError(final)
        tmp.rename(final)
    print(f"Verified {final}  {expected}")


def github(args, *params):
    env = dict(os.environ, GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1")
    response = subprocess.check_output([args.gh, *params], env=env)
    return json.loads(response) if response.strip() else None


def uploaded_assets(args, release_id):
    assets = {}
    page = 1
    while True:
        rows = github(args, "api", f"repos/{args.repo}/releases/{release_id}/assets?per_page=100&page={page}")
        for item in rows:
            assets[item["name"]] = item
        if len(rows) < 100:
            return assets
        page += 1


def verify_asset(asset, name, size, digest):
    if (asset.get("size") != size or asset.get("state") != "uploaded"
            or asset.get("digest") != "sha256:" + digest):
        raise ValueError(f"Unable to verify {name} on GitHub. Existing assets have not been replaced.")


def upload(args):
    file = args.source
    name = file.name
    if name not in DATA or not file.is_file() or file.is_symlink():
        raise ValueError("Expected one of the two original compressed Qwen3 feature files.")
    size, expected = DATA[name]
    info = file.stat()
    if info.st_size != size:
        raise ValueError(f"{name} has an unexpected size.")
    cloud = (getattr(info, "st_blocks", 1) == 0 or
             (sys.platform == "darwin" and getattr(info, "st_flags", 0) & 0x40000000))
    if cloud and not args.allow_hydrate:
        raise ValueError("Cloud placeholder detected. Download it first or explicitly allow hydration.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
        raise ValueError("Set --repo OWNER/REPOSITORY.")
    if not args.tag or args.tag.startswith("-"):
        raise ValueError("Invalid release tag.")
    scratch = args.scratch
    if cloud:
        same_fs = file.stat().st_dev == scratch.stat().st_dev
        ensure_space(file.parent, size + (PART_SIZE if same_fs else 0))
    ensure_space(scratch, PART_SIZE)
    release = github(args, "release", "view", args.tag, "--repo", args.repo,
                     "--json", "databaseId,isDraft,tagName")
    if release["tagName"] != args.tag or (not release["isDraft"] and not args.allow_published):
        raise ValueError("Use the exact draft tag or explicitly allow uploading to a published release.")
    release_id = int(release["databaseId"])
    assets = uploaded_assets(args, release_id)
    with file.open("rb") as inp:
        print(f"Verifying {name} before uploading any bytes...", flush=True)
        digest = hashlib.sha256()
        hashes = {part: transfer(inp, count, digest) for part, count in parts(name)}
        if inp.read(1) or digest.hexdigest() != expected:
            raise ValueError("Source SHA-256 mismatch. No assets uploaded.")
        for part, count in parts(name):
            if part in assets:
                verify_asset(assets[part], part, count, hashes[part])
        inp.seek(0)
        for part, count in parts(name):
            if part in assets:
                inp.seek(count, 1)
                print(f"Already verified {part}", flush=True)
                continue
            ensure_space(scratch, count)
            with tempfile.TemporaryDirectory(dir=scratch) as work:
                tmp = Path(work) / part
                with tmp.open("xb") as dest:
                    actual = transfer(inp, count, hashlib.sha256(), dest)
                if actual != hashes[part]:
                    raise ValueError("Source changed while reading. Stopped before uploading this part.")
                print(f"Uploading {part} ({count:,} bytes)", flush=True)
                subprocess.run([args.gh, "release", "upload", args.tag, str(tmp),
                                "--repo", args.repo], check=True)
                assets = uploaded_assets(args, release_id)
                verify_asset(assets.get(part, {}), part, count, actual)
                print(f"Verified {part}  {actual}", flush=True)
    print(f"All parts verified for {name}  {expected}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    commands.add_parser("plan", help="Print asset names and sizes without reading any files.")
    reconstruct = commands.add_parser("join", help="Rebuild and verify a compressed file offline.")
    reconstruct.add_argument("name", choices=DATA)
    reconstruct.add_argument("--parts", type=Path, default=Path("."))
    reconstruct.add_argument("--out", type=Path, default=Path("."))
    send = commands.add_parser("upload", help="Upload one full verified source file in parts.")
    send.add_argument("source", type=Path)
    send.add_argument("--repo", required=True)
    send.add_argument("--tag", required=True)
    send.add_argument("--gh", default="gh", help="Path to GitHub CLI.")
    send.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    send.add_argument("--allow-hydrate", action="store_true", help="Allow a local cloud placeholder to download.")
    send.add_argument("--allow-published", action="store_true", help="Allow new assets on an already published release.")
    args = p.parse_args()
    if args.operation == "join":
        join(args.name, args.parts, args.out)
    elif args.operation == "upload":
        upload(args)
    else:
        for name, (size, digest) in DATA.items():
            print(name, size, digest)
            for part, count in parts(name):
                print(" ", part, count)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
