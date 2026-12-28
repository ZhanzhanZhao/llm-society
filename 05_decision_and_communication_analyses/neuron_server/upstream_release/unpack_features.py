#!/usr/bin/env python3
"""Decompress the feature files beside this script into the extracted project."""
import argparse
import hashlib
import json
from pathlib import Path
import zstandard as zstd

parser=argparse.ArgumentParser()
parser.add_argument('--project-dir',type=Path,default=Path(__file__).resolve().parent/'paper_neuron_experiments')
args=parser.parse_args()
base=Path(__file__).resolve().parent
report=json.loads((base/'ARCHIVE_REPORT.json').read_text())
out=args.project_dir/'external_data'
out.mkdir(parents=True,exist_ok=True)
for row in report['features']:
    target=out/row['original_file']
    if target.exists() or target.is_symlink():raise SystemExit('Destination already exists: '+str(target))
    temporary=target.with_name(target.name+'.partial')
    digest=hashlib.sha256();total=0
    with (base/row['file']).open('rb') as source, temporary.open('xb') as handle:
        with zstd.ZstdDecompressor().stream_reader(source) as reader:
            while True:
                block=reader.read(8*1024*1024)
                if not block:break
                handle.write(block);digest.update(block);total+=len(block)
    if total!=row['original_bytes'] or digest.hexdigest()!=row['original_sha256']:
        raise SystemExit('Validation failed; partial file retained: '+str(temporary))
    temporary.rename(target)
    print('Verified:',target)
