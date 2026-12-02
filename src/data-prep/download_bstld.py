#!/usr/bin/env python3
"""List, and on request download, the Bosch Small Traffic Lights Dataset files from Zenodo.

Default is a dry run: it only prints file names, sizes and the license. Nothing is downloaded until you
pass --files NAME [NAME ...] together with --yes. The archives are large (train_rgb is about 6 GB).
The dataset is released for NON-COMMERCIAL use only.

Not yet run against Zenodo from this repo: if the API answer has another shape the script says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import common

RECORD = "12706046"
API = f"https://zenodo.org/api/records/{RECORD}"


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def list_files() -> list[dict]:
    rec = get_json(API)
    entries = rec.get("files")
    if not isinstance(entries, list):  # newer Zenodo answer: files behind a separate endpoint
        entries = get_json(API + "/files").get("entries", [])
    files = []
    for f in entries:
        links = f.get("links", {})
        files.append({
            "name": f.get("key") or f.get("filename"),
            "size": f.get("size"),
            "md5": (f.get("checksum") or "").replace("md5:", ""),
            "url": links.get("self") or links.get("content") or links.get("download"),
        })
    if not files or not all(f["name"] and f["url"] for f in files):
        sys.exit("unexpected Zenodo API answer; download the files by hand from https://zenodo.org/records/" + RECORD)
    return files


def download(f: dict, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f["name"]
    md5 = hashlib.md5()
    done = 0
    with urllib.request.urlopen(f["url"], timeout=60) as r, out.open("wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            if f["size"]:
                print(f"\r  {f['name']}: {done / f['size']:6.1%}", end="", flush=True)
    print()
    if f["md5"] and md5.hexdigest() != f["md5"]:
        sys.exit(f"md5 mismatch for {out}: expected {f['md5']}, got {md5.hexdigest()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=common.DATA_DIR / "raw" / "bstld")
    ap.add_argument("--files", nargs="*", default=[], help="file names to download (see the dry-run list)")
    ap.add_argument("--yes", action="store_true", help="confirm the download of --files")
    ap.add_argument("--unzip", action="store_true", help="extract each archive after the md5 check")
    args = ap.parse_args()

    try:
        files = list_files()
    except OSError as e:  # URLError, timeouts, proxy refusals
        sys.exit(f"cannot reach Zenodo ({e}); download the files by hand from https://zenodo.org/records/{RECORD}")
    print(f"Zenodo record {RECORD} (non-commercial license):")
    for f in files:
        print(f"  {f['name']:36s} {(f['size'] or 0) / 1e6:10.1f} MB")
    if not args.files:
        print("\nDry run. To download: --files <name> ... --yes")
        return
    wanted = {f["name"]: f for f in files}
    unknown = [n for n in args.files if n not in wanted]
    if unknown:
        sys.exit(f"unknown file(s): {unknown}")
    total = sum(wanted[n]["size"] or 0 for n in args.files)
    print(f"\nSelected: {args.files} ({total / 1e9:.2f} GB) -> {args.dest}")
    if not args.yes:
        sys.exit("add --yes to start the download")
    for n in args.files:
        path = download(wanted[n], args.dest)
        if args.unzip and path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                z.extractall(args.dest)
            print(f"  extracted {path.name}")


if __name__ == "__main__":
    main()
