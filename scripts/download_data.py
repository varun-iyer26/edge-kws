#!/usr/bin/env python
"""Download, verify, extract, and inventory Speech Commands v0.02.

Usage: download_data.py --dest DIR --manifest PATH [--url URL]

The archive is fetched with curl (resumable), its size and SHA-256 are
computed here and recorded as measured, and the extracted tree is scanned so
the manifest lists every word's clip count and every background-noise file.
Nothing is asserted that this script did not measure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf

from kws.data import NOISE_DIR, TARGET_WORDS, save_json, scan_dataset
from kws.utils import sha256_file

CANONICAL_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
LICENSE = "CC BY 4.0"
LICENSE_SOURCE = (
    "Warden 2018, arXiv:1804.03209, section on licensing: 'this dataset has been "
    "released under the Creative Commons BY 4.0 license'"
)
PUBLISHED_SIZE = "TensorFlow Datasets catalog lists 'Download size: 2.37 GiB' for speech_commands"


def redact_user(path: str | Path) -> str:
    user = os.environ.get("USER")
    s = str(path)
    return s.replace(f"/{user}/", "/$USER/") if user else s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", required=True, help="directory for the archive and extracted tree")
    ap.add_argument("--manifest", required=True, help="where to write data_manifest.json")
    ap.add_argument("--url", default=CANONICAL_URL)
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / Path(args.url).name
    root = dest / archive.name.replace(".tar.gz", "")

    if not archive.exists():
        print(f"downloading {args.url} -> {archive}", flush=True)
        cmd = [
            "curl",
            "-L",
            "--fail",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "-C",
            "-",
            "-o",
            str(archive),
            args.url,
        ]
        subprocess.run(cmd, check=True)
    size = archive.stat().st_size
    print(f"archive bytes: {size}", flush=True)
    digest = sha256_file(archive)
    print(f"archive sha256: {digest}", flush=True)

    if not (root / "testing_list.txt").exists():
        root.mkdir(parents=True, exist_ok=True)
        print(f"extracting to {root}", flush=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(root)], check=True)

    clips, noise_files = scan_dataset(root)
    word_counts: dict[str, int] = {}
    split_counts = {"train": 0, "validation": 0, "test": 0}
    for c in clips:
        word_counts[c.word] = word_counts.get(c.word, 0) + 1
        split_counts[c.split] += 1
    noise = {}
    for name in noise_files:
        info = sf.info(root / NOISE_DIR / name)
        noise[name] = {
            "frames": int(info.frames),
            "seconds": round(info.frames / info.samplerate, 3),
            "samplerate": int(info.samplerate),
        }
    manifest = {
        "dataset": "Google Speech Commands",
        "version": "0.02",
        "subset": False,
        "url": args.url,
        "archive": archive.name,
        "archive_bytes": size,
        "archive_sha256": digest,
        "published_size_note": PUBLISHED_SIZE,
        "license": LICENSE,
        "license_source": LICENSE_SOURCE,
        "downloaded_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "extracted_root": redact_user(root),
        "n_clips": len(clips),
        "n_words": len(word_counts),
        "target_words": TARGET_WORDS,
        "clips_by_list_file": split_counts,
        "word_counts": dict(sorted(word_counts.items())),
        "background_noise": noise,
        "files_in_root": sorted(p.name for p in root.iterdir() if p.is_file()),
    }
    save_json(manifest, args.manifest)
    print(f"manifest written to {args.manifest}: {len(clips)} clips, {len(word_counts)} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
