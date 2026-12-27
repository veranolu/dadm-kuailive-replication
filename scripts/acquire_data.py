#!/usr/bin/env python3
"""Acquire and verify the official KuaiLive v1 archive without redistributing it."""
import argparse, hashlib, json, shutil, sys, urllib.request, zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/16565801"
DOI = "https://doi.org/10.5281/zenodo.16565801"
EXPECTED_SIZE = 858240251
EXPECTED_MD5 = "9f0f13950f677a0d9d2224c3e7abb553"


def digest(path, algorithm="md5"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="Private local directory; never a tracked repository path")
    args = ap.parse_args()
    dest = Path(args.dest).expanduser().resolve(); dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "KuaiLive.zip"
    url = "https://zenodo.org/api/records/16565801/files/KuaiLive.zip/content"
    if not archive.exists() or archive.stat().st_size != EXPECTED_SIZE:
        print(f"Downloading official KuaiLive v1 from {url}")
        with urllib.request.urlopen(url, timeout=120) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f, length=8 * 1024 * 1024)
    assert archive.stat().st_size == EXPECTED_SIZE, "Archive size mismatch"
    md5 = digest(archive)
    assert md5 == EXPECTED_MD5, f"Official MD5 mismatch: {md5}"
    sha256 = digest(archive, "sha256")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, "ZIP CRC failure"
        z.extractall(dest / "extracted")
    csvs = sorted((dest / "extracted").rglob("*.csv"))
    manifest = {"dataset": "KuaiLive", "version": "v1", "doi": DOI, "record": RECORD,
                "download": url, "license": "CC BY-NC-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "size_bytes": archive.stat().st_size, "md5": md5, "sha256": sha256,
                "csv_files": [str(p.relative_to(dest / "extracted")) for p in csvs]}
    (dest / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("Locate click.csv, like.csv, comment.csv, gift.csv and user.csv under", dest / "extracted")

if __name__ == "__main__":
    main()
