"""Download and SHA-256 verify trained model weights & quick-verify score bundle
from GitHub Releases for AI CUP 2026 TEAM_10967 (aicup2026-SolarPanel).

Usage:
    python download_weights.py --bundle quick-verify   # ~6.4 MB (CPU 10s bit-exact verify)
    python download_weights.py --bundle infer          # ~2.13 GB (23 trained full checkpoints)
    python download_weights.py --bundle all            # Both bundles
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

REPO_SLUG = "leezr2002/aicup2026-SolarPanel"
RELEASE_TAG = "v1.0.0"

ASSETS = {
    "v52_scores_bundle.tar.gz": {
        "bundles": ("quick-verify", "all"),
        "bytes": 6362100,
        "sha256": "c809c0553c9c508cd62392d9bcedf89bf1386c151e8d67d0604c087b2f1ee2bc",
    },
    "weights_stage1_geo.tar": {
        "bundles": ("infer", "all"),
        "bytes": 401760000,
        "sha256": "775bc51954aee02d160294555791e30e83005e9f7d4b56b32642e8945cb67697",
    },
    "weights_stage3_eo_v5.tar": {
        "bundles": ("infer", "all"),
        "bytes": 390290000,
        "sha256": "2d4ab69c00b7f3aa85e60e2fddd498e5e266c0d20184731b0c54181bfe0d591d",
    },
    "weights_stage4_ir_v2v3v5.tar": {
        "bundles": ("infer", "all"),
        "bytes": 1336660000,
        "sha256": "bfa9fd5a8e34a86c5d971142e91b463692164d81ba9254ebc145d620f5e63605",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_asset(filename: str, dst: Path, repo: str, tag: str) -> None:
    if dst.is_file() and sha256_file(dst) == ASSETS[filename]["sha256"]:
        print(f"[SKIP] {filename} already downloaded and SHA-256 verified.", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Try gh CLI first (handles both private and public repos smoothly)
    if shutil.which("gh"):
        cmd = ["gh", "release", "download", tag, "--repo", repo, "--pattern", filename, "--dir", str(dst.parent), "--clobber"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dst.is_file():
            return
    # Standard public HTTPS download (supports optional GITHUB_TOKEN env var)
    url = f"https://github.com/{repo}/releases/download/{tag}/{filename}"
    print(f"[DOWNLOAD] {url} -> {dst}", flush=True)
    req = urllib.request.Request(url)
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req) as resp, dst.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download & verify TEAM_10967 trained weights from GitHub Releases.")
    ap.add_argument("--bundle", choices=("quick-verify", "infer", "all"), default="infer")
    ap.add_argument("--repo", default=REPO_SLUG)
    ap.add_argument("--tag", default=RELEASE_TAG)
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    arc_dir = out_dir / "_archives"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [fn for fn, meta in ASSETS.items() if args.bundle in meta["bundles"]]
    for fn in targets:
        arc_path = arc_dir / fn
        download_asset(fn, arc_path, args.repo, args.tag)
        got = sha256_file(arc_path)
        exp = ASSETS[fn]["sha256"]
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {fn}: got={got}, expected={exp}")
        print(f"[VERIFIED] {fn} (sha256={got[:16]}...)", flush=True)
        mode = "r:gz" if fn.endswith(".gz") else "r"
        with tarfile.open(arc_path, mode) as tf:
            tf.extractall(out_dir)
        print(f"[EXTRACTED] {fn} -> {out_dir}", flush=True)
        if not args.keep_archives:
            arc_path.unlink(missing_ok=True)

    if not args.keep_archives and arc_dir.is_dir() and not any(arc_dir.iterdir()):
        arc_dir.rmdir()
    print(f"\nAll requested assets ({args.bundle}) ready under {out_dir}!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
