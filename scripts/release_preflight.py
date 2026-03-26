#!/usr/bin/env python3
"""Preflight checks for multi-machine transfer and demo readiness.

Usage examples:
  python scripts/release_preflight.py --profile training
  python scripts/release_preflight.py --profile office
  python scripts/release_preflight.py --profile showcase
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "Data" / "ISL_CSLRT_Corpus"
FRAMES_ROOT = DATA_ROOT / "Frames_Sentence_Level"
RELEASE_DIR = REPO_ROOT / "artifacts" / "releases"


def _status(ok: bool, message: str) -> int:
    mark = "OK" if ok else "FAIL"
    print(f"[{mark}] {message}")
    return 0 if ok else 1


def check_python() -> int:
    v = sys.version_info
    # MediaPipe solutions support is most stable on 3.10/3.11.
    ok = (v.major, v.minor) in {(3, 10), (3, 11)}
    return _status(ok, f"Python version is {v.major}.{v.minor}.{v.micro} (required: 3.10 or 3.11)")


def check_requirements_lock() -> int:
    lock = REPO_ROOT / "requirements-lock.txt"
    return _status(lock.exists(), "requirements-lock.txt exists")


def check_frames_dataset() -> int:
    if not FRAMES_ROOT.exists():
        return _status(False, f"Dataset frames folder exists: {FRAMES_ROOT}")

    sentence_dirs = [p for p in FRAMES_ROOT.iterdir() if p.is_dir()]
    signer_dirs = 0
    for sdir in sentence_dirs[:50]:
        signer_dirs += len([p for p in sdir.iterdir() if p.is_dir()])

    ok = len(sentence_dirs) > 0 and signer_dirs > 0
    return _status(ok, f"Dataset looks valid (sentences={len(sentence_dirs)}, sampled signer_dirs={signer_dirs})")


def check_release_dir() -> int:
    return _status(RELEASE_DIR.exists(), f"Release artifact directory exists: {RELEASE_DIR}")


def check_release_models() -> int:
    if not RELEASE_DIR.exists():
        return _status(False, "Release artifact directory is missing")

    candidates = list(RELEASE_DIR.glob("*.pt")) + list(RELEASE_DIR.glob("*.ts"))
    return _status(len(candidates) > 0, f"At least one release model exists in {RELEASE_DIR}")


def check_windows_hint() -> int:
    is_windows = platform.system().lower().startswith("win")
    if is_windows:
        return _status(True, "Running on Windows (target showcase platform)")
    return _status(True, "Not running on Windows (this is fine for non-showcase machines)")


def check_release_manifest() -> int:
    manifest = RELEASE_DIR / "release_manifest.json"
    if not manifest.exists():
        return _status(False, f"Release manifest exists: {manifest}")
    try:
        json.loads(manifest.read_text(encoding="utf-8"))
        return _status(True, f"Release manifest is valid JSON: {manifest}")
    except json.JSONDecodeError:
        return _status(False, f"Release manifest is invalid JSON: {manifest}")


def run(profile: str) -> int:
    failures = 0
    failures += check_python()
    failures += check_requirements_lock()
    failures += check_release_dir()

    if profile == "training":
        failures += check_frames_dataset()
    elif profile in {"office", "showcase"}:
        failures += check_release_models()
        failures += check_release_manifest()

    if profile == "showcase":
        failures += check_windows_hint()

    print("\nSummary:")
    if failures == 0:
        print("All preflight checks passed.")
    else:
        print(f"{failures} check(s) failed. Fix the failed items before training/demo.")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight checks for project transfer/deployment")
    parser.add_argument(
        "--profile",
        choices=["training", "office", "showcase"],
        default="showcase",
        help="Machine profile to validate",
    )
    args = parser.parse_args()
    return run(args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
