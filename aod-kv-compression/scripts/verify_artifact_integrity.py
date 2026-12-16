#!/usr/bin/env python3
"""Portable zero-Git SHA-256 integrity verifier for the public AOD KV-compression artifact.

Verifies every file recorded in ARTIFACT_MANIFEST.json (including all immutable raw GPU JSONs
pinned from baseline commit e5a13ef97ba6af263b636ee04dffb7a292113812) and optionally runs the
CPU-only mathematical, protocol, and packed-cache verification checks.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def verify_manifest() -> tuple[int, int, int]:
    manifest_path = ROOT / "ARTIFACT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["files"]
    n_ok = 0
    n_e5_all = 0
    n_e5_json = 0
    for item in entries:
        rel = item["path"]
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing artifact file: {rel}")
        data = p.read_bytes()
        digest = sha256(data).hexdigest()
        if len(data) != item["bytes"] or digest != item["sha256"]:
            raise ValueError(
                f"SHA-256/size mismatch for {rel}: expected ({item['bytes']}, {item['sha256']}), "
                f"got ({len(data)}, {digest})"
            )
        n_ok += 1
        if item.get("matches_e5a13ef_raw_gpu_baseline"):
            n_e5_all += 1
            if rel.startswith("output/") and rel.endswith(".json"):
                n_e5_json += 1
    return n_ok, n_e5_all, n_e5_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify public AOD KV-compression artifact integrity.")
    parser.add_argument("--run-checks", action="store_true", help="Also run theory, P0/P1, and packed_cache tests.")
    args = parser.parse_args()

    n_ok, n_e5_all, n_e5_json = verify_manifest()
    print(
        f"ARTIFACT INTEGRITY PASSED: {n_ok}/{n_ok} files verified "
        f"({n_e5_all} verbatim e5a13ef baseline files, including {n_e5_json} immutable baseline output JSONs)."
    )

    if args.run_checks:
        py = sys.executable
        env = dict(**__import__("os").environ, PYTHONPATH=str(ROOT / "src"))
        cmds = [
            [py, "-B", str(ROOT / "scripts/verify_theory.py"), "--seed", "20261207", "--out", "/tmp/pub4_theory_check.json"],
            [py, "-B", str(ROOT / "scripts/verify_pub3_protocol_and_math.py"), "--out", "/tmp/pub4_proto_check.json"],
            [py, "-B", str(ROOT / "scripts/verify_pub4_complete.py"), "--out", "/tmp/pub4_complete_check.json"],
            [py, "-B", str(ROOT / "scripts/verify_presubmission_audit.py"), "--out", "/tmp/pub4_presub_check.json"],
            [py, "-B", str(ROOT / "scripts/analyze_final_consolidation.py"), "--out-dir", "/tmp/pub4_consol_check"],
            [py, "-B", "-m", "cast3.packed_cache"],
        ]
        for cmd in cmds:
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        print("ALL STANDALONE CHECKS PASSED.")


if __name__ == "__main__":
    main()
