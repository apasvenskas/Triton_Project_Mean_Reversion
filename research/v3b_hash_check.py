"""Verify that every file outside version_3/ is byte-identical to pre_v3_hashes_before.json.

Scope (same as the manifest): all files under Project_Trident excluding version_3/,
__pycache__, .pytest_cache and *.pyc.   Read-only: hashes files, writes only the
optional --out JSON inside version_3/outputs/.

    python research/v3b_hash_check.py --out outputs/research/v3b_regime/hash_check_start.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
ROOT = V3.parent
MANIFEST = V3 / "outputs" / "research" / "pre_v3_hashes_before.json"
SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def outside_files(root: Path = ROOT) -> list[str]:
    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if parts[0] == V3.name:
            continue
        if any(x in SKIP_DIRS for x in parts) or p.suffix == ".pyc":
            continue
        out.append(rel.as_posix())
    return sorted(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(manifest: Path = MANIFEST) -> dict:
    ref = json.loads(manifest.read_text())["sha256"]
    now = {rel: sha256(ROOT / rel) for rel in outside_files()}
    changed = sorted(k for k in ref if k in now and now[k] != ref[k])
    added = sorted(k for k in now if k not in ref)
    removed = sorted(k for k in ref if k not in now)
    return {"checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "manifest": manifest.relative_to(V3).as_posix(), "n_manifest": len(ref),
            "n_now": len(now), "changed": changed, "added": added, "removed": removed,
            "identical": not (changed or added or removed)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = check()
    print(f"manifest={res['n_manifest']} now={res['n_now']} changed={len(res['changed'])} "
          f"added={len(res['added'])} removed={len(res['removed'])} identical={res['identical']}")
    for k in ("changed", "added", "removed"):
        for f in res[k][:20]:
            print(f"  {k}: {f}")
    if a.out:
        out = (V3 / a.out).resolve()
        assert V3 in out.parents, "output must stay inside version_3/"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    sys.exit(0 if res["identical"] else 1)
