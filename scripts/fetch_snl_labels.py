#!/usr/bin/env python3
"""Fetch & SHA1-verify all missing SNL Eubank Gate LabelMe JSONs (000002..000901)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMIT = "28a6ee2cff7913d817816c01589e46c862927df0"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def load_blobs(tree_path: Path) -> Dict[str, str]:
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    return {
        Path(item["path"]).stem: item["sha"]
        for item in tree["tree"]
        if item["path"].startswith("data/json/") and item["path"].endswith(".json")
    }


def find_verified(ann_idx: int, blobs: Dict[str, str], search_dirs: List[Path]) -> Path | None:
    key = f"{ann_idx:06d}"
    target_sha = blobs.get(key)
    if not target_sha:
        return None
    for d in search_dirs:
        p = d / f"{key}.json"
        if p.is_file() and git_blob_sha1(p.read_bytes()) == target_sha:
            return p
    return None


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch & verify full SNL LabelMe annotations")
    p.add_argument("--tree", type=Path, default=REPO_ROOT / "runs/snl-eubank-check/jiang-tree.json")
    p.add_argument("--box-labels", type=Path, default=REPO_ROOT / "runs/snl-eubank-check/box-labels.json")
    p.add_argument("--dest-dir", type=Path, default=REPO_ROOT / "runs/snl-causal-study/labels")
    p.add_argument("--prepare-only", action="store_true", help="Only write curl config without downloading")
    args = p.parse_args()

    blobs = load_blobs(args.tree)
    archived = {int(r["annotation_index"]) for r in json.loads(args.box_labels.read_text(encoding="utf-8"))}
    search_dirs = [
        args.dest_dir,
        REPO_ROOT / "runs/snl-causal-study/prospective/labels",
        REPO_ROOT / "runs/snl-eubank-check/factorial-labels",
        REPO_ROOT / "runs/snl-domain-ablation/labels",
    ]
    args.dest_dir.mkdir(parents=True, exist_ok=True)

    missing: List[int] = []
    for idx in range(2, 901):
        if idx in archived:
            continue
        if find_verified(idx, blobs, search_dirs) is None:
            missing.append(idx)

    print(f"[snl-labels] total={len(range(2, 901))} | missing={len(missing)}", flush=True)
    if not missing:
        return 0

    mirrors = (
        f"https://raw.githubusercontent.com/Jiangxb8/Video-SAR/{COMMIT}/data/json",
        f"https://raw.githubusercontent.com/Jiangxb8/Video-SAR/{COMMIT}/data/json",
    )
    cfg_path = args.dest_dir.parent / "full-900-downloads.txt"
    lines = [
        "parallel",
        'parallel-max = "8"',
        "fail",
        "location",
        "silent",
        "show-error",
        'connect-timeout = "15"',
        'max-time = "45"',
    ]
    for idx in missing:
        name = f"{idx:06d}.json"
        mirror = mirrors[idx % 2]
        lines += [f'url = "{mirror}/{name}"', f'output = "{(args.dest_dir / name).as_posix()}"']
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[snl-labels] wrote curl config -> {cfg_path}", flush=True)
    if args.prepare_only:
        return 0

    subprocess.run(["curl.exe", "--config", str(cfg_path)], check=False)

    # Retry any failed files from alternate mirror
    still_missing: List[int] = []
    for idx in missing:
        p_out = args.dest_dir / f"{idx:06d}.json"
        if p_out.is_file() and git_blob_sha1(p_out.read_bytes()) == blobs[f"{idx:06d}"]:
            continue
        if p_out.is_file():
            p_out.unlink()
        still_missing.append(idx)

    if still_missing:
        print(f"[snl-labels] retrying {len(still_missing)} files on alternate mirror ...", flush=True)
        lines2 = lines[:8]
        for idx in still_missing:
            name = f"{idx:06d}.json"
            mirror = mirrors[(idx + 1) % 2]
            lines2 += [f'url = "{mirror}/{name}"', f'output = "{(args.dest_dir / name).as_posix()}"']
        cfg_path.write_text("\n".join(lines2) + "\n", encoding="utf-8")
        subprocess.run(["curl.exe", "--config", str(cfg_path)], check=False)

    final_missing = [idx for idx in missing if find_verified(idx, blobs, [args.dest_dir]) is None]
    print(f"[snl-labels] verified {len(missing) - len(final_missing)}/{len(missing)} newly fetched | remaining={len(final_missing)}")
    return 0 if not final_missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
