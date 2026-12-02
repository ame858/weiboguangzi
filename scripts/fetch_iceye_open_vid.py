#!/usr/bin/env python3
"""Fetch unseen open-access ICEYE Dwell VID-COG (.mp4 + .json) Video-SAR scenes.

Downloads strictly from ICEYE's public CC-BY-4.0 AWS Open Data STAC catalog
(no credentials required), skipping scene prefixes reserved for training or
already cached under ``runs/snl-causal-study/external-sar/iceye-open``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTIONS = (
    "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/collections/iceye-sar-dwell-precise.json",
    "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/collections/iceye-sar-dwell-fine.json",
    "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/collections/iceye-sar-dwell.json",
)
TRAIN_OR_CACHED_PREFIXES = {
    "ICEYE_9G3MZC",
    "ICEYE_9XJ64F",
    "ICEYE_GCVEE1",
    "ICEYE_6MC5KR",
    "ICEYE_6QE022",
    "ICEYE_THKXTW",
    "ICEYE_U14ZW3",
}


def _fetch_json(url: str, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "VideoSAR-Fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dst: Path, timeout: float = 120.0, retries: int = 3) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VideoSAR-Fetcher/1.0"})
            total = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
            tmp.replace(dst)
            return total
        except Exception as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                break
    raise RuntimeError(f"Failed downloading {url} after {retries} retries: {last_exc}")


def _inspect_item(item_url: str, mode_name: str) -> Optional[dict]:
    try:
        item = _fetch_json(item_url, timeout=15.0)
    except Exception:
        return None
    assets = item.get("assets", {})
    vid_mp4 = assets.get("vid-mp4", {}).get("href")
    vid_json = assets.get("vid-json", {}).get("href")
    if not vid_mp4:
        return None
    stem = Path(urllib.parse.urlparse(vid_mp4).path).stem
    prefix = "_".join(stem.split("_")[:2])
    if prefix in TRAIN_OR_CACHED_PREFIXES:
        return None
    return {
        "mode": mode_name,
        "item_id": item.get("id", stem),
        "prefix": prefix,
        "stem": stem,
        "vid_mp4": vid_mp4,
        "vid_json": vid_json,
        "datetime": item.get("properties", {}).get("datetime"),
        "centroid": item.get("properties", {}).get("proj:centroid"),
        "platform": item.get("properties", {}).get("platform"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Download unseen ICEYE Dwell VID-COG Video-SAR scenes")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "iceye_open_vid")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--scan-per-collection", type=int, default=18)
    args = p.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: List[Tuple[str, str]] = []
    seen_stems = set()
    for col_url in COLLECTIONS:
        mode_name = Path(urllib.parse.urlparse(col_url).path).stem.replace("iceye-sar-", "")
        col = _fetch_json(col_url)
        hrefs = [
            urllib.parse.urljoin(col_url, l["href"])
            for l in col.get("links", [])
            if l.get("rel") == "item"
        ]
        # Sample evenly across the collection to capture diverse locations
        step = max(1, len(hrefs) // max(args.scan_per_collection, 1))
        sampled = hrefs[::step][: args.scan_per_collection]
        for h in sampled:
            candidates.append((mode_name, h))

    print(f"[fetch-iceye] inspecting {len(candidates)} candidate STAC items ...", flush=True)
    found: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_inspect_item, url, mode) for mode, url in candidates]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            if rec is None or rec["prefix"] in seen_stems:
                continue
            seen_stems.add(rec["prefix"])
            found.append(rec)

    # Prefer dwell-precise & dwell-fine first, deterministic order
    mode_rank = {"dwell-precise": 0, "dwell-fine": 1, "dwell": 2}
    found.sort(key=lambda r: (mode_rank.get(r["mode"], 9), r["stem"]))
    selected = found[: args.limit]
    print(f"[fetch-iceye] selected {len(selected)} unseen VID-COG scenes (from {len(found)} unique available)", flush=True)

    manifest: List[dict] = []
    for rec in selected:
        mp4_path = out_dir / f"{rec['stem']}.mp4"
        json_path = out_dir / f"{rec['stem']}.json"
        if not mp4_path.is_file() or mp4_path.stat().st_size < 1024:
            n_bytes = _download_file(rec["vid_mp4"], mp4_path)
        else:
            n_bytes = mp4_path.stat().st_size
        if rec["vid_json"] and not json_path.is_file():
            try:
                _download_file(rec["vid_json"], json_path)
            except Exception:
                pass

        cap = cv2.VideoCapture(str(mp4_path))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        rec_out = {
            **rec,
            "local_mp4": mp4_path.name,
            "size_bytes": int(n_bytes),
            "frames": n_frames,
            "width": w,
            "height": h,
        }
        manifest.append(rec_out)
        print(
            f"  + {rec['stem']} [{rec['mode']} | {rec.get('platform')}] "
            f"{w}x{h} x {n_frames}f ({n_bytes / 1024 / 1024:.2f} MB) centroid={rec.get('centroid')}",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[fetch-iceye] saved manifest -> {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
