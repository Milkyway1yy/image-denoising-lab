"""下载官方 Train400 / Set12，校验文件，固定按原图划分的清单。

输入：data/source_metadata/*_listing.json（GitHub 官方 Contents API 清单）。
只下载图片，不执行远端代码。可重复运行，已校验文件会跳过。
"""

import hashlib
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def blob_hash(payload):
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def fetch_one(group, entry):
    name = entry["name"]
    if Path(name).name != name or not name.endswith(".png"):
        raise ValueError(f"Unexpected image name: {name}")
    url = entry["download_url"]
    if not url.startswith("https://raw.githubusercontent.com/cszn/"):
        raise ValueError("Only official cszn image URLs are allowed")
    path = DATA / "raw" / group / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or blob_hash(path.read_bytes()) != entry["sha"]:
        partial = path.with_suffix(".png.partial")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        if blob_hash(partial.read_bytes()) != entry["sha"]:
            raise ValueError(f"Git blob checksum mismatch: {name}")
        partial.replace(path)
    payload = path.read_bytes()
    with Image.open(path) as image:
        gray = image.convert("L")
        pixels = str(gray.size).encode() + gray.tobytes()
        width, height = gray.size
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "source_url": url,
        "git_blob_sha1": entry["sha"],
        "sha256": hashlib.sha256(payload).hexdigest(),
        "gray_pixels_sha256": hashlib.sha256(pixels).hexdigest(),
        "width": width,
        "height": height,
        "source_group": group,
    }


def main():
    jobs = []
    for group, expected in [("train400", 400), ("set12", 12)]:
        entries = json.loads(
            (DATA / "source_metadata" / f"{group}_listing.json").read_text()
        )
        assert len(entries) == expected and all(x["type"] == "file" for x in entries)
        jobs.extend((group, entry) for entry in entries)
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_one, *job) for job in jobs]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 40 == 0 or len(records) == len(jobs):
                print(f"Verified {len(records)}/{len(jobs)} images", flush=True)
    candidates = sorted(
        [x for x in records if x["source_group"] == "train400"], key=lambda x: x["path"]
    )
    random.Random(2026).shuffle(candidates)
    splits = {
        "train": candidates[40:],
        "val": candidates[:40],
        "test": [x for x in records if x["source_group"] == "set12"],
    }
    for entries in splits.values():
        entries.sort(key=lambda x: x["path"])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = {x["gray_pixels_sha256"] for x in splits[a]} & {
            x["gray_pixels_sha256"] for x in splits[b]
        }
        assert not overlap, f"Identical decoded images across splits: {a}, {b}"
    assert all(min(x["height"], x["width"]) >= 40 for x in records)
    manifest = {
        "split_seed": 2026,
        "protocol": "custom learning split: 360 Train400 train, 40 Train400 val, Set12 test",
        "not_original_paper_protocol": True,
        "duplicate_check": "no identical decoded grayscale images across splits; not a near-duplicate or scene-identity audit",
        "sources": {
            "train400": "https://github.com/cszn/DnCNN/tree/master/TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400",
            "set12": "https://github.com/cszn/KAIR/tree/master/testsets/set12",
        },
        "splits": splits,
    }
    destination = DATA / "manifest.json"
    rendered = json.dumps(manifest, indent=2)
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise RuntimeError(
            "Existing manifest differs; refusing to silently change the dataset split"
        )
    destination.write_text(rendered, encoding="utf-8")
    print(
        json.dumps(
            {
                "counts": {k: len(v) for k, v in splits.items()},
                "downloaded_bytes": sum(
                    (ROOT / x["path"]).stat().st_size for x in records
                ),
                "manifest": str(destination),
                "cross_split_exact_duplicates": 0,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
