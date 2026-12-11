"""从作者清单下载BSD68；独立清单，不改变此前训练/验证/Set12划分。"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from prepare_natural_data import fetch_one

ROOT = Path(__file__).resolve().parent


def main():
    listing = ROOT / "data/source_metadata/bsd68_listing.json"
    entries = json.loads(listing.read_text())
    assert len(entries) == 68 and all(x["type"] == "file" for x in entries)
    assert len({x["name"] for x in entries}) == 68
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_one, "bsd68", entry) for entry in entries]
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda x: x["path"])
    old = json.loads((ROOT / "data/manifest.json").read_text())
    overlaps = {}
    for split, records in old["splits"].items():
        overlaps[split] = sorted(
            {r["gray_pixels_sha256"] for r in rows}
            & {r["gray_pixels_sha256"] for r in records}
        )
        assert not overlaps[split], (split, overlaps[split])
    assert len({r["gray_pixels_sha256"] for r in rows}) == 68
    manifest = {
        "dataset": "BSD68",
        "count": 68,
        "source": "https://github.com/cszn/DnCNN/tree/master/testsets/BSD68",
        "source_listing_sha256": hashlib.sha256(listing.read_bytes()).hexdigest(),
        "records": rows,
        "exact_decoded_overlap_with_previous_splits": overlaps,
        "audit_limit": "No identical full grayscale image across splits; no near-duplicate, crop-identity or scene-identity audit",
        "use": "held-out evaluation after training protocol fixed; never used for training or calibration",
    }
    path = ROOT / "data/bsd68_manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        path.write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                "images": 68,
                "bytes": sum((ROOT / r["path"]).stat().st_size for r in rows),
                "exact_overlaps": overlaps,
                "manifest": str(path),
            }
        )
    )


if __name__ == "__main__":
    main()
