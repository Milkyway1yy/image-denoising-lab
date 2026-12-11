"""Verify public per-image CSV against aggregate JSON; no weights needed."""

import csv, json, math, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results/replication"
SEEDS = [2026, 2027, 2028]
METHODS = ["input", "gaussian", "fixed_raw", "fixed_cal", "mixed_raw", "mixed_cal"]


def main():
    reports = {
        s: list(csv.DictReader((ROOT / f"seed_{s}/evaluation/per_image.csv").open()))
        for s in SEEDS
    }
    agg = json.loads((ROOT / "aggregate_metrics.json").read_text())
    count = 0
    for seed, rows in reports.items():
        assert len(rows) == 5184
        assert len(
            {(r["split"], r["sigma"], r["path"], r["method"]) for r in rows}
        ) == len(rows)
        for r in rows:
            assert int(r["seed"]) == seed
            mse = float(r["mse"])
            if mse > 0:
                assert abs(float(r["psnr_db"]) + 10 * math.log10(mse)) < 1e-9
            else:
                assert (
                    int(r["sigma"]) == 0 and r["method"] == "input" and not r["psnr_db"]
                )
        count += len(rows)
    for row in agg["summary"]:
        for method in METHODS:
            for metric in ["psnr_db", "ssim"]:
                values = []
                for seed in SEEDS:
                    group = [
                        r
                        for r in reports[seed]
                        if r["split"] == row["split"]
                        and int(r["sigma"]) == row["sigma"]
                        and r["method"] == method
                    ]
                    assert len(group) == (40 if row["split"] == "val" else 68)
                    assert len({r["path"] for r in group}) == len(group)
                    if row[method][metric] is None:
                        assert all(not r[metric] for r in group)
                    else:
                        values.append(statistics.mean(float(r[metric]) for r in group))
                if values:
                    assert (
                        abs(statistics.mean(values) - row[method][metric]["mean"])
                        < 1e-9
                    )
                    assert (
                        abs(statistics.stdev(values) - row[method][metric]["sd"]) < 1e-9
                    )
    print(f"PASS: {count} rows; PSNR, group means and sample SD match.")


if __name__ == "__main__":
    main()
