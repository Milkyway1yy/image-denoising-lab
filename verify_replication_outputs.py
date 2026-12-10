"""Check saved evidence without retraining or changing frozen model selection."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/lesson_11_replicates'
SEEDS = [2026, 2027, 2028]
SIGMAS = [0, 5, 10, 15, 25, 35, 50, 75]
METHODS = ['input', 'gaussian', 'fixed_raw', 'fixed_cal', 'mixed_raw', 'mixed_cal']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    study = read(OUT / 'study_plan.json')
    for path, digest in study['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    assert sha(ROOT / 'data/manifest.json') == study['manifest_sha256']
    evaluation = read(OUT / 'evaluation_plan.json')
    assert sha(ROOT / 'evaluate_replicates.py') == evaluation['script_sha256']
    assert sha(OUT / 'study_plan.json') == evaluation['study_sha256']
    assert sha(ROOT / 'data/bsd68_manifest.json') == evaluation['data_sha256']['bsd68']
    seal = read(OUT / 'sealed_weights.json')
    assert seal['evaluation_plan_sha256'] == sha(OUT / 'evaluation_plan.json')
    discovery = read(ROOT / 'outputs/lesson_09_long_training/training_audit.json')
    initial_hashes = [discovery['initial_sha256']]
    for seed in [2027, 2028]:
        audit = read(OUT / f'seed_{seed}/training_audit.json')
        assert audit['paired_batches'] == 9000 and audit['patches_per_model'] == 72000
        assert audit['test_images_read'] == 0 and audit['final_reloaded_verified']
        initial_hashes.append(audit['initial_hash'])
        calibration = read(OUT / f'seed_{seed}/bn_calibration/audit.json')
        assert calibration['batches'] == 200 and calibration['gradient_updates'] == 0
        assert calibration['validation_images_used_for_statistics'] == calibration['test_images_read'] == 0
        for changed in calibration['changed_buffers'].values():
            assert changed and all(name.endswith(('running_mean', 'running_var', 'num_batches_tracked')) for name in changed)
    assert len(set(initial_hashes)) == 3
    for seed in SEEDS:
        paths = {'raw': ROOT / 'outputs/lesson_09_long_training/final_pair.pt',
                 'cal': ROOT / 'outputs/lesson_10_bn_calibration/calibrated_pair.pt'} if seed == 2026 else {
                     'raw': OUT / f'seed_{seed}/final_pair.pt',
                     'cal': OUT / f'seed_{seed}/bn_calibration/calibrated_pair.pt'}
        for kind, path in paths.items():
            assert sha(path) == seal['weights'][str(seed)][kind], (seed, kind)
    reference_baselines = {}
    summaries = {}
    examples = {}
    total = 0
    for seed in SEEDS:
        run = OUT / f'seed_{seed}/evaluation'
        metrics = read(run / 'metrics.json')
        assert metrics['weights_and_states_unchanged'] and metrics['rows'] == 5184
        assert metrics['seal_sha256'] == sha(OUT / 'sealed_weights.json')
        with (run / 'per_image.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 5184
        keys = set()
        for row in rows:
            assert int(row['seed']) == seed
            key = (row['split'], int(row['sigma']), row['path'], row['method'])
            assert key not in keys
            keys.add(key)
            mse = float(row['mse'])
            if mse == 0:
                assert key[1] == 0 and key[3] == 'input' and row['psnr_db'] == ''
            else:
                assert math.isfinite(mse) and mse > 0
                assert abs(float(row['psnr_db']) + 10 * math.log10(mse)) < 1e-10
            if row['method'] in ['input', 'gaussian']:
                value = (row['mse'], row['psnr_db'], row['ssim'])
                if seed == 2026:
                    reference_baselines[key] = value
                else:
                    assert value == reference_baselines[key], key
        for split, count in [('val', 40), ('bsd68', 68)]:
            names = {r['path'] for r in rows if r['split'] == split}
            assert len(names) == count
            for sigma in SIGMAS:
                summary = next(r for r in metrics['summary'] if r['split'] == split and r['sigma'] == sigma)
                summaries[seed, split, sigma] = summary
                for method in METHODS:
                    group = [r for r in rows if r['split'] == split and int(r['sigma']) == sigma and r['method'] == method]
                    assert len(group) == count and {r['path'] for r in group} == names
                    for metric in ['psnr_db', 'ssim']:
                        values = [None if r[metric] == '' else float(r[metric]) for r in group]
                        expected = summary[method][metric]
                        if expected is None:
                            assert all(v is None for v in values)
                        else:
                            assert abs(float(np.mean(values)) - expected) < 1e-10
        if seed == 2027:
            for sigma in [5, 25, 75]:
                path = min(r['path'] for r in rows if r['split'] == 'bsd68')
                examples[sigma] = {r['method']: r for r in rows if r['split'] == 'bsd68' and int(r['sigma']) == sigma and r['path'] == path}
        total += len(rows)
    assert total == 15552
    aggregate = read(OUT / 'aggregate_metrics.json')
    for row in aggregate['summary']:
        for method in METHODS:
            for metric in ['psnr_db', 'ssim']:
                values = [summaries[s, row['split'], row['sigma']][method][metric] for s in SEEDS]
                if values[0] is None:
                    assert row[method][metric] is None
                else:
                    assert abs(row[method][metric]['mean'] - np.mean(values)) < 1e-10
                    assert abs(row[method][metric]['sd'] - np.std(values, ddof=1)) < 1e-10
    from lesson_08_final_test import scores
    for sigma, rows in examples.items():
        with np.load(OUT / f'seed_2027/evaluation/bsd68_example_sigma{sigma}.npz') as arrays:
            for method in METHODS:
                measured = scores(arrays['clean'], arrays[method])
                for metric in ['mse', 'psnr_db', 'ssim']:
                    assert abs(measured[metric] - float(rows[method][metric])) < 1e-10
    audit = dict(rows=total, rows_per_seed=5184, validation_images=40, test_images=68,
                 sigmas=SIGMAS, seeds=SEEDS, unique_complete_groups=True,
                 frozen_sources_and_weights_unchanged=True, baselines_identical_across_seeds=True,
                 distinct_initializations_verified=True, new_training_and_calibration_audits_checked=True,
                 per_image_means_and_seed_sd_verified=True, saved_example_metrics_reproduced=True,
                 verifier_sha256=sha(Path(__file__)))
    (OUT / 'completion_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
