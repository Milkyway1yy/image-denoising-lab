"""Continue the frozen study without changing its training/evaluation rules.

Waits for already-running trainers, resumes idle unfinished trainers, then seals
all weights before evaluation. A pipeline lock prevents duplicate supervisors.
"""
import datetime
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/lesson_11_replicates'
SEEDS = [2026, 2027, 2028]


def status(stage, **details):
    record = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  stage=stage, **details)
    path = OUT / 'pipeline_status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(path)
    print(json.dumps(record), flush=True)


def busy(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return False


def launch(script, arguments, log_name):
    with (OUT / log_name).open('a') as log:
        log.write(f'\nStarted {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n')
        log.flush()
        return subprocess.Popen([sys.executable, '-u', str(ROOT / script), *arguments],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def check_children(children):
    for seed, child in children.items():
        code = child.poll()
        if code is not None and code != 0:
            raise RuntimeError(f'Worker {seed} failed with exit code {code}; inspect pipeline log.')


def trained(seed):
    run = OUT / f'seed_{seed}'
    return all((run / name).exists() for name in [
        'final_pair.pt', 'training_audit.json', 'bn_calibration/calibrated_pair.pt',
        'bn_calibration/audit.json'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status('training', note='Waiting for active trainers or resuming saved states.')
            children = {}
            while not all(trained(s) for s in [2027, 2028]):
                check_children(children)
                for seed in [2027, 2028]:
                    if trained(seed) or busy(OUT / f'seed_{seed}/run.lock'):
                        continue
                    if seed in children and children[seed].poll() is None:
                        continue
                    children[seed] = launch('lesson_11_replicates.py', ['train', '--seed', str(seed)],
                                            f'pipeline_train_{seed}.log')
                    print(f'Resumed trainer {seed}, PID {children[seed].pid}', flush=True)
                time.sleep(10)
            check_children(children)
            status('sealing')
            seal = launch('evaluate_replicates.py', ['seal'], 'pipeline_seal.log')
            if seal.wait() != 0:
                raise RuntimeError('Weight sealing failed; evaluation was not started.')
            status('evaluation', seeds=SEEDS)
            children = {}
            while not all((OUT / f'seed_{s}/evaluation/metrics.json').exists() for s in SEEDS):
                check_children(children)
                for seed in SEEDS:
                    run = OUT / f'seed_{seed}/evaluation'
                    if (run / 'metrics.json').exists() or busy(run / 'run.lock'):
                        continue
                    if seed in children and children[seed].poll() is None:
                        continue
                    children[seed] = launch('evaluate_replicates.py', ['run', '--seed', str(seed)],
                                            f'pipeline_evaluate_{seed}.log')
                    print(f'Started evaluator {seed}, PID {children[seed].pid}', flush=True)
                time.sleep(10)
            check_children(children)
            status('reporting')
            report = launch('report_replicates.py', [], 'pipeline_report.log')
            if report.wait() != 0:
                raise RuntimeError('Report generation failed.')
            status('complete', report=str(ROOT / 'REPLICATION_REPORT.md'))
        except Exception as error:
            status('failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
