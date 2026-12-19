"""Replay uncached CostModel decisions from both archived GPU suites on the CPU."""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pstats
import resource
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = 'c9050f2faef01facda3a4e7fdb0b61a49d8b1d29'
PASSES = 40


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def workload():
    from bench.calibrate import shape
    rows, shape_free = [], 0
    for path in sorted((ROOT / 'results').rglob('results.json')):
        report = json.loads(path.read_text())
        if 'case' not in report:
            shape_free += 1
            continue
        # Include recorded shapes even for methods that failed on the GPU.
        case = report['case']
        l2 = report['cuda_driver']['l2_cache_size_bytes'] / 2**20
        rows.append([case['op'], *shape(case), l2])
    if len(rows) != 3913 or shape_free != 1:
        raise ValueError('expected a full checkout of the original GPU reports')
    return rows


def measure(folder, profile):
    sys.path.insert(0, str(folder / 'python'))
    from ragged.selection import CostModel

    cases = [tuple(x) for x in json.loads((folder / 'shapes.json').read_text())]
    choose = CostModel.load().choose
    expected = [choose(*row) for row in cases]
    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(4):
            outputs = [choose(*row) for row in cases]
        profiler.disable()
        if outputs != expected:
            raise ValueError('profile output mismatch')
        stats = pstats.Stats(profiler)
        top = sorted(stats.stats.items(), key=lambda item: -item[1][2])[:16]
        return dict(profile=True, digest=digest(expected), self_pct={
            f'{Path(path).name}:{line}:{name}': round(100 * val[2] / stats.total_tt, 3)
            for (path, line, name), val in top})
    durations = []
    elapsed = cpu = 0
    for _ in range(PASSES):
        results = []
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        for row in cases:
            t = time.perf_counter_ns()
            out = choose(*row)
            durations.append(time.perf_counter_ns() - t)
            results.append(out)
        elapsed += time.perf_counter_ns() - start
        cpu += time.process_time_ns() - before
        if results != expected:
            raise ValueError('decision or prediction differs')
    if [choose(*row) for row in cases] != expected:
        raise ValueError('cooldown differs')
    durations.sort()
    return dict(choices_s=len(durations) * 1e9 / elapsed, elapsed_ns=elapsed, cpu_ns=cpu,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                latency_us=[durations[math.ceil(p * len(durations) / 100) - 1] / 1000
                            for p in (50, 95, 99, 99.9)], digest=digest(expected),
                counts={name: sum(output[0] == name for output in expected)
                        for name in ('classified', 'naive')})


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-only', action='store_true')
    parser.add_argument('--before', default=BASE)
    parser.add_argument('--after', default='HEAD')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--profile', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(args.worker, args.profile)))
        return
    cases = workload()
    refs = [git('rev-parse', '--verify', args.before + '^{commit}').decode().strip()]
    if not args.before_only:
        refs.append(git('rev-parse', '--verify', args.after + '^{commit}').decode().strip())
    print(json.dumps(dict(revisions=refs, platform=platform.platform(), python=sys.version,
                          affinity=sorted(os.sched_getaffinity(0)), passes=PASSES,
                          shapes=len(cases), inputs=digest(cases))), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folders = []
        for arm, ref in enumerate(refs):
            folder = Path(tmp) / str(arm)
            folder.mkdir()
            archive = git('archive', ref, 'python/ragged')
            subprocess.run(['tar', '-xf', '-', '-C', folder], input=archive, check=True)
            (folder / 'shapes.json').write_text(json.dumps(cases))
            folders.append(folder)
        expected = None
        for pair in range(-1, 1 if args.before_only else 6):
            order = list(range(len(refs)))
            if pair % 2:
                order.reverse()
            for arm in order:
                cmd = [sys.executable, '-m', 'bench.bench_selection', '--worker', folders[arm]]
                if pair < 0:
                    cmd.append('--profile')
                row = json.loads(subprocess.check_output(cmd, env=dict(os.environ, PYTHONHASHSEED='0')))
                if expected and expected != row['digest']:
                    raise ValueError('differential mismatch')
                expected = row['digest']
                print(json.dumps(dict(arm=arm, pair=pair, **row)), flush=True)


if __name__ == '__main__':
    main()
