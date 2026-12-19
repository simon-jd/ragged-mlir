# CPU schedule selection on archived ragged inputs

An uncached call to `CostModel.choose` returns a schedule and both predicted
latencies. This benchmark times that entire decision. Runtime cache hits,
compilation and CUDA execution are outside its scope.

| Revision | Decisions/s | P50 / P95 / P99 / P99.9 (µs) | CPU ms per arm | Process peak KiB |
| --- | ---: | --- | ---: | ---: |
| `c9050f2faef01facda3a4e7fdb0b61a49d8b1d29` | 220,903 | 3.963 / 4.492 / 6.378 / 31.096 | 708.68 | 42,166 |
| `d94d2b1e2087cef83458b4141ce0fe63f6252a90` | 320,859 | 2.611 / 3.026 / 4.509 / 25.934 | 487.93 | 42,166 |
| Relative change | +45.2% | −34.1% / −32.6% / −29.3% / −16.6% | −31.2% | 0% |

## Workload and uncertainty

Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic, Intel Core i9-13900K, CPU 28,
CPython 3.12.15 (Clang 23.1.3), default optimization, hash seed zero.
One thread uses every archived report with a shape, including 120 failed
runs whose input metadata is intact. One of 3,914 files has no case.
The 3,913 calls include sum, max and softmax, both observed device L2
capacities (6 and 72 MiB), and all archived repetitions. Each arm warms one
pass, times 40 complete passes (156,520 calls), then cools down with one more.
The timer includes output collection for throughput. Nearest-rank per-call
percentiles and throughput are medians of 12 runs per arm, with two sets of
six alternating AB/BA pairs in fresh interpreters.

The final revision won 11 of 12 throughput pairs. The two-sided sign test
gives p = 0.0063 assuming independent pairs. Throughput sample CV was 33.4%
before and 23.8% after on this shared host, with one 0.62× reversal. Both
batches are included. Peak RSS is the process high-water mark including
test data and retained outputs. Individual timings include clock overhead.

## Profile and changes

A separate cProfile pass on the original code assigned 19.8% exclusive time
to `predict`, 15.7% to features, 15.1% to `sum`, 13.0% to its generator,
14.4% to `choose` itself and 8.9% to reporting with `round`. Both schedules
rebuilt identical length, skew and memory terms. Computing them once per
decision at `6bbf54087f6bef12a53b0588e2be84f43950a3ce` moved the median
from 233k to 262k decisions/s, winning four of six pairs. That change alone
was inconclusive. Its profile still attributed 33.3% to the generator and
sum. Feeding the original ordered products via `map(mul, ...)` kept Python's
float summation and reduced interpreter overhead. The isolated second step
also won four of six pairs. The table measures both changes together.

No shape is cached by the benchmark. The selector still rounds both display
values after the comparison, and the final profile spends 32.1% in
`choose` itself and 15.1% in rounding. Repeated shapes in the runtime can
already hit its existing decision cache, so workloads dominated by hits
should see little benefit.

## Correctness and reproduction

Every pass matched all 2,498 classified and 1,415 naive choices and both
displayed predictions. Independent tests cover 4,096 seeded inputs across
model versions, empty rows, L2 overrides and one-ULP decisions on either
side of a tie. Refitting on the original main and heldout records reproduced
the shipped model exactly. CPU tests passed 1,094 cases with 121 skipped
for optional native/compiler/device dependencies. No new GPU timing was
collected.

With a full clone, CPython 3.12 and the host-test dependencies from CI, run
the paired benchmark from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 28 python -m bench.bench_selection --after d94d2b1e2087cef83458b4141ce0fe63f6252a90
```

Run twice for 12 pairs. [Raw records](results/selection-host/) include
`s2.jsonl` and `c9050f2.jsonl` for those two batches, `s1.jsonl` for the
first step and `6bbf540.jsonl` for the second. Use `--before` and `--after`
to isolate either step. The extra validation commands were

```sh
python -m pytest -q
python -m bench.calibrate fit results/bench/runs --groups main heldout --output /tmp/ragged-refit.json
python -m bench.calibrate evaluate results/bench/runs --group heldout2
python -m bench.calibrate evaluate results/a10/runs --group heldout2
```
