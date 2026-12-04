---
date: 2026-12-03
---
### Fixed: sweep workers ran torch on cores / n_workers threads

`nullsim run` set `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to `cpu_count // n_workers` for its sweep workers. Torch takes its default thread count from `MKL_NUM_THREADS` before `OMP_NUM_THREADS`, so a user's `OMP_NUM_THREADS=1` left each worker on (for five cells on 36 cores) seven threads. The matrices here are a few tens of modes across, and the extra threads only spin in OpenMP barriers: a compiled kilo_keck_6 objective evaluation took 1.6 ms on one thread and 7.9 ms on seven.

Workers now default to one intra-op thread. An explicit `OMP_NUM_THREADS` supplies every backend variable that is not itself set, and a backend variable set explicitly still wins. On a short five-cell kilo_keck_6 sweep this cut wall time from 183 s to 101 s and CPU time by a factor of 3.4. Results change only at rounding level.
