---
date: 2026-12-03
---
### Changed: faster torch chip optimizer (BLAS BFGS, cheaper history, restart pool)

- **BFGS driver** (`nullsim/stages/chip_optimization/_bfgs.py`): this is scipy's BFGS with one change. Scipy forms each inverse-Hessian update from two dense `576 x 576` products; the driver applies the same symmetric rank-two update with BLAS `dsyr2` and `dsymv`. The Wolfe line search, step rules, termination tests, and messages are scipy's own. Both BFGS call sites of `chip_optimization.torch` (bootstrap and broadband) use it. `bfgs_implementation = "scipy"` restores `scipy.optimize.minimize` for comparison. On a Rosenbrock test the iterates track scipy's to 1e-10 and the iteration count and termination message match. The chip optimization is chaotic at rounding level, so production endpoints are not reproduced digit for digit.
- **Convergence history**: with `capture_convergence_history = true`, each iteration's record now reuses the evaluation the optimizer already made at the accepted iterate: the objective scipy reports, and the leakage stashed at that evaluation. It no longer reruns the eager objective components. The history means the same thing, and the optimizer trajectory is unchanged (identical chip with and without this change).
- **Restart pool**: with `n_workers > 1`, `chip_optimization.torch` runs the bootstrap and broadband restarts in a spawn process pool with one intra-op thread per child. It then applies the serial loop's in-order selection and early exits, so it returns the same chip as the serial path. The default stays `n_workers = 1`. Each child rebuilds the objective, which costs a few seconds of spawn, import, and compile tracing per job.
- **Review follow-ups**:
  - The pool yields restart results in start order, and closing it after an early exit cancels the pending starts. A later start that raises can no longer abort a run the serial path would have finished.
  - Pool construction, submission, ordered consumption, and shutdown sit under one `try/finally`: a pool that fails to start restores the thread variables and leaves nothing running.
  - Children run only the optimizer. Only the selecting process builds the deployment scorer and its disk-coherence rows, and children take its converged disk grid rather than repeating the search. Each consuming loop closes the pool in a `finally`, so an exception in parent-side scoring shuts it down at once.
  - Known and left: children still rebuild the full-grid delay fields (and, under grouped tracking, replay them), build starting vectors they discard, and, under `disk_coherence`, compute the refined coherence matrices of the physics convergence check, since the parent's grid silences only its warning.
  - Not guaranteed: serial and pooled restarts give the same endpoints to floating-point reduction order only. Torch is pinned to one thread in the children but not in the serial path; a 48-mode restart differed by 2e-14 rad between one and twelve threads, with no change of winner.
  - A callback raising `StopIteration` gives status 99, `success = False`, and scipy's message, as `scipy.optimize.minimize` does.
  - The leakage-history cache is filled only when history capture is on.
  - The private scipy names are imported only on the BLAS path, so `bfgs_implementation = "scipy"` does not depend on them.
- **Validation**: kilo_keck_6 J = 4 chip_opt at production settings (5 + 5 restarts, compile on), one thread per process, seed 42, measured at a similar machine load:

  | Configuration | Wall time | Bootstrap | Broadband |
  |---|---|---|---|
  | Before | 196.8 s | 35.9 s | 158.8 s |
  | + history reuse | 128.1 s | 36.9 s | 89.2 s |
  | + BLAS BFGS | 62.4 s | 17.7 s | 42.7 s |
  | + 5-process pool | 27.3 s | 9.0 s | 15.8 s |

  Over seeds 42, 7, and 1234, the best-of-restarts `optimization_reported_null_depth_final` (now `optimization_objective_null_depth_final`) was 8.96e-6, 9.45e-6, and 8.54e-6 before, and 8.39e-6, 8.23e-6, and 8.43e-6 after. That value is the objective's six-row average, not the instrument's null: on all 20 bins the 'after' chips have on-axis nulls of 1.9e-5, 2.7e-5, and 1.8e-5 at the 1e-6 joint floor in force then (see the baseline-regression entry). Every run ended at the 5000-iteration cap, with matching loss terms. At seed 42 the pooled run's chip equals the serial chip bit for bit.
