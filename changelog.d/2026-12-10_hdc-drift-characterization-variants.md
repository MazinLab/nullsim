# `scripts/kilo_hdc_drift.py`: tracking and trim cases per target

Each target now records `characterization_variants`: the spectro port's
broadband budget, both CCF budgets, the drift table, and the tracking and trim
keys of the spectro payload for four cases on the same retuned mesh.
`configured` is the config as it is (and what the target's top-level keys
hold). `one_setpoint` sets `spectro_n_trim_modes = 1`, `tracking_only` turns
off `spectro_setpoint_trim`, and `detection_tracking` also sets
`tracking_mesh = "detection"`. The JSON's top level defines each case.

The script reapplies `characterization.spectro` per case to the state the
stage saw in the run and asserts that the retuned chip is identical, then
reapplies `characterization.hdc_ccf` to the result. This replaces the
paper-side replay of these comparisons. Each case costs one more retune per
target; the pipeline run itself still comes from the stage cache.
