# NAYRA baseline assumes predictive AO control

`examples/nayra_eelt.toml` (and the O2, H, and Proxima configs that extend
it) now sets `servo_lag_variance_reduction = 3.0` on `ao.pyramid_wfs`. The
factor is the top of the on-sky contrast gain of the Keck II predictive
controller (1.5 to 3 at 3-7 lambda/D, van Kooten et al. 2022), not the
idealized gain of Males & Guyon (2018). The fringe tracker and amplitude
servo already assumed the same factor.

The J = 12 cell of the host sweep runs the loop at 500 Hz instead of 1 kHz,
the rate that maximizes O2-band Strehl with prediction on (0.69 against
0.67).

Effect on Proxima b in the O2 A band (R = 30000, 8 h, chip pointed at the
planet): the halo leak at 37 mas falls from 6.8e-6 to 2.9e-6 of the star and
the O2 significance rises from 3.4 to 4.7 sigma per night
(`results/nayra_paper_prox_o2_ao_predictive/20261205-090800` against
`results/nayra_eelt_o2_proxima_b/20261204-165132`). The O2-band Strehl
barely moves (0.712 to 0.715 on Proxima).
