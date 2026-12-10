# `scripts/kilo_hdc_drift.py`: the four giants of the KILO target table

The per-target runs now cover 51 Peg b, ups And b, 55 Cnc b, and GJ 876 c as
well as the nine smaller planets. For a giant the relevant cross correlation
is the gray template, the stellar lines reflected at the planet's orbital
velocity. Their inclinations are not in the script, so each takes the
isotropic mean sin i = pi/4.

ups And is an F8 V host, and the packaged J band photospheres covered only G,
K, and M. `nullsim/data/spectra/stellar_f8v.csv` is a new PHOENIX template
(6200 K, log g 4.5, solar metallicity) on the same grid as the others, from
`generate_hdc_spectra.py stellar --only F`. `characterization.hdc_ccf` does
not resolve an F spectral type by name yet, so the script passes the file's
path as `star_template` for that target.
