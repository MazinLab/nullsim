# KILO upgraded design: vacuum rail delay lines and the whole J window

`examples/kilo_keck_6_upgraded.toml` changes two design assumptions.

The delay line on each telescope is a four pass evacuated rail with metal
mirrors in place of the multipass cell. Its loss is 1 dB per telescope
(`fixed_delay_line_loss_db_per_telescope = [1.0, 1.0]`, was `[2.0, 2.0]`).

The science band is the whole J window, 1.16 to 1.34 um (was 1.175 to
1.325 um). The multipass cell's mirror coatings no longer limit it, and the
atmosphere sets the edges: SkyCalc transmission at 2.5 mm of water averages
0.95 over the band and falls below 0.85 outside it. The grid has 24 bins,
which keeps the 7.5 nm bin width and the old bin centers, so
`wl_design_um = 1.25375` is still a bin center and each of the four tracker
channels holds six bins. The chip optimizer samples six wavelengths
(`n_wl_optimize`), and both characterization stages optimize on all 24.

The survey and the HDC target configs inherit both changes. Results from
runs before this change do not match the new config.
