# Upgraded KILO design: characterization mode tracked on its own mesh

`examples/kilo_keck_6_upgraded.toml` turns on, for `characterization.spectro`
and `characterization.detection_curve`:

- the detection optimizer's tracker term in the retune
  (`observability_source = "disk"`, four grouped spectral channels, floor
  `5e-3` per nm);
- `tracking_mesh = "characterization"`: every piston and fiber residual the
  characterization leakage draws from comes from the fringe tracker rerun on
  the retuned mesh;
- `spectro_setpoint_trim = true`: a setpoint trim and dither loop on the
  spectrograph output, sensed behind the AWG, with the detection loop's 12
  setpoints.

Configs that extend it inherit these (the survey and the HDC target base).
Characterization results of the upgraded design change: on three targets the
photon limited SNR moves by -2% to +6% from tracking on the retuned mesh, and
falls a further 13% to 17% with the 12 setpoint loop (about 0 with one
setpoint, `spectro_n_trim_modes = 1`). Detection mode results are unchanged.
The setpoint count in characterization mode is an assumption inherited from
detection mode, not a control design.
