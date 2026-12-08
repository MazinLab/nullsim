# Characterization: the spectrograph's throughput on the broadband numbers

New opt-in `broadband_through_awg` on `characterization.spectro` and
`characterization.detection_curve` (default false). The curve stage also
gains `awg_throughput` (default 1), which the flag uses there.

With it on, every photon at the spectrograph output passes the AWG before it
is detected. `awg_throughput` is charged to every optical term of the
broadband characterization SNR. `S`, `B`, and `Sky` scale by the throughput,
and `systematic_var`, `leakage_drift_var`, and `static_speckle_drift_var` by
its square. This carries through `snr`, `snr_per_anchor`, and
`contrast_5sigma`. Under `spectrograph = "mkid"` the per-bin SNR and max R
are charged too; under `"awg"` they always were. Dark counts are not charged.
The flag is rejected with an AWG that disperses only part of the band
(`awg_window_um`, `awg_free_spectral_range_fraction < 1`): the light it drops
is not modeled in the broadband number.

The published rates (`planet_signal_rate_hz`, `leakage_rate_hz`, the sky
rates, the throughputs, the leak fractions) stay before the spectrograph;
`awg_total_*` and the AWG per-bin arrays were and stay after it.
`characterization.hdc_ccf`, which already charged the AWG, gives the same
result; it now reads the published integration time, so a closed port
(throughput 0) reports zero signal. The retuned chip is unchanged. Both stages publish `broadband_through_awg` and
`broadband_optical_throughput`; the spectro stage also publishes
`integration_time_s`.

`outputs/paper.py` charges the same throughput when it reprices
`char_snr_4h` and `char_max_R` (from the curve when there is no spectro
payload), and to the characterization PDI's planet, leak, and sky. Its
exported rates stay before the spectrograph, and the new column
`char_broadband_throughput` in the survey and PDI tables records the
throughput. `scripts/kilo_hdc_drift.py` reads the published integration time
and charges the throughput to its drift term, with defaults for payloads
written before this change.

`examples/kilo_keck_6_upgraded.toml` turns it on: the KILO spectro port always
feeds the on-chip AWG (throughput 0.7 assumed). The survey config and
`test/kilo_keck_6_upgraded_hdc_targets.toml` inherit it. With the option off,
every payload is unchanged apart from the new keys.
