# KILO upgraded design: delay stack loss on both telescopes

`examples/kilo_keck_6_upgraded.toml` now sets
`fixed_delay_line_loss_db_per_telescope = [2.0, 2.0]` (was `[2.0, 0.0]`).

The geometric delay between the Keck telescopes changes sign across the sky:
for the hosts of the paper's target table it runs from -61 to +59 m within two
hours of transit. A delay stack on one telescope reaches only one sign, and a
fiber bias on the other arm adds dispersion (30 m of PM980 is thousands of
radians across the J band). The design therefore has an evacuated delay stack
on each telescope, and both arms carry its 2 dB.

Effect: the mean delay transmission falls from 0.82 to 0.63, and the chip is
tuned for equal inputs. Configs that extend the upgraded design
(`kilo_keck_6_upgraded_survey.toml`, `test/kilo_keck_6_upgraded_hdc_targets.toml`)
inherit the change.
