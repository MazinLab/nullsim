---
date: 2026-12-04
---
### Fixed: run manifest with list-valued sweep coordinates

A sweep axis whose values are lists or tables (for example `simultaneous_science_band_specs`) ran every cell and then raised `TypeError` while writing `manifest.json`, so the command exited 1 with `sweep_results.parquet` written but no manifest. The manifest serializer now writes lists, tuples, and tables. The same values now reach the sweep outputs: `sweep_results` writes them as JSON rather than a Python repr string, and the debug report groups cells by their content instead of skipping the sweep PDF on an unhashable table.
