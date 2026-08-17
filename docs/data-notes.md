# Data notes

Production audio is confidential. This file records **metadata process**, not waveforms.

## Intake

1. Copy the three labeled production calls into `data/labeled/` with `labels.csv` (`name,result_json`).
2. Run `PYTHONPATH=backend python -m autoace.scripts.inspect_data`.
3. Confirm sample rates, channels, durations, and whether `result_json` is populated.

## Demo set

`python -m autoace.scripts.generate_demo` writes synthetic WAVs to `data/demo/` for pipeline smoke tests. These are not production calls and must not be reported as hidden-set scores.

## Normalization

All inference paths resample to **16 kHz mono**. Original filenames are preserved on results and exports.

## Leakage

Do not train on `result_json`. Inspect labels only for error analysis after predictions are frozen.
