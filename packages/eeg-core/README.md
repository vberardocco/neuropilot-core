# `neuropilot-eeg-core`

The **heart** of NeuroPilot: a reusable, open-source EEG analysis pipeline built on
[MNE-Python](https://mne.tools). **Research Use Only (RUO)** — not a medical device,
no diagnostic or clinical claims.

## Design principles

- **Real execution, never hallucinated numbers.** Every metric comes from running
  actual signal-processing code (MNE / SciPy).
- **Reproducibility is native.** Every function returns `(result, metadata)`, where
  `metadata` records the exact parameters used and the versions of the libraries
  involved. Two runs on the same input → the same output.
- **No thin wrapper.** The value is domain correctness, not glue code.

## Planned public API (Fase 1)

| Function | Purpose |
| --- | --- |
| `load_recording(path)` | Load EDF/EDF+ with MNE; detect channels, sampling rate, montage. |
| `preprocess(raw, params)` | Band-pass + notch + re-reference + bad-channel detection. |
| `compute_psd(raw, params)` | Power spectral density. |
| `compute_band_power(raw)` | delta / theta / alpha / beta / gamma per channel. |
| `plot_topomap(band_power, info)` | Publishable matplotlib topomap (PNG/SVG). |
| `generate_methods(history)` | "Methods" paragraph + citation list from accumulated metadata. |

## Install (dev)

```bash
# from repo root
uv sync                       # recommended (fast)
# or, with plain pip + venv:
python -m venv .venv && source .venv/bin/activate
pip install -e packages/eeg-core
```

## License

Apache-2.0 (open source).
