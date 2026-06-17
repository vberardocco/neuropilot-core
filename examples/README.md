# Examples

## Sample recording

`eegbci/S001R01.edf` — a small, license-clean EEG recording (64 channels, 160 Hz,
~61 s) from the PhysioNet EEGBCI dataset. Used by the test suite and the
quickstart so everything runs **offline**. Provenance, license (ODC-By) and
citations are in [`eegbci/PROVENANCE.md`](eegbci/PROVENANCE.md).

Large or private recordings must **never** be committed — see the EEG-data rules
in [`.gitignore`](../.gitignore). Whitelisted sample files are tracked per-file.

## Quickstart

Run the full `eeg-core` pipeline on the sample, from the repo root:

```bash
# with the dev venv active (or: PYTHONPATH=packages/eeg-core/src python ...)
python examples/quickstart.py
```

It writes to `results/quickstart/`:

- `band_power.csv` — absolute (V²) and relative band power per channel,
- `alpha_topomap.png` — scalp topography of alpha-band power,
- `methods.txt` — the auto-generated "Methods" paragraph + citations.

You can also point it at your own file: `python examples/quickstart.py my.edf out/`.
