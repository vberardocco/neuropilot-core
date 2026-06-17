# NeuroPilot — User guide

**Research Use Only.** NeuroPilot is for research and education, not for clinical or
diagnostic use.

## The idea in one line

Upload an EEG → ask in plain language → get **real** figures, metrics, the runnable
Python code, and a Methods paragraph. Every number is produced by executing the
open-source [`eeg-core`](../packages/eeg-core) pipeline — never invented by the model.

## Using the web app

1. **Open the app** and either **drag & drop** an `.edf` / `.bdf` / `.fif` file, or
   click **“try the demo recording”** (no upload, no login).
2. **Channel viewer** — inspect the raw traces (Plotly). Auto-detected bad channels
   are highlighted; click a channel chip to mark it.
3. **Ask the copilot** in plain language, e.g.:
   - *“Remove 60 Hz line noise and show the alpha band power topomap.”*
   - *“Remove eye-blink artifacts with ICA, then plot the PSD.”*
   - *“Compute the individual alpha frequency and the time-frequency map.”*
4. **Read the results** — topographies, band-power chart, PSD/time-frequency figures,
   the **reproducible Python code**, and the **Methods** paragraph.
5. **Export** — figure (PNG), metrics (CSV), the `.py` script, or copy the Methods.

With an `ANTHROPIC_API_KEY` configured, the copilot uses **Claude** to choose tools;
without one it falls back to a deterministic rule-based planner.

## Using the CLI

```bash
neuropilot run recording.edf --analysis band_power --out ./results --notch 60
neuropilot info recording.edf      # channels, sampling rate, duration
```

Writes `band_power.csv`, one topomap per band, `methods.txt`, and a
`run_metadata.json` reproducibility record.

## Using the library

```python
import neuropilot_eeg_core as npc

raw, m1 = npc.load_recording("rest.edf")
raw, m2 = npc.preprocess(raw, notch_freqs=60)

# Optional ICA artifact removal:
ica, m3 = npc.fit_ica(raw)
npc.find_artifact_components(ica, raw)   # flags eye/heart components
raw, m4 = npc.apply_ica(raw, ica)

bp, m5 = npc.compute_band_power(raw)
fig, m6 = npc.plot_topomap(bp, raw.info, band="alpha", out_path="alpha.png")
print(npc.generate_methods([m1, m2, m3, m4, m5, m6]).full_report())
```

See the [EEG metrics reference](eeg-metrics.md) for methods, parameters, and citations.

## Using the API

`POST /uploads` → `POST /copilot/messages` (or `POST /analyses`) → `GET /files/{key}`.
Interactive docs at `/docs` (Swagger). The hosted API powers the
[live demo](https://neuropilot-web.vercel.app); the backend is part of the full product.

## Accounts, privacy, limits

Sign in to keep your recordings/analyses **private to your account**; without an
account you use a shared, unmetered **demo** sandbox. The free tier caps analyses per
month. You can **delete all your data** (GDPR) from the account menu.
