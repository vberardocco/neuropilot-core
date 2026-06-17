# EEG metrics & methods reference

What NeuroPilot computes, the parameters it uses, and the scientific references for
each method. Every step records its parameters and library versions, so the
auto-generated "Methods" paragraph matches exactly what was executed.

**Research Use Only** — definitions below are for research/education, not clinical
interpretation.

## Frequency bands

NeuroPilot uses canonical, contiguous bands (overridable):

| Band  | Range (Hz) |
| ----- | ---------- |
| delta | 0.5 – 4    |
| theta | 4 – 8      |
| alpha | 8 – 13     |
| beta  | 13 – 30    |
| gamma | 30 – 45    |

## Preprocessing

| Method | NeuroPilot defaults | Notes |
| --- | --- | --- |
| **Band-pass / high-pass / low-pass** | 1–40 Hz, FIR zero-phase (MNE) | high-pass ~0.1–1 Hz for ERP vs resting-state |
| **Notch (line noise)** | off by default; set `50` (EU) / `60` (US) | |
| **Resampling** | target Hz (e.g. 250); anti-aliasing automatic | downsampling speeds up everything downstream |
| **Bad-channel detection** | robust z-score of log-variance, \|z\|>5 | flags flat *and* noisy channels |
| **Channel interpolation** | spherical splines | requires a montage [Perrin 1989] |
| **Re-referencing** | average (default) / linked-mastoid / custom | |
| **ICA artifact removal** | extended Infomax, 15 components, auto EOG/ECG detection | [Makeig 1996]; ICLabel optional [Pion-Tonachini 2019] |

## Spectral analysis

- **Power spectral density** — Welch's method (`n_fft` ≈ 512, 50% overlap)
  [Welch 1967].
- **Band power** — integral of the PSD over each band (Simpson's rule); reported as
  **absolute** (V²) and **relative** (fraction of total across bands).
- **Individual alpha frequency (IAF)** — peak and centre-of-gravity within 7–13 Hz
  from the channel-averaged PSD [Corcoran 2018].

## Event-related / task

- **Epoching** — windows locked to events (`tmin`/`tmax`) with **baseline
  correction**; or fixed-length windows for resting-state.
- **ERP averaging** — evoked response across trials; component window mean/peak
  amplitude per channel.
- **Time-frequency** — Morlet wavelets (e.g. 4–40 Hz, `n_cycles = f/2`), average power
  [Tallon-Baudry 1999].

## Reproducibility & QC

Every function returns `(result, metadata)` capturing parameters + library versions.
`generate_methods()` writes the Methods paragraph + references; `quality_report()`
documents the recording, filters, resampling, bad/interpolated channels, and excluded
ICA components.

## References

- **MNE-Python** — Gramfort A, et al. (2013). MEG and EEG data analysis with
  MNE-Python. *Frontiers in Neuroscience*, 7:267. https://doi.org/10.3389/fnins.2013.00267
- **NumPy** — Harris CR, et al. (2020). Array programming with NumPy. *Nature*,
  585:357-362. https://doi.org/10.1038/s41586-020-2649-2
- **SciPy** — Virtanen P, et al. (2020). SciPy 1.0. *Nature Methods*, 17:261-272.
  https://doi.org/10.1038/s41592-019-0686-2
- **Welch's method** — Welch PD (1967). *IEEE Trans. Audio Electroacoust.*,
  15(2):70-73. https://doi.org/10.1109/TAU.1967.1161901
- **Spherical-spline interpolation** — Perrin F, et al. (1989). *Electroencephalogr.
  Clin. Neurophysiol.*, 72(2):184-187. https://doi.org/10.1016/0013-4694(89)90180-6
- **Individual alpha frequency** — Corcoran AW, et al. (2018). *Psychophysiology*,
  55(7):e13064. https://doi.org/10.1111/psyp.13064
- **Morlet time-frequency** — Tallon-Baudry C, Bertrand O (1999). *Trends Cogn. Sci.*,
  3(4):151-162. https://doi.org/10.1016/S1364-6613(99)01299-1
- **ICA for EEG** — Makeig S, et al. (1996). *Adv. Neural Inf. Process. Syst.*, 8:145-151.
- **ICLabel** — Pion-Tonachini L, et al. (2019). *NeuroImage*, 198:181-197.
  https://doi.org/10.1016/j.neuroimage.2019.05.026
- **PhysioNet** — Goldberger AL, et al. (2000). *Circulation*, 101(23):e215-e220.
  https://doi.org/10.1161/01.CIR.101.23.e215
- **EEGBCI / BCI2000** — Schalk G, et al. (2004). *IEEE Trans. Biomed. Eng.*,
  51(6):1034-1043. https://doi.org/10.1109/TBME.2004.827072
