"""Generate a reproducible "Methods" paragraph from accumulated step metadata.

Research Use Only. The paragraph and reference list are built *only* from the
:class:`StepMetadata` produced by the pipeline, so the prose always matches what
was actually computed (parameters, library versions, citations).
"""

from __future__ import annotations

from dataclasses import dataclass

from .metadata import Citation, StepMetadata, resolve_citations


@dataclass
class MethodsReport:
    """A generated Methods section: prose ``text`` plus resolved ``citations``."""

    text: str
    citations: list[Citation]

    def references_text(self) -> str:
        """A numbered reference list."""
        return "\n".join(
            f"[{i}] {c.formatted()}" for i, c in enumerate(self.citations, start=1)
        )

    def full_report(self) -> str:
        """Methods paragraph followed by the reference list."""
        refs = self.references_text()
        return f"{self.text}\n\nReferences:\n{refs}" if refs else self.text


def _fmt_hz(value: float) -> str:
    return f"{value:g}"


def _band_phrase(bands: dict[str, list[float] | tuple[float, float]]) -> str:
    parts = [
        f"{name} ({_fmt_hz(rng[0])}-{_fmt_hz(rng[1])} Hz)"
        for name, rng in bands.items()
    ]
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + f" and {parts[-1]}"
    return parts[0] if parts else ""


def _sentence_load(meta: StepMetadata) -> str:
    info = meta.info
    n = info.get("n_channels", "?")
    sfreq = info.get("sfreq_hz", "?")
    dur = info.get("duration_s", "?")
    fmt = meta.params.get("format", "EEG")
    mne_v = meta.library_versions.get("mne", "?")
    return (
        f"EEG data ({n} channels, {sfreq} Hz sampling rate, {dur} s) were read "
        f"from a {fmt} file using MNE-Python (v{mne_v})."
    )


def _sentence_preprocess(meta: StepMetadata) -> str:
    p = meta.params
    info = meta.info
    clauses: list[str] = []
    notch = info.get("notch_applied_hz") or p.get("notch_freqs")
    if notch:
        notch_list = notch if isinstance(notch, list) else [notch]
        clauses.append(
            "notch-filtered at " + ", ".join(f"{_fmt_hz(f)} Hz" for f in notch_list)
        )
    l_freq, h_freq = p.get("l_freq"), p.get("h_freq")
    if l_freq is not None or h_freq is not None:
        if l_freq is not None and h_freq is not None:
            clauses.append(
                f"band-pass filtered between {_fmt_hz(l_freq)} and "
                f"{_fmt_hz(h_freq)} Hz (FIR, zero-phase)"
            )
        elif l_freq is not None:
            clauses.append(f"high-pass filtered at {_fmt_hz(l_freq)} Hz")
        else:
            clauses.append(f"low-pass filtered at {_fmt_hz(h_freq)} Hz")

    n_bad = info.get("n_bad_channels", 0)
    if n_bad:
        bad_names = ", ".join(info.get("bad_channels", []))
        clauses.append(
            f"{n_bad} channel(s) flagged as bad by a robust-variance heuristic "
            f"({bad_names}) and excluded from the reference"
        )
    ref = info.get("reference_applied") or p.get("reference")
    if ref:
        ref_name = "average" if ref == "average" else str(ref)
        clauses.append(f"re-referenced to the {ref_name} reference")

    body = "; ".join(clauses) if clauses else "no preprocessing applied"
    return f"Signals were {body}."


def _sentence_band_power(meta: StepMetadata) -> str:
    p = meta.params
    psd = p.get("psd", {})
    method = str(psd.get("method", "welch")).capitalize()
    bands = p.get("bands", {})
    band_txt = _band_phrase(bands)
    n_fft = psd.get("n_fft")
    overlap = psd.get("n_overlap")
    welch_detail = ""
    if n_fft is not None:
        welch_detail = f" (n_fft={n_fft}, n_overlap={overlap})"
    return (
        f"Power spectral density was estimated using {method}'s method"
        f"{welch_detail}. Absolute and relative band power were then computed for "
        f"the {band_txt} bands by integrating the PSD within each band "
        f"(Simpson's rule); relative power is each band divided by the per-channel "
        f"sum across bands."
    )


def _sentence_psd(meta: StepMetadata) -> str:
    p = meta.params
    method = str(p.get("method", "welch")).capitalize()
    return (
        f"Power spectral density was estimated using {method}'s method "
        f"(n_fft={p.get('n_fft')}, n_overlap={p.get('n_overlap')}, "
        f"{_fmt_hz(p.get('fmin', 0))}-{_fmt_hz(p.get('fmax', 0))} Hz)."
    )


def _sentence_topomap(meta: StepMetadata) -> str:
    band = meta.params.get("band", "alpha")
    return f"Scalp topographies of {band}-band power were rendered for inspection."


def _sentence_resample(meta: StepMetadata) -> str:
    info = meta.info
    return (
        f"Data were resampled from {info.get('original_sfreq_hz')} to "
        f"{info.get('new_sfreq_hz')} Hz."
    )


def _sentence_interpolate(meta: StepMetadata) -> str:
    n = meta.info.get("n_interpolated", 0)
    if not n:
        return ""
    names = ", ".join(meta.info.get("interpolated_channels", []))
    return (
        f"{n} bad channel(s) were reconstructed by spherical-spline "
        f"interpolation ({names})."
    )


def _sentence_iaf(meta: StepMetadata) -> str:
    peak = meta.info.get("peak_hz")
    cog = meta.info.get("cog_hz")
    if peak is None:
        return ""
    return (
        f"The individual alpha frequency was {peak:g} Hz (peak; "
        f"{cog:g} Hz centre of gravity)."
    )


def _sentence_epochs(meta: StepMetadata) -> str:
    p = meta.params
    base = p.get("baseline")
    base_txt = (
        f", baseline-corrected ({_fmt_hz(base[0]) if base[0] is not None else 'start'}"
        f"–{_fmt_hz(base[1]) if base[1] is not None else 'end'} s)"
        if base
        else ""
    )
    return (
        f"Data were epoched from {_fmt_hz(p.get('tmin', 0))} to "
        f"{_fmt_hz(p.get('tmax', 0))} s around events{base_txt} "
        f"({meta.info.get('n_epochs')} epochs)."
    )


def _sentence_fixed_epochs(meta: StepMetadata) -> str:
    return (
        f"Continuous data were segmented into {_fmt_hz(meta.params.get('duration', 0))}"
        f"-s fixed-length epochs ({meta.info.get('n_epochs')} epochs)."
    )


def _sentence_average(meta: StepMetadata) -> str:
    return (
        f"Epochs were averaged into an evoked response (ERP; "
        f"{meta.info.get('n_averaged')} trials)."
    )


def _sentence_tfr(meta: StepMetadata) -> str:
    p = meta.params
    return (
        f"Time-frequency power was computed with Morlet wavelets "
        f"({_fmt_hz(p.get('fmin', 0))}-{_fmt_hz(p.get('fmax', 0))} Hz)."
    )


def _sentence_fit_ica(meta: StepMetadata) -> str:
    method = str(meta.params.get("method", "fastica")).capitalize()
    n = meta.info.get("n_components")
    return f"Independent component analysis ({method}, {n} components) was computed."


def _sentence_find_artifacts(meta: StepMetadata) -> str:
    n = meta.info.get("n_excluded", 0)
    if not n:
        return ""
    proxy = meta.info.get("eog_proxy")
    proxy_txt = f" (ocular reference: {proxy})" if proxy else ""
    return f"{n} component(s) were flagged as ocular/cardiac artifacts{proxy_txt}."


def _sentence_apply_ica(meta: StepMetadata) -> str:
    n = meta.info.get("n_excluded", 0)
    if not n:
        return ""
    return (
        f"Artifact components were removed and the signal reconstructed "
        f"({n} components excluded)."
    )


_SENTENCE_BUILDERS = {
    "load_recording": _sentence_load,
    "resample": _sentence_resample,
    "preprocess": _sentence_preprocess,
    "interpolate_bad_channels": _sentence_interpolate,
    "fit_ica": _sentence_fit_ica,
    "find_artifact_components": _sentence_find_artifacts,
    "apply_ica": _sentence_apply_ica,
    "make_epochs": _sentence_epochs,
    "make_fixed_length_epochs": _sentence_fixed_epochs,
    "average_epochs": _sentence_average,
    "compute_psd": _sentence_psd,
    "compute_band_power": _sentence_band_power,
    "individual_alpha_frequency": _sentence_iaf,
    "time_frequency_morlet": _sentence_tfr,
    "plot_topomap": _sentence_topomap,
}


def generate_methods(
    history: list[StepMetadata],
    *,
    software_name: str = "NeuroPilot",
    extra_citations: list[str] | None = None,
    include_disclaimer: bool = True,
) -> MethodsReport:
    """Build a Methods paragraph and reference list from a list of step metadata.

    Parameters
    ----------
    history:
        The :class:`StepMetadata` objects returned by the pipeline, in order.
    software_name:
        Name to attribute the analysis to in the software sentence.
    extra_citations:
        Extra citation keys to append (e.g. the dataset: ``["physionet", "eegbci"]``).
    include_disclaimer:
        Append the Research-Use-Only disclaimer sentence.
    """
    sentences: list[str] = []
    citation_keys: list[str] = []
    merged_versions: dict[str, str] = {}

    # If band power was computed, drop a standalone PSD sentence to avoid repeating
    # the Welch description (band power already covers it).
    steps_present = {m.step for m in history}
    skip_psd_sentence = "compute_band_power" in steps_present

    for meta in history:
        merged_versions.update(meta.library_versions)
        citation_keys.extend(meta.citations)
        if meta.step == "compute_psd" and skip_psd_sentence:
            continue
        builder = _SENTENCE_BUILDERS.get(meta.step)
        if builder is not None:
            sentence = builder(meta)
            if sentence:
                sentences.append(sentence)

    if extra_citations:
        citation_keys.extend(extra_citations)

    # Software / reproducibility sentence.
    if merged_versions:
        libs = []
        for lib in ("mne", "numpy", "scipy", "matplotlib"):
            if lib in merged_versions:
                pretty = {"mne": "MNE-Python", "numpy": "NumPy", "scipy": "SciPy"}.get(
                    lib, lib.capitalize()
                )
                libs.append(f"{pretty} v{merged_versions[lib]}")
        py = merged_versions.get("python")
        py_txt = f" on Python {py}" if py else ""
        if libs:
            sentences.append(
                f"All analyses were performed with {software_name} using "
                + ", ".join(libs)
                + f"{py_txt}."
            )

    if include_disclaimer:
        sentences.append(
            "This analysis is for Research Use Only and is not intended for "
            "clinical or diagnostic use."
        )

    text = " ".join(sentences)
    citations = resolve_citations(citation_keys)
    return MethodsReport(text=text, citations=citations)


def quality_report(history: list[StepMetadata]) -> dict[str, object]:
    """A transparent QC summary built from the accumulated step metadata.

    Documents what was loaded, filtered, resampled, flagged, and interpolated —
    the kind of provenance reviewers expect for reproducibility.
    """
    report: dict[str, object] = {
        "steps": [m.step for m in history],
        "recording": {},
        "preprocessing": {},
        "bad_channels": [],
        "interpolated_channels": [],
        "ica_excluded_components": [],
        "resampled_to_hz": None,
        "individual_alpha_frequency_hz": None,
        "library_versions": {},
    }
    for meta in history:
        report["library_versions"].update(meta.library_versions)  # type: ignore[union-attr]
        if meta.step == "load_recording":
            report["recording"] = {
                k: meta.info.get(k)
                for k in (
                    "n_channels",
                    "sfreq_hz",
                    "duration_s",
                    "channels_with_positions",
                )
            }
        elif meta.step == "preprocess":
            report["preprocessing"] = {
                "l_freq": meta.params.get("l_freq"),
                "h_freq": meta.params.get("h_freq"),
                "notch_freqs": meta.info.get("notch_applied_hz"),
                "reference": meta.info.get("reference_applied"),
            }
            report["bad_channels"] = meta.info.get("bad_channels", [])
        elif meta.step == "resample":
            report["resampled_to_hz"] = meta.info.get("new_sfreq_hz")
        elif meta.step == "interpolate_bad_channels":
            report["interpolated_channels"] = meta.info.get("interpolated_channels", [])
        elif meta.step == "apply_ica":
            report["ica_excluded_components"] = meta.params.get("excluded", [])
        elif meta.step == "individual_alpha_frequency":
            report["individual_alpha_frequency_hz"] = meta.info.get("peak_hz")
    return report
