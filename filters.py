"""Core DSP engine for Non-Ideal Audio Filter Studio.

Supports LPF, HPF, BPF, and BSF using classical non-ideal IIR approximations
(Butterworth, Chebyshev Type I, Chebyshev Type II, Elliptic, Bessel) in
Second-Order Sections (SOS) form, alongside an FFT-domain Ideal brick-wall
reference filter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy import signal

FilterBand = Literal["lowpass", "highpass", "bandpass", "bandstop"]
FilterFamily = Literal[
    "butterworth",
    "cheby1",
    "cheby2",
    "elliptic",
    "bessel",
    "ideal",
]

BAND_LABELS: dict[FilterBand, str] = {
    "lowpass": "LPF (Low-Pass)",
    "highpass": "HPF (High-Pass)",
    "bandpass": "BPF (Band-Pass)",
    "bandstop": "BSF (Band-Stop)",
}

FAMILY_LABELS: dict[FilterFamily, str] = {
    "butterworth": "Butterworth",
    "cheby1": "Chebyshev Type I",
    "cheby2": "Chebyshev Type II",
    "elliptic": "Elliptic (Cauer)",
    "bessel": "Bessel (Thomson)",
    "ideal": "Ideal (Brick-Wall)",
}

IIR_FAMILIES: tuple[FilterFamily, ...] = (
    "butterworth",
    "cheby1",
    "cheby2",
    "elliptic",
    "bessel",
)

MIN_DB_FLOOR = -120.0


@dataclass(frozen=True)
class FilterConfig:
    """Configuration for a 1D audio frequency-selective filter."""

    band: FilterBand = "lowpass"
    family: FilterFamily = "butterworth"
    cutoff_hz: float = 1000.0
    low_cut_hz: float = 300.0
    high_cut_hz: float = 3000.0
    order: int = 4
    rp_db: float = 1.0
    rs_db: float = 40.0
    zero_phase: bool = False


@dataclass(frozen=True)
class FrequencyResponse:
    """Evaluated frequency response of a filter."""

    freqs_hz: np.ndarray
    magnitude_linear: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    group_delay_ms: np.ndarray


@dataclass(frozen=True)
class FilterMetrics:
    """Summary metrics comparing input and filtered signals."""

    input_rms_db: float
    output_rms_db: float
    energy_change_db: float
    peak_in: float
    peak_out: float
    clipping_risk: bool
    effective_order: int | None
    cutoff_summary: str
    passband_ripple_db: float
    stopband_attenuation_db: float


def validate_config(config: FilterConfig, fs: float) -> FilterConfig:
    """Clamp and sanitize filter parameters relative to sample rate `fs`."""
    if fs <= 0:
        raise ValueError(f"Sample rate must be positive, got {fs}")

    min_hz = 1.0
    max_hz = max(min_hz + 10.0, 0.495 * fs)
    min_gap = max(10.0, 0.0005 * fs)

    order = int(np.clip(config.order, 1, 12))
    rp_db = float(np.clip(config.rp_db, 0.05, 15.0))
    rs_db = float(np.clip(config.rs_db, 5.0, 120.0))

    cutoff_hz = float(np.clip(config.cutoff_hz, min_hz, max_hz))
    low_cut_hz = float(np.clip(config.low_cut_hz, min_hz, max_hz - min_gap))
    high_cut_hz = float(np.clip(config.high_cut_hz, min_hz + min_gap, max_hz))

    if low_cut_hz >= high_cut_hz - min_gap:
        mid = 0.5 * (low_cut_hz + high_cut_hz)
        low_cut_hz = float(np.clip(mid - 0.5 * min_gap, min_hz, max_hz - min_gap))
        high_cut_hz = float(np.clip(low_cut_hz + min_gap, min_hz + min_gap, max_hz))

    return replace(
        config,
        cutoff_hz=cutoff_hz,
        low_cut_hz=low_cut_hz,
        high_cut_hz=high_cut_hz,
        order=order,
        rp_db=rp_db,
        rs_db=rs_db,
    )


def design_iir_sos(config: FilterConfig, fs: float) -> np.ndarray:
    """Design a digital IIR filter in Second-Order Sections (SOS) format."""
    cfg = validate_config(config, fs)
    if cfg.family == "ideal":
        raise ValueError("Ideal filter uses FFT brick-wall masking, not IIR SOS.")

    wn: float | list[float]
    if cfg.band in ("lowpass", "highpass"):
        wn = cfg.cutoff_hz
    else:
        wn = [cfg.low_cut_hz, cfg.high_cut_hz]

    if cfg.family == "butterworth":
        sos = signal.butter(cfg.order, wn, btype=cfg.band, fs=fs, output="sos")
    elif cfg.family == "cheby1":
        sos = signal.cheby1(
            cfg.order, cfg.rp_db, wn, btype=cfg.band, fs=fs, output="sos"
        )
    elif cfg.family == "cheby2":
        sos = signal.cheby2(
            cfg.order, cfg.rs_db, wn, btype=cfg.band, fs=fs, output="sos"
        )
    elif cfg.family == "elliptic":
        sos = signal.ellip(
            cfg.order, cfg.rp_db, cfg.rs_db, wn, btype=cfg.band, fs=fs, output="sos"
        )
    elif cfg.family == "bessel":
        sos = signal.bessel(
            cfg.order, wn, btype=cfg.band, fs=fs, output="sos", norm="mag"
        )
    else:
        raise ValueError(f"Unsupported filter family: {cfg.family}")

    return np.asarray(sos, dtype=np.float64)


def compute_ideal_mask(
    config: FilterConfig, freqs_hz: np.ndarray, fs: float
) -> np.ndarray:
    """Compute ideal brick-wall frequency response (1 in passband, 0 in stopband)."""
    cfg = validate_config(config, fs)
    f = np.asarray(freqs_hz, dtype=np.float64)

    if cfg.band == "lowpass":
        mask = f <= cfg.cutoff_hz
    elif cfg.band == "highpass":
        mask = f >= cfg.cutoff_hz
    elif cfg.band == "bandpass":
        mask = (f >= cfg.low_cut_hz) & (f <= cfg.high_cut_hz)
    elif cfg.band == "bandstop":
        mask = (f <= cfg.low_cut_hz) | (f >= cfg.high_cut_hz)
    else:
        raise ValueError(f"Unsupported filter band: {cfg.band}")

    return mask.astype(np.float64)


def compute_frequency_response(
    config: FilterConfig,
    fs: float,
    freqs_hz: np.ndarray | None = None,
) -> FrequencyResponse:
    """Evaluate magnitude (linear & dB), phase (deg), and group delay (ms)."""
    cfg = validate_config(config, fs)
    if freqs_hz is None:
        freqs_hz = np.geomspace(10.0, 0.495 * fs, 1024)
    else:
        freqs_hz = np.asarray(freqs_hz, dtype=np.float64)

    if cfg.family == "ideal":
        mag = compute_ideal_mask(cfg, freqs_hz, fs)
        mag_db = np.where(mag > 0.5, 0.0, MIN_DB_FLOOR)
        zeros = np.zeros_like(freqs_hz, dtype=np.float64)
        return FrequencyResponse(
            freqs_hz=freqs_hz,
            magnitude_linear=mag,
            magnitude_db=mag_db,
            phase_deg=zeros,
            group_delay_ms=zeros,
        )

    sos = design_iir_sos(cfg, fs)
    _, h = signal.sosfreqz(sos, worN=freqs_hz, fs=fs)

    if cfg.zero_phase:
        mag = np.abs(h) ** 2
        mag_db = 20.0 * np.log10(np.maximum(mag, 10.0 ** (MIN_DB_FLOOR / 20.0)))
        zeros = np.zeros_like(freqs_hz, dtype=np.float64)
        return FrequencyResponse(
            freqs_hz=freqs_hz,
            magnitude_linear=mag,
            magnitude_db=mag_db,
            phase_deg=zeros,
            group_delay_ms=zeros,
        )

    mag = np.abs(h)
    mag_db = 20.0 * np.log10(np.maximum(mag, 10.0 ** (MIN_DB_FLOOR / 20.0)))

    phase_rad = np.unwrap(np.angle(h))
    phase_deg = np.degrees(phase_rad)

    if len(freqs_hz) >= 2:
        dphi_df = np.gradient(phase_rad, freqs_hz, edge_order=1)
        group_delay_ms = -1000.0 * dphi_df / (2.0 * np.pi)
        # Suppress extreme spikes right at transmission zeros (e.g., Cheby2/Elliptic)
        group_delay_ms = np.where(mag < 1e-4, np.nan, group_delay_ms)
        group_delay_ms = np.clip(group_delay_ms, -50.0, 200.0)
    else:
        group_delay_ms = np.zeros_like(freqs_hz, dtype=np.float64)

    return FrequencyResponse(
        freqs_hz=freqs_hz,
        magnitude_linear=mag,
        magnitude_db=mag_db,
        phase_deg=phase_deg,
        group_delay_ms=group_delay_ms,
    )


def apply_filter(
    audio: np.ndarray, fs: float, config: FilterConfig
) -> np.ndarray:
    """Apply the configured filter to a mono (N,) or multi-channel (N, C) signal."""
    cfg = validate_config(config, fs)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()

    was_1d = arr.ndim == 1
    data = arr[:, np.newaxis] if was_1d else arr
    n_samples = data.shape[0]

    if cfg.family == "ideal":
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
        mask = compute_ideal_mask(cfg, freqs, fs)[:, np.newaxis]
        spectrum = np.fft.rfft(data, axis=0)
        filtered = np.fft.irfft(spectrum * mask, n=n_samples, axis=0)
    else:
        sos = design_iir_sos(cfg, fs)
        if cfg.zero_phase:
            padlen = min(3 * (2 * sos.shape[0] + 1), max(0, n_samples - 1))
            if padlen > 0 and n_samples > padlen:
                filtered = signal.sosfiltfilt(sos, data, axis=0, padlen=padlen)
            else:
                filtered = signal.sosfilt(sos, data, axis=0)
        else:
            filtered = signal.sosfilt(sos, data, axis=0)

    filtered = np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0)
    return filtered[:, 0] if was_1d else filtered


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return MIN_DB_FLOOR
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, 10.0 ** (MIN_DB_FLOOR / 20.0))))


def compute_metrics(
    audio_in: np.ndarray,
    audio_out: np.ndarray,
    fs: float,
    config: FilterConfig,
) -> FilterMetrics:
    """Compute audio level and frequency-response summary metrics."""
    cfg = validate_config(config, fs)

    in_rms = _rms_db(audio_in)
    out_rms = _rms_db(audio_out)
    peak_in = float(np.max(np.abs(audio_in))) if audio_in.size else 0.0
    peak_out = float(np.max(np.abs(audio_out))) if audio_out.size else 0.0

    # Evaluate frequency response on a dense log grid to summarize passband/stopband
    freqs = np.geomspace(15.0, 0.49 * fs, 1200)
    resp = compute_frequency_response(cfg, fs, freqs)

    if cfg.band == "lowpass":
        pb_mask = freqs <= cfg.cutoff_hz * 0.8
        sb_mask = freqs >= min(cfg.cutoff_hz * 2.0, 0.48 * fs)
        cutoff_summary = f"fc = {cfg.cutoff_hz:.0f} Hz"
    elif cfg.band == "highpass":
        pb_mask = freqs >= min(cfg.cutoff_hz * 1.25, 0.48 * fs)
        sb_mask = freqs <= max(cfg.cutoff_hz * 0.5, 20.0)
        cutoff_summary = f"fc = {cfg.cutoff_hz:.0f} Hz"
    elif cfg.band == "bandpass":
        pb_mask = (freqs >= cfg.low_cut_hz * 1.1) & (freqs <= cfg.high_cut_hz * 0.9)
        if not np.any(pb_mask):
            ratio = max(cfg.high_cut_hz / max(cfg.low_cut_hz, 1.0), 1.0)
            lo_in = cfg.low_cut_hz * (ratio ** 0.2)
            hi_in = cfg.high_cut_hz / (ratio ** 0.2)
            pb_mask = (freqs >= lo_in) & (freqs <= hi_in)
        sb_mask = (freqs <= max(cfg.low_cut_hz * 0.5, 20.0)) | (
            freqs >= min(cfg.high_cut_hz * 2.0, 0.48 * fs)
        )
        cutoff_summary = f"{cfg.low_cut_hz:.0f} - {cfg.high_cut_hz:.0f} Hz"
    else:  # bandstop
        pb_mask = (freqs <= max(cfg.low_cut_hz * 0.8, 20.0)) | (
            freqs >= min(cfg.high_cut_hz * 1.25, 0.48 * fs)
        )
        mid = np.sqrt(cfg.low_cut_hz * cfg.high_cut_hz)
        sb_mask = (freqs >= mid * 0.85) & (freqs <= mid * 1.15)
        cutoff_summary = f"Notch {cfg.low_cut_hz:.0f} - {cfg.high_cut_hz:.0f} Hz"

    if np.any(pb_mask):
        pb_vals = resp.magnitude_db[pb_mask]
        passband_ripple_db = float(np.max(pb_vals) - np.min(pb_vals))
    else:
        passband_ripple_db = 0.0

    if np.any(sb_mask):
        stopband_atten_db = float(-np.median(resp.magnitude_db[sb_mask]))
    else:
        stopband_atten_db = 0.0

    effective_order: int | None
    if cfg.family == "ideal":
        effective_order = None
    else:
        effective_order = cfg.order * 2 if cfg.zero_phase else cfg.order

    return FilterMetrics(
        input_rms_db=in_rms,
        output_rms_db=out_rms,
        energy_change_db=out_rms - in_rms,
        peak_in=peak_in,
        peak_out=peak_out,
        clipping_risk=peak_out > 1.0,
        effective_order=effective_order,
        cutoff_summary=cutoff_summary,
        passband_ripple_db=passband_ripple_db,
        stopband_attenuation_db=max(0.0, stopband_atten_db),
    )
