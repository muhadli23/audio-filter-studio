"""Matplotlib visualization helpers for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import signal

from filters import (
    BAND_LABELS,
    FAMILY_LABELS,
    IIR_FAMILIES,
    FilterConfig,
    compute_frequency_response,
    compute_ideal_mask,
    validate_config,
)

PhaseViewMode = Literal["phase", "group_delay"]

BG_FIG = "#11161f"
BG_AX = "#18202c"
GRID_COLOR = "#2a3547"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#94a3b8"
COLOR_ORIG = "#64748b"
COLOR_FILT = "#38bdf8"
COLOR_IDEAL = "#fbbf24"
COLOR_CUTOFF = "#f43f5e"

FAMILY_COLORS: dict[str, str] = {
    "butterworth": "#38bdf8",
    "cheby1": "#f97316",
    "cheby2": "#a855f7",
    "elliptic": "#ef4444",
    "bessel": "#22c55e",
    "ideal": "#fbbf24",
}


def _fmt_hz(val: float, _pos: int | None = None) -> str:
    if val >= 1000.0:
        khz = val / 1000.0
        return f"{khz:.0f}k" if abs(khz - round(khz)) < 1e-3 else f"{khz:.1f}k"
    return f"{val:.0f}"


def _style_axis(ax) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, which="major", color=GRID_COLOR, linestyle="-", linewidth=0.7, alpha=0.8)
    ax.grid(True, which="minor", color=GRID_COLOR, linestyle=":", linewidth=0.5, alpha=0.45)


def _draw_cutoffs(ax, cfg: FilterConfig, orientation: str = "vertical") -> None:
    cutoffs = (
        [cfg.cutoff_hz]
        if cfg.band in ("lowpass", "highpass")
        else [cfg.low_cut_hz, cfg.high_cut_hz]
    )
    for fc in cutoffs:
        if orientation == "vertical":
            ax.axvline(fc, color=COLOR_CUTOFF, linestyle=":", linewidth=1.2, alpha=0.85)
        else:
            ax.axhline(fc, color=COLOR_CUTOFF, linestyle="--", linewidth=1.1, alpha=0.85)


def _shade_stopband(ax, cfg: FilterConfig, fmin: float, fmax: float) -> None:
    kwargs = {"color": "#f43f5e", "alpha": 0.08, "zorder": 0}
    if cfg.band == "lowpass":
        ax.axvspan(cfg.cutoff_hz, fmax, **kwargs)
    elif cfg.band == "highpass":
        ax.axvspan(fmin, cfg.cutoff_hz, **kwargs)
    elif cfg.band == "bandpass":
        ax.axvspan(fmin, cfg.low_cut_hz, **kwargs)
        ax.axvspan(cfg.high_cut_hz, fmax, **kwargs)
    elif cfg.band == "bandstop":
        ax.axvspan(cfg.low_cut_hz, cfg.high_cut_hz, **kwargs)


def _decimate_minmax(y: np.ndarray, max_points: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    """Envelope-preserving decimation so waveforms stay fast and visually sharp."""
    n = len(y)
    if n <= max_points:
        return np.arange(n, dtype=np.float64), y

    bins = max_points // 2
    step = n / bins
    idx = np.floor(np.arange(bins + 1) * step).astype(int)
    idx[-1] = n

    x_out = np.empty(bins * 2, dtype=np.float64)
    y_out = np.empty(bins * 2, dtype=np.float64)
    for i in range(bins):
        seg = y[idx[i] : idx[i + 1]]
        if seg.size == 0:
            x_out[2 * i] = x_out[2 * i + 1] = idx[i]
            y_out[2 * i] = y_out[2 * i + 1] = 0.0
        else:
            x_out[2 * i] = idx[i]
            x_out[2 * i + 1] = idx[i] + 0.5 * (idx[i + 1] - idx[i])
            y_out[2 * i] = float(np.min(seg))
            y_out[2 * i + 1] = float(np.max(seg))
    return x_out, y_out


def render_frequency_response(
    fig: Figure,
    config: FilterConfig,
    fs: float,
    show_ideal: bool = True,
    compare_all: bool = False,
    phase_mode: PhaseViewMode = "phase",
) -> None:
    """Render Bode Magnitude + Phase (or Group Delay) comparison plots."""
    fig.clear()
    fig.patch.set_facecolor(BG_FIG)

    cfg = validate_config(config, fs)
    fmin = 20.0
    fmax = max(100.0, 0.49 * fs)
    freqs = np.geomspace(fmin, fmax, 1200)

    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.34)
    ax_mag = fig.add_subplot(gs[0])
    ax_ph = fig.add_subplot(gs[1], sharex=ax_mag)
    _style_axis(ax_mag)
    _style_axis(ax_ph)

    _shade_stopband(ax_mag, cfg, fmin, fmax)

    # Ideal brick-wall reference overlay
    if show_ideal and cfg.family != "ideal":
        ideal_mask = compute_ideal_mask(cfg, freqs, fs)
        ideal_db = np.where(ideal_mask > 0.5, 0.0, -90.0)
        ax_mag.plot(
            freqs,
            ideal_db,
            color=COLOR_IDEAL,
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
            label="Ideal (Brick-Wall)",
        )

    if compare_all:
        for fam in IIR_FAMILIES:
            fam_cfg = replace(cfg, family=fam)
            resp = compute_frequency_response(fam_cfg, fs, freqs)
            is_selected = fam == cfg.family
            lw = 2.4 if is_selected else 1.25
            alpha = 1.0 if is_selected else 0.72
            label = FAMILY_LABELS[fam] + (" (Active)" if is_selected else "")
            ax_mag.plot(
                freqs,
                resp.magnitude_db,
                color=FAMILY_COLORS[fam],
                linewidth=lw,
                alpha=alpha,
                label=label,
            )
            y_bottom = resp.phase_deg if phase_mode == "phase" else resp.group_delay_ms
            ax_ph.plot(
                freqs,
                y_bottom,
                color=FAMILY_COLORS[fam],
                linewidth=lw,
                alpha=alpha,
                label=FAMILY_LABELS[fam],
            )
        if cfg.family == "ideal":
            resp = compute_frequency_response(cfg, fs, freqs)
            ax_mag.plot(
                freqs,
                resp.magnitude_db,
                color=COLOR_IDEAL,
                linewidth=2.4,
                linestyle="--",
                label="Ideal (Active)",
            )
            ax_ph.plot(
                freqs,
                np.zeros_like(freqs),
                color=COLOR_IDEAL,
                linewidth=2.0,
                linestyle="--",
                label="Ideal (Zero Phase)",
            )
    else:
        resp = compute_frequency_response(cfg, fs, freqs)
        color = FAMILY_COLORS.get(cfg.family, COLOR_FILT)
        mode_tag = "Zero-Phase" if (cfg.zero_phase and cfg.family != "ideal") else "Causal"
        if cfg.family == "ideal":
            mode_tag = "FFT Brick-Wall"
        ax_mag.plot(
            freqs,
            resp.magnitude_db,
            color=color,
            linewidth=2.2,
            label=f"{FAMILY_LABELS[cfg.family]} ({mode_tag})",
        )
        y_bottom = resp.phase_deg if phase_mode == "phase" else resp.group_delay_ms
        ax_ph.plot(freqs, y_bottom, color=color, linewidth=1.9)

    ax_mag.axhline(-3.0, color="#64748b", linestyle="-.", linewidth=0.9, alpha=0.8)
    ax_mag.text(
        fmin * 1.08,
        -2.0,
        "-3 dB",
        color=TEXT_MUTED,
        fontsize=7.5,
        va="bottom",
    )
    _draw_cutoffs(ax_mag, cfg, "vertical")
    _draw_cutoffs(ax_ph, cfg, "vertical")

    ax_mag.set_xscale("log")
    ax_mag.set_xlim(fmin, fmax)
    ax_mag.set_ylim(-85.0, 6.0)
    ax_mag.set_ylabel("Magnitude (dB)", color=TEXT_MAIN, fontsize=9)
    ax_mag.set_title(
        f"Frequency Response — {BAND_LABELS[cfg.band]} | {FAMILY_LABELS[cfg.family]} (Order {cfg.order})",
        color=TEXT_MAIN,
        fontsize=10.5,
        pad=8,
    )
    ax_mag.xaxis.set_major_formatter(FuncFormatter(_fmt_hz))
    ax_mag.legend(
        loc="lower left",
        fontsize=7.8,
        facecolor=BG_FIG,
        edgecolor="#334155",
        labelcolor=TEXT_MAIN,
        framealpha=0.92,
        ncol=2 if compare_all else 1,
    )

    ax_ph.set_xscale("log")
    ax_ph.set_xlim(fmin, fmax)
    ax_ph.xaxis.set_major_formatter(FuncFormatter(_fmt_hz))
    ax_ph.set_xlabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    if phase_mode == "phase":
        ax_ph.set_ylabel("Phase (deg)", color=TEXT_MAIN, fontsize=9)
        ax_ph.set_title("Unwrapped Phase Response", color=TEXT_MAIN, fontsize=9.5, pad=6)
    else:
        ax_ph.set_ylabel("Group Delay (ms)", color=TEXT_MAIN, fontsize=9)
        ax_ph.set_title("Group Delay (Phase Linearity)", color=TEXT_MAIN, fontsize=9.5, pad=6)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.10)


def render_signal_and_spectrum(
    fig: Figure,
    orig_mono: np.ndarray,
    filt_mono: np.ndarray,
    fs: float,
    config: FilterConfig,
) -> None:
    """Render Time-Domain Waveform and Frequency-Domain PSD Spectrum comparison."""
    fig.clear()
    fig.patch.set_facecolor(BG_FIG)

    cfg = validate_config(config, fs)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.38)
    ax_time = fig.add_subplot(gs[0])
    ax_fft = fig.add_subplot(gs[1])
    _style_axis(ax_time)
    _style_axis(ax_fft)

    # 1. Time-domain waveform
    n = len(orig_mono)
    if n > 0:
        x_orig, y_orig = _decimate_minmax(orig_mono)
        x_filt, y_filt = _decimate_minmax(filt_mono)
        ax_time.plot(
            x_orig / fs,
            y_orig,
            color=COLOR_ORIG,
            linewidth=0.85,
            alpha=0.7,
            label="Original",
        )
        ax_time.plot(
            x_filt / fs,
            y_filt,
            color=COLOR_FILT,
            linewidth=0.95,
            alpha=0.92,
            label=f"Filtered ({FAMILY_LABELS[cfg.family]})",
        )
        peak = max(
            float(np.max(np.abs(orig_mono))),
            float(np.max(np.abs(filt_mono))),
            0.1,
        )
        ax_time.set_ylim(-peak * 1.12, peak * 1.12)
        ax_time.set_xlim(0.0, n / fs)

    ax_time.set_xlabel("Time (s)", color=TEXT_MAIN, fontsize=9)
    ax_time.set_ylabel("Amplitude", color=TEXT_MAIN, fontsize=9)
    ax_time.set_title("Time-Domain Waveform (Original vs. Filtered)", color=TEXT_MAIN, fontsize=10, pad=6)
    ax_time.legend(
        loc="upper right",
        fontsize=8,
        facecolor=BG_FIG,
        edgecolor="#334155",
        labelcolor=TEXT_MAIN,
        framealpha=0.9,
    )

    # 2. Spectrum (Welch PSD in dB)
    fmin = 20.0
    fmax = max(100.0, 0.49 * fs)
    _shade_stopband(ax_fft, cfg, fmin, fmax)

    if n >= 32:
        nperseg = min(8192, n)
        f_orig, p_orig = signal.welch(orig_mono, fs=fs, nperseg=nperseg, window="hann")
        f_filt, p_filt = signal.welch(filt_mono, fs=fs, nperseg=nperseg, window="hann")

        valid = f_orig >= fmin
        f_plot = f_orig[valid]
        db_orig = 10.0 * np.log10(np.maximum(p_orig[valid], 1e-16))
        db_filt = 10.0 * np.log10(np.maximum(p_filt[valid], 1e-16))

        ref = float(np.max(db_orig)) if db_orig.size else 0.0
        db_orig_rel = db_orig - ref
        db_filt_rel = db_filt - ref

        ax_fft.plot(
            f_plot,
            db_orig_rel,
            color=COLOR_ORIG,
            linewidth=1.2,
            alpha=0.8,
            label="Original Spectrum",
        )
        ax_fft.plot(
            f_plot,
            db_filt_rel,
            color=COLOR_FILT,
            linewidth=1.5,
            alpha=0.95,
            label="Filtered Spectrum",
        )
        ax_fft.fill_between(
            f_plot,
            -95.0,
            db_filt_rel,
            color=COLOR_FILT,
            alpha=0.12,
        )
        ax_fft.set_ylim(-95.0, 5.0)

    _draw_cutoffs(ax_fft, cfg, "vertical")
    ax_fft.set_xscale("log")
    ax_fft.set_xlim(fmin, fmax)
    ax_fft.xaxis.set_major_formatter(FuncFormatter(_fmt_hz))
    ax_fft.set_xlabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    ax_fft.set_ylabel("Relative Power (dB)", color=TEXT_MAIN, fontsize=9)
    ax_fft.set_title(
        f"Frequency Spectrum — {BAND_LABELS[cfg.band]} (Shaded = Stopband)",
        color=TEXT_MAIN,
        fontsize=10,
        pad=6,
    )
    ax_fft.legend(
        loc="lower left",
        fontsize=8,
        facecolor=BG_FIG,
        edgecolor="#334155",
        labelcolor=TEXT_MAIN,
        framealpha=0.9,
    )

    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.10)


def render_spectrograms(
    fig: Figure,
    orig_mono: np.ndarray,
    filt_mono: np.ndarray,
    fs: float,
    config: FilterConfig,
) -> None:
    """Render side-by-side (stacked) Original vs. Filtered STFT spectrograms."""
    fig.clear()
    fig.patch.set_facecolor(BG_FIG)

    cfg = validate_config(config, fs)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.025], wspace=0.03, hspace=0.34)
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_filt = fig.add_subplot(gs[1, 0], sharex=ax_orig, sharey=ax_orig)
    cax = fig.add_subplot(gs[:, 1])
    _style_axis(ax_orig)
    _style_axis(ax_filt)

    n = len(orig_mono)
    if n >= 256:
        nperseg = min(1024, n)
        noverlap = int(0.75 * nperseg)
        f1, t1, s_orig = signal.spectrogram(
            orig_mono, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann"
        )
        f2, t2, s_filt = signal.spectrogram(
            filt_mono, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann"
        )

        db_orig = 10.0 * np.log10(np.maximum(s_orig, 1e-14))
        db_filt = 10.0 * np.log10(np.maximum(s_filt, 1e-14))

        vmax = float(np.percentile(db_orig, 99.5))
        vmin = vmax - 80.0

        f_cap = min(16000.0, 0.5 * fs)
        ax_orig.pcolormesh(
            t1, f1, db_orig, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
        )
        mesh = ax_filt.pcolormesh(
            t2, f2, db_filt, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
        )
        _draw_cutoffs(ax_filt, cfg, "horizontal")

        ax_orig.set_ylim(0.0, f_cap)
        ax_filt.set_ylim(0.0, f_cap)
        ax_orig.yaxis.set_major_formatter(FuncFormatter(_fmt_hz))
        ax_filt.yaxis.set_major_formatter(FuncFormatter(_fmt_hz))

        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label("Power (dB)", color=TEXT_MAIN, fontsize=8.5)
        cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        cbar.outline.set_edgecolor("#334155")
    else:
        cax.set_visible(False)

    ax_orig.set_title("Original Music Spectrogram", color=TEXT_MAIN, fontsize=10, pad=6)
    ax_orig.set_ylabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    ax_filt.set_title(
        f"Filtered Spectrogram — {BAND_LABELS[cfg.band]} | {FAMILY_LABELS[cfg.family]}",
        color=TEXT_MAIN,
        fontsize=10,
        pad=6,
    )
    ax_filt.set_xlabel("Time (s)", color=TEXT_MAIN, fontsize=9)
    ax_filt.set_ylabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)

    fig.subplots_adjust(left=0.09, right=0.90, top=0.93, bottom=0.10)
