"""Matplotlib visualization helpers for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from matplotlib.figure import Figure
import matplotlib.patheffects as path_effects
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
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
SpectrogramScale = Literal["log", "linear"]

BG_FIG = "#0f141d"
BG_AX = "#171f2b"
GRID_COLOR = "#273345"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#94a3b8"
COLOR_ORIG = "#94a3b8"
COLOR_FILT = "#38bdf8"
COLOR_IDEAL = "#fbbf24"
COLOR_CUTOFF = "#f43f5e"
COLOR_SPEC_CUTOFF = "#38bdf8"
COLOR_PLAYHEAD = "#fbbf24"

AUDIO_FREQ_TICKS: tuple[float, ...] = (
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
    10000.0,
    20000.0,
)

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


def _fmt_hz_unit(val: float) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} kHz"
    return f"{val:.0f} Hz"


def _apply_audio_freq_ticks(ax, fmin: float, fmax: float, axis: Literal["x", "y"] = "x") -> None:
    ticks = [t for t in AUDIO_FREQ_TICKS if fmin * 0.99 <= t <= fmax * 1.01]
    target = ax.xaxis if axis == "x" else ax.yaxis
    if ticks:
        target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(_fmt_hz))
    target.set_minor_formatter(NullFormatter())


def _style_axis(ax) -> None:
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, which="major", color=GRID_COLOR, linestyle="-", linewidth=0.7, alpha=0.82)
    ax.grid(True, which="minor", color=GRID_COLOR, linestyle=":", linewidth=0.45, alpha=0.4)


def _draw_cutoffs(
    ax,
    cfg: FilterConfig,
    orientation: str = "vertical",
    high_contrast: bool = False,
    t_end: float | None = None,
) -> None:
    cutoffs = (
        [cfg.cutoff_hz]
        if cfg.band in ("lowpass", "highpass")
        else [cfg.low_cut_hz, cfg.high_cut_hz]
    )
    stroke = [path_effects.withStroke(linewidth=2.8, foreground="#0b111b", alpha=0.92)]
    for fc in cutoffs:
        if orientation == "vertical":
            ax.axvline(fc, color=COLOR_CUTOFF, linestyle=":", linewidth=1.25, alpha=0.9)
        else:
            line = ax.axhline(
                fc,
                color=COLOR_SPEC_CUTOFF if high_contrast else COLOR_CUTOFF,
                linestyle="--",
                linewidth=1.35 if high_contrast else 1.1,
                alpha=0.95 if high_contrast else 0.85,
            )
            if high_contrast:
                line.set_path_effects(stroke)
                if t_end is not None and t_end > 0:
                    txt = ax.text(
                        t_end * 0.985,
                        fc,
                        f" {_fmt_hz_unit(fc)} ",
                        color="#f8fafc",
                        fontsize=7.5,
                        fontweight="bold",
                        ha="right",
                        va="bottom",
                        bbox={
                            "facecolor": "#0b111b",
                            "edgecolor": COLOR_SPEC_CUTOFF,
                            "alpha": 0.84,
                            "boxstyle": "round,pad=0.18",
                            "linewidth": 0.7,
                        },
                    )
                    txt.set_clip_on(True)


def _shade_stopband(
    ax,
    cfg: FilterConfig,
    fmin: float,
    fmax: float,
    label_y: float | None = None,
) -> None:
    kwargs = {"color": "#f43f5e", "alpha": 0.13, "zorder": 0}
    spans: list[tuple[float, float]] = []
    if cfg.band == "lowpass":
        spans.append((cfg.cutoff_hz, fmax))
    elif cfg.band == "highpass":
        spans.append((fmin, cfg.cutoff_hz))
    elif cfg.band == "bandpass":
        spans.append((fmin, cfg.low_cut_hz))
        spans.append((cfg.high_cut_hz, fmax))
    elif cfg.band == "bandstop":
        spans.append((cfg.low_cut_hz, cfg.high_cut_hz))

    widest_span: tuple[float, float] | None = None
    widest_log_width = 0.0
    for lo, hi in spans:
        if hi > lo:
            ax.axvspan(lo, hi, **kwargs)
            log_w = float(np.log10(max(hi, 1.0)) - np.log10(max(lo, 1.0)))
            if log_w > widest_log_width:
                widest_log_width = log_w
                widest_span = (lo, hi)

    if label_y is not None and widest_span is not None and widest_log_width >= 0.35:
        x_mid = float(np.sqrt(widest_span[0] * widest_span[1]))
        ax.text(
            x_mid,
            label_y,
            "STOPBAND",
            color="#fda4af",
            fontsize=7.2,
            fontweight="bold",
            ha="center",
            va="top",
            alpha=0.78,
            zorder=1,
        )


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


def _mask_group_delay(mag_db: np.ndarray, gd_ms: np.ndarray) -> np.ndarray:
    """Mask deep-stopband transmission-zero spikes so passband delay stays readable."""
    return np.where(mag_db < -25.0, np.nan, gd_ms)


def _format_bode_title(cfg: FilterConfig) -> str:
    if cfg.family == "ideal":
        order_tag = "FFT Brick-Wall"
    elif cfg.zero_phase:
        order_tag = f"Order {cfg.order}, Eff. {cfg.order * 2} Zero-Phase"
    else:
        order_tag = f"Order {cfg.order}"
    return f"Frequency Response — {BAND_LABELS[cfg.band]} | {FAMILY_LABELS[cfg.family]} ({order_tag})"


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
    fig._playhead_lines = []  # type: ignore[attr-defined]
    fig._seek_axes = []  # type: ignore[attr-defined]

    cfg = validate_config(config, fs)
    fmin = 20.0
    fmax = max(100.0, 0.49 * fs)
    freqs = np.geomspace(fmin, fmax, 1200)

    gs = fig.add_gridspec(2, 1, height_ratios=[1.38, 1.0], hspace=0.22)
    ax_mag = fig.add_subplot(gs[0])
    ax_ph = fig.add_subplot(gs[1], sharex=ax_mag)
    _style_axis(ax_mag)
    _style_axis(ax_ph)

    _shade_stopband(ax_mag, cfg, fmin, fmax, label_y=4.2)

    # Ideal brick-wall reference overlay
    if show_ideal and cfg.family != "ideal":
        ideal_mask = compute_ideal_mask(cfg, freqs, fs)
        ideal_db = np.where(ideal_mask > 0.5, 0.0, -90.0)
        ax_mag.plot(
            freqs,
            ideal_db,
            color=COLOR_IDEAL,
            linestyle="--",
            linewidth=1.45,
            alpha=0.9,
            label="Ideal (Brick-Wall)",
        )

    valid_gd_chunks: list[np.ndarray] = []

    if compare_all:
        for fam in IIR_FAMILIES:
            fam_cfg = replace(cfg, family=fam)
            resp = compute_frequency_response(fam_cfg, fs, freqs)
            is_selected = fam == cfg.family
            lw = 2.3 if is_selected else 1.25
            alpha = 1.0 if is_selected else 0.78
            label = FAMILY_LABELS[fam] + (" (Active)" if is_selected else "")
            ax_mag.plot(
                freqs,
                resp.magnitude_db,
                color=FAMILY_COLORS[fam],
                linewidth=lw,
                alpha=alpha,
                label=label,
            )
            if phase_mode == "phase":
                y_bottom = resp.phase_deg
            else:
                y_bottom = _mask_group_delay(resp.magnitude_db, resp.group_delay_ms)
                finite = y_bottom[np.isfinite(y_bottom)]
                if finite.size:
                    valid_gd_chunks.append(finite)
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
                linewidth=2.3,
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
        if phase_mode == "phase":
            y_bottom = resp.phase_deg
        else:
            y_bottom = _mask_group_delay(resp.magnitude_db, resp.group_delay_ms)
            finite = y_bottom[np.isfinite(y_bottom)]
            if finite.size:
                valid_gd_chunks.append(finite)
        ax_ph.plot(freqs, y_bottom, color=color, linewidth=1.9)

    ax_mag.axhline(-3.0, color="#64748b", linestyle="-.", linewidth=0.9, alpha=0.85)
    ax_mag.text(
        fmin * 1.12,
        -4.8,
        "-3 dB",
        color=TEXT_MAIN,
        fontsize=7.5,
        va="top",
        ha="left",
        bbox={"facecolor": BG_AX, "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
    )
    _draw_cutoffs(ax_mag, cfg, "vertical")
    _draw_cutoffs(ax_ph, cfg, "vertical")

    ax_mag.set_xscale("log")
    ax_mag.set_xlim(fmin, fmax)
    ax_mag.set_ylim(-85.0, 6.0)
    ax_mag.set_ylabel("Magnitude (dB)", color=TEXT_MAIN, fontsize=9)
    ax_mag.set_title(
        _format_bode_title(cfg),
        color=TEXT_MAIN,
        fontsize=10.2,
        pad=38 if compare_all else 10,
    )
    _apply_audio_freq_ticks(ax_mag, fmin, fmax, axis="x")
    ax_mag.tick_params(labelbottom=False)

    if compare_all:
        ax_mag.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=3,
            fontsize=7.5,
            facecolor=BG_FIG,
            edgecolor="#334155",
            labelcolor=TEXT_MAIN,
            framealpha=0.92,
            borderaxespad=0.0,
        )
    else:
        legend_loc = "lower right" if cfg.band == "highpass" else "lower left"
        ax_mag.legend(
            loc=legend_loc,
            fontsize=8.0,
            facecolor=BG_FIG,
            edgecolor="#334155",
            labelcolor=TEXT_MAIN,
            framealpha=0.92,
        )

    ax_ph.set_xscale("log")
    ax_ph.set_xlim(fmin, fmax)
    _apply_audio_freq_ticks(ax_ph, fmin, fmax, axis="x")
    ax_ph.set_xlabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    if phase_mode == "phase":
        ax_ph.set_ylabel("Phase (deg)", color=TEXT_MAIN, fontsize=9)
        ax_ph.set_title("Unwrapped Phase Response", color=TEXT_MAIN, fontsize=9.5, pad=6)
    else:
        ax_ph.set_ylabel("Group Delay (ms)", color=TEXT_MAIN, fontsize=9)
        ax_ph.set_title(
            "Group Delay — Passband & Transition (> -25 dB)",
            color=TEXT_MAIN,
            fontsize=9.5,
            pad=6,
        )
        if valid_gd_chunks:
            all_gd = np.concatenate(valid_gd_chunks)
            p02 = float(np.percentile(all_gd, 2))
            p98 = float(np.percentile(all_gd, 98))
            y_lo = min(-0.5, max(-5.0, p02 - 0.5))
            y_hi = max(3.0, min(60.0, p98 * 1.25 + 0.5))
            ax_ph.set_ylim(y_lo, y_hi)

    fig.subplots_adjust(
        left=0.115,
        right=0.97,
        top=0.84 if compare_all else 0.92,
        bottom=0.10,
    )


def render_signal_and_spectrum(
    fig: Figure,
    orig_mono: np.ndarray,
    filt_mono: np.ndarray,
    fs: float,
    config: FilterConfig,
    playhead_sec: float = 0.0,
) -> None:
    """Render Time-Domain Waveform and Frequency-Domain PSD Spectrum comparison."""
    fig.clear()
    fig.patch.set_facecolor(BG_FIG)

    cfg = validate_config(config, fs)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.36)
    ax_time = fig.add_subplot(gs[0])
    ax_fft = fig.add_subplot(gs[1])
    _style_axis(ax_time)
    _style_axis(ax_fft)

    # 1. Time-domain waveform (Original silhouette behind Filtered curve)
    n = len(orig_mono)
    playhead_lines = []
    if n > 0:
        x_orig, y_orig = _decimate_minmax(orig_mono)
        x_filt, y_filt = _decimate_minmax(filt_mono)
        t_orig = x_orig / fs
        t_filt = x_filt / fs
        ax_time.fill_between(
            t_orig,
            0.0,
            y_orig,
            color=COLOR_ORIG,
            alpha=0.26,
            linewidth=0.0,
        )
        ax_time.plot(
            t_orig,
            y_orig,
            color=COLOR_ORIG,
            linewidth=0.75,
            alpha=0.58,
            label="Original",
        )
        ax_time.plot(
            t_filt,
            y_filt,
            color=COLOR_FILT,
            linewidth=0.95,
            alpha=0.96,
            label=f"Filtered ({FAMILY_LABELS[cfg.family]})",
        )
        peak = max(
            float(np.max(np.abs(orig_mono))),
            float(np.max(np.abs(filt_mono))),
            0.1,
        )
        ax_time.set_ylim(-peak * 1.14, peak * 1.14)
        ax_time.set_xlim(0.0, n / fs)
        ph_line = ax_time.axvline(
            max(0.0, min(n / fs, playhead_sec)),
            color=COLOR_PLAYHEAD,
            linewidth=1.35,
            alpha=0.9,
            zorder=5,
        )
        playhead_lines.append(ph_line)

    fig._playhead_lines = playhead_lines  # type: ignore[attr-defined]
    fig._seek_axes = [ax_time]  # type: ignore[attr-defined]

    ax_time.set_xlabel("Time (s) — click waveform to seek", color=TEXT_MAIN, fontsize=8.8)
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
    _shade_stopband(ax_fft, cfg, fmin, fmax, label_y=3.2)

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
            linewidth=1.15,
            alpha=0.82,
            label="Original Spectrum",
        )
        ax_fft.plot(
            f_plot,
            db_filt_rel,
            color=COLOR_FILT,
            linewidth=1.5,
            alpha=0.96,
            label="Filtered Spectrum",
        )
        ax_fft.fill_between(
            f_plot,
            -95.0,
            db_filt_rel,
            color=COLOR_FILT,
            alpha=0.14,
        )
        ax_fft.set_ylim(-95.0, 5.0)

    _draw_cutoffs(ax_fft, cfg, "vertical")
    ax_fft.set_xscale("log")
    ax_fft.set_xlim(fmin, fmax)
    _apply_audio_freq_ticks(ax_fft, fmin, fmax, axis="x")
    ax_fft.set_xlabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    ax_fft.set_ylabel("Relative Power (dB)", color=TEXT_MAIN, fontsize=9)
    ax_fft.set_title(
        f"Frequency Spectrum — {BAND_LABELS[cfg.band]}",
        color=TEXT_MAIN,
        fontsize=10,
        pad=6,
    )
    fft_legend_loc = "lower right" if cfg.band == "highpass" else "lower left"
    ax_fft.legend(
        loc=fft_legend_loc,
        fontsize=8,
        facecolor=BG_FIG,
        edgecolor="#334155",
        labelcolor=TEXT_MAIN,
        framealpha=0.9,
    )

    fig.subplots_adjust(left=0.115, right=0.97, top=0.93, bottom=0.10)


def render_spectrograms(
    fig: Figure,
    orig_mono: np.ndarray,
    filt_mono: np.ndarray,
    fs: float,
    config: FilterConfig,
    freq_scale: SpectrogramScale = "log",
    playhead_sec: float = 0.0,
) -> None:
    """Render stacked Original vs. Filtered STFT spectrograms."""
    fig.clear()
    fig.patch.set_facecolor(BG_FIG)

    cfg = validate_config(config, fs)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.025], wspace=0.03, hspace=0.22)
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_filt = fig.add_subplot(gs[1, 0], sharex=ax_orig, sharey=ax_orig)
    cax = fig.add_subplot(gs[:, 1])
    _style_axis(ax_orig)
    _style_axis(ax_filt)

    n = len(orig_mono)
    playhead_lines = []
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

        f_cap = min(20000.0, 0.49 * fs)
        t_end = float(t1[-1]) if t1.size else (n / fs)

        if freq_scale == "log" and len(f1) > 2:
            f_min_log = max(20.0, float(f1[1]))
            mask = (f1 >= f_min_log) & (f1 <= f_cap)
            if np.count_nonzero(mask) >= 2:
                f_plot = f1[mask]
                ax_orig.pcolormesh(
                    t1, f_plot, db_orig[mask, :], shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
                )
                mesh = ax_filt.pcolormesh(
                    t2, f_plot, db_filt[mask, :], shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
                )
                ax_orig.set_yscale("log")
                ax_filt.set_yscale("log")
                ax_orig.set_ylim(f_min_log, f_cap)
                ax_filt.set_ylim(f_min_log, f_cap)
                _apply_audio_freq_ticks(ax_orig, f_min_log, f_cap, axis="y")
                _apply_audio_freq_ticks(ax_filt, f_min_log, f_cap, axis="y")
            else:
                ax_orig.pcolormesh(
                    t1, f1, db_orig, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
                )
                mesh = ax_filt.pcolormesh(
                    t2, f2, db_filt, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
                )
                ax_orig.set_ylim(0.0, f_cap)
                ax_filt.set_ylim(0.0, f_cap)
        else:
            f_lin_cap = min(16000.0, 0.5 * fs)
            ax_orig.pcolormesh(
                t1, f1, db_orig, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
            )
            mesh = ax_filt.pcolormesh(
                t2, f2, db_filt, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax
            )
            ax_orig.set_ylim(0.0, f_lin_cap)
            ax_filt.set_ylim(0.0, f_lin_cap)
            ax_orig.yaxis.set_major_formatter(FuncFormatter(_fmt_hz))
            ax_filt.yaxis.set_major_formatter(FuncFormatter(_fmt_hz))

        _draw_cutoffs(ax_filt, cfg, "horizontal", high_contrast=True, t_end=t_end)

        ph_x = max(0.0, min(t_end, playhead_sec))
        for ax in (ax_orig, ax_filt):
            playhead_lines.append(
                ax.axvline(ph_x, color=COLOR_PLAYHEAD, linewidth=1.35, alpha=0.88, zorder=6)
            )

        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label("Power (dB)", color=TEXT_MAIN, fontsize=8.5)
        cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        cbar.outline.set_edgecolor("#334155")
    else:
        cax.set_visible(False)

    fig._playhead_lines = playhead_lines  # type: ignore[attr-defined]
    fig._seek_axes = [ax_orig, ax_filt]  # type: ignore[attr-defined]

    ax_orig.tick_params(labelbottom=False)
    scale_label = "Log" if freq_scale == "log" else "Linear"
    ax_orig.set_title(
        f"Original Signal Spectrogram ({scale_label} Scale)",
        color=TEXT_MAIN,
        fontsize=10,
        pad=6,
    )
    ax_orig.set_ylabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)
    ax_filt.set_title(
        f"Filtered Spectrogram — {BAND_LABELS[cfg.band]} | {FAMILY_LABELS[cfg.family]}",
        color=TEXT_MAIN,
        fontsize=10,
        pad=6,
    )
    ax_filt.set_xlabel("Time (s) — click spectrogram to seek", color=TEXT_MAIN, fontsize=8.8)
    ax_filt.set_ylabel("Frequency (Hz)", color=TEXT_MAIN, fontsize=9)

    fig.subplots_adjust(left=0.115, right=0.89, top=0.93, bottom=0.10)
