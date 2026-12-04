"""Interactive Tkinter desktop GUI for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

from audio_io import (
    DEMO_PRESETS,
    SUPPORTED_AUDIO_FILETYPES,
    AudioPlayer,
    AudioTrack,
    generate_demo_track,
    load_audio,
    save_audio,
)
from filters import (
    FAMILY_LABELS,
    FilterBand,
    FilterConfig,
    FilterFamily,
    apply_filter,
    compute_metrics,
    validate_config,
)
from plotting import (
    BG_AX,
    BG_FIG,
    TEXT_MAIN,
    TEXT_MUTED,
    PhaseViewMode,
    render_frequency_response,
    render_signal_and_spectrum,
    render_spectrograms,
)

FAMILY_DESCRIPTIONS: dict[FilterFamily, str] = {
    "butterworth": "Maximally flat passband; smooth monotonic roll-off (-20N dB/dec).",
    "cheby1": "Equiripple passband (Rp); steeper cutoff roll-off than Butterworth.",
    "cheby2": "Flat passband with equiripple stopband (Rs) and transmission zeros.",
    "elliptic": "Sharpest possible transition for order N; ripples in both bands.",
    "bessel": "Maximally flat group delay; best transient preservation, gentlest roll-off.",
    "ideal": "FFT brick-wall reference; infinite roll-off but exhibits Gibbs ringing.",
}

BAND_OPTIONS: list[tuple[FilterBand, str]] = [
    ("lowpass", "LPF"),
    ("highpass", "HPF"),
    ("bandpass", "BPF"),
    ("bandstop", "BSF"),
]

FAMILY_ORDER: list[FilterFamily] = [
    "butterworth",
    "cheby1",
    "cheby2",
    "elliptic",
    "bessel",
    "ideal",
]


def _hz_to_slider(hz: float, fmin: float, fmax: float) -> float:
    hz_clamped = max(fmin, min(fmax, hz))
    return (math.log10(hz_clamped) - math.log10(fmin)) / (
        math.log10(fmax) - math.log10(fmin)
    )


def _slider_to_hz(pos: float, fmin: float, fmax: float) -> float:
    p = max(0.0, min(1.0, pos))
    return 10.0 ** (
        math.log10(fmin) + p * (math.log10(fmax) - math.log10(fmin))
    )


def _fmt_freq(hz: float) -> str:
    if hz >= 1000.0:
        return f"{hz / 1000.0:.2f} kHz"
    return f"{hz:.0f} Hz"


def _fmt_time(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    return f"{m:02d}:{s:02d}"


class AudioFilterStudioApp(tk.Tk):
    """Main Tkinter desktop window for editing music signals with non-ideal filters."""

    def __init__(self, initial_file: str | Path | None = None) -> None:
        super().__init__()
        self.title("Non-Ideal Audio Filter Studio — LPF / HPF / BPF / BSF")
        self.geometry("1340x860")
        self.minsize(1080, 700)
        self.configure(bg=BG_FIG)

        self._configure_styles()

        # Audio & DSP state
        self.player = AudioPlayer()
        self.track: AudioTrack | None = None
        self.filtered_samples: np.ndarray = np.zeros((1, 2), dtype=np.float64)
        self.orig_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self.filt_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self.fmin_hz = 20.0
        self.fmax_hz = 20000.0

        self._debounce_after_id: str | None = None
        self._seeking = False
        self._suppress_callbacks = False
        self._dirty_tabs = [True, True, True]

        # Tkinter control variables
        self.band_var = tk.StringVar(value="lowpass")
        self.family_label_var = tk.StringVar(value=FAMILY_LABELS["butterworth"])
        self.demo_label_var = tk.StringVar(value=DEMO_PRESETS["music_synth"])
        self.zero_phase_var = tk.BooleanVar(value=False)
        self.show_ideal_var = tk.BooleanVar(value=True)
        self.compare_all_var = tk.BooleanVar(value=False)
        self.phase_mode_var = tk.StringVar(value="phase")
        self.ab_mode_var = tk.StringVar(value="filtered")
        self.loop_var = tk.BooleanVar(value=True)
        self.normalize_export_var = tk.BooleanVar(value=True)

        self.cutoff_slider_var = tk.DoubleVar(value=0.55)
        self.low_slider_var = tk.DoubleVar(value=0.38)
        self.high_slider_var = tk.DoubleVar(value=0.72)
        self.order_var = tk.IntVar(value=4)
        self.rp_var = tk.DoubleVar(value=1.0)
        self.rs_var = tk.DoubleVar(value=40.0)
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load initial audio file or default musical demo
        if initial_file:
            self._load_file(Path(initial_file))
        else:
            self._load_demo("music_synth")

        self._poll_playback_ui()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=BG_FIG, foreground=TEXT_MAIN, font=("Segoe UI", 9))
        style.configure("TFrame", background=BG_FIG)
        style.configure("Panel.TFrame", background=BG_AX)
        style.configure(
            "TLabelframe",
            background=BG_AX,
            foreground="#38bdf8",
            bordercolor="#2a3547",
            relief="solid",
            padding=8,
        )
        style.configure(
            "TLabelframe.Label",
            background=BG_AX,
            foreground="#38bdf8",
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("TLabel", background=BG_AX, foreground=TEXT_MAIN)
        style.configure("Muted.TLabel", background=BG_AX, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("Value.TLabel", background=BG_AX, foreground="#38bdf8", font=("Consolas", 9, "bold"))
        style.configure("Warn.TLabel", background=BG_AX, foreground="#fbbf24", font=("Segoe UI", 8, "bold"))
        style.configure("Status.TLabel", background=BG_FIG, foreground=TEXT_MUTED, font=("Segoe UI", 8))

        style.configure(
            "TButton",
            background="#243044",
            foreground=TEXT_MAIN,
            bordercolor="#334155",
            padding=(8, 4),
        )
        style.map(
            "TButton",
            background=[("active", "#334155"), ("disabled", "#1b2230")],
            foreground=[("disabled", "#64748b")],
        )
        style.configure(
            "Accent.TButton",
            background="#0284c7",
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(10, 5),
        )
        style.map("Accent.TButton", background=[("active", "#0369a1")])

        style.configure(
            "TRadiobutton",
            background=BG_AX,
            foreground=TEXT_MAIN,
            indicatorcolor="#38bdf8",
        )
        style.map("TRadiobutton", background=[("active", BG_AX)])
        style.configure(
            "TCheckbutton",
            background=BG_AX,
            foreground=TEXT_MAIN,
        )
        style.map("TCheckbutton", background=[("active", BG_AX)])

        style.configure(
            "TCombobox",
            fieldbackground="#11161f",
            background="#243044",
            foreground=TEXT_MAIN,
            arrowcolor=TEXT_MAIN,
        )
        style.configure(
            "Horizontal.TScale",
            background=BG_AX,
            troughcolor="#11161f",
        )
        style.configure("TNotebook", background=BG_FIG, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#1e293b",
            foreground=TEXT_MUTED,
            padding=(14, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#0284c7")],
            foreground=[("selected", "#ffffff")],
        )

    def _build_layout(self) -> None:
        main_pane = ttk.Frame(self)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))

        # Left scrollable control sidebar
        sidebar_outer = ttk.Frame(main_pane, width=375, style="Panel.TFrame")
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        sidebar_outer.pack_propagate(False)

        canvas = tk.Canvas(
            sidebar_outer,
            bg=BG_AX,
            highlightthickness=0,
            bd=0,
            width=355,
        )
        vscroll = ttk.Scrollbar(sidebar_outer, orient=tk.VERTICAL, command=canvas.yview)
        self.sidebar = ttk.Frame(canvas, style="Panel.TFrame")

        self.sidebar.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=self.sidebar, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(canvas_window, width=e.width),
        )
        canvas.configure(yscrollcommand=vscroll.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vscroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Allow mouse-wheel scrolling on sidebar
        def _on_mousewheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        self._build_sidebar_controls()

        # Right tabbed visualization area
        right_frame = ttk.Frame(main_pane)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.figures: list[Figure] = []
        self.canvases: list[FigureCanvasTkAgg] = []

        tab_titles = [
            "1. Frequency Response (Bode & Phase)",
            "2. Waveform & Spectrum",
            "3. Spectrogram (Before vs. After)",
        ]
        for title in tab_titles:
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=title)
            fig = Figure(figsize=(8.5, 6.2), dpi=100, facecolor=BG_FIG)
            fig_canvas = FigureCanvasTkAgg(fig, master=tab)
            fig_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            toolbar = NavigationToolbar2Tk(fig_canvas, tab, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side=tk.BOTTOM, fill=tk.X)
            self.figures.append(fig)
            self.canvases.append(fig_canvas)

        # Bottom status bar
        status_bar = ttk.Frame(self)
        status_bar.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.status_label = ttk.Label(
            status_bar,
            text="Ready — load a music file or play the built-in synth loop.",
            style="Status.TLabel",
        )
        self.status_label.pack(side=tk.LEFT)

    def _build_sidebar_controls(self) -> None:
        pad = {"fill": tk.X, "padx": 8, "pady": 4}

        # 1. Audio Source
        src_frame = ttk.LabelFrame(self.sidebar, text="Audio Source & Export")
        src_frame.pack(**pad)

        btn_row = ttk.Frame(src_frame, style="Panel.TFrame")
        btn_row.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(btn_row, text="Open Music...", command=self._on_open_file).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        ttk.Button(btn_row, text="Export Filtered...", command=self._on_export_file).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0)
        )

        ttk.Label(src_frame, text="Built-in Demo Signal:", style="Muted.TLabel").pack(anchor="w")
        demo_combo = ttk.Combobox(
            src_frame,
            textvariable=self.demo_label_var,
            values=list(DEMO_PRESETS.values()),
            state="readonly",
        )
        demo_combo.pack(fill=tk.X, pady=(2, 4))
        demo_combo.bind("<<ComboboxSelected>>", self._on_demo_selected)

        ttk.Checkbutton(
            src_frame,
            text="Peak-normalize exported audio (-0.4 dB)",
            variable=self.normalize_export_var,
        ).pack(anchor="w")

        self.track_info_label = ttk.Label(src_frame, text="No audio loaded", style="Muted.TLabel")
        self.track_info_label.pack(anchor="w", pady=(3, 0))

        # 2. Playback & Live A/B
        play_frame = ttk.LabelFrame(self.sidebar, text="Playback & Live A/B Compare")
        play_frame.pack(**pad)

        ctrl_row = ttk.Frame(play_frame, style="Panel.TFrame")
        ctrl_row.pack(fill=tk.X, pady=(0, 5))
        self.play_btn = ttk.Button(
            ctrl_row, text="▶ Play", style="Accent.TButton", command=self._on_toggle_play
        )
        self.play_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(ctrl_row, text="■ Stop", command=self._on_stop).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Checkbutton(
            ctrl_row, text="Loop", variable=self.loop_var, command=self._on_loop_changed
        ).pack(side=tk.LEFT)

        ab_row = ttk.Frame(play_frame, style="Panel.TFrame")
        ab_row.pack(fill=tk.X, pady=(2, 4))
        ttk.Label(ab_row, text="Listen:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(
            ab_row,
            text="A: Original",
            value="original",
            variable=self.ab_mode_var,
            command=self._on_ab_changed,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            ab_row,
            text="B: Filtered",
            value="filtered",
            variable=self.ab_mode_var,
            command=self._on_ab_changed,
        ).pack(side=tk.LEFT)

        seek_row = ttk.Frame(play_frame, style="Panel.TFrame")
        seek_row.pack(fill=tk.X)
        self.seek_scale = ttk.Scale(
            seek_row,
            from_=0.0,
            to=1.0,
            variable=self.progress_var,
            command=self._on_seek_drag,
        )
        self.seek_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.seek_scale.bind("<ButtonPress-1>", lambda _e: setattr(self, "_seeking", True))
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_release)
        self.time_label = ttk.Label(seek_row, text="00:00 / 00:00", style="Muted.TLabel")
        self.time_label.pack(side=tk.RIGHT, padx=(6, 0))

        # 3. Filter Band & Approximation Family
        filt_frame = ttk.LabelFrame(self.sidebar, text="Filter Type & Non-Ideal Model")
        filt_frame.pack(**pad)

        band_row = ttk.Frame(filt_frame, style="Panel.TFrame")
        band_row.pack(fill=tk.X, pady=(0, 6))
        for band_key, band_short in BAND_OPTIONS:
            ttk.Radiobutton(
                band_row,
                text=band_short,
                value=band_key,
                variable=self.band_var,
                command=self._on_filter_control_changed,
            ).pack(side=tk.LEFT, expand=True)

        ttk.Label(filt_frame, text="Approximation Family:", style="Muted.TLabel").pack(anchor="w")
        fam_combo = ttk.Combobox(
            filt_frame,
            textvariable=self.family_label_var,
            values=[FAMILY_LABELS[f] for f in FAMILY_ORDER],
            state="readonly",
        )
        fam_combo.pack(fill=tk.X, pady=(2, 4))
        fam_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_filter_control_changed())

        self.family_desc_label = ttk.Label(
            filt_frame,
            text=FAMILY_DESCRIPTIONS["butterworth"],
            style="Muted.TLabel",
            wraplength=325,
            justify=tk.LEFT,
        )
        self.family_desc_label.pack(anchor="w", pady=(0, 6))

        ttk.Checkbutton(
            filt_frame,
            text="Zero-Phase Filtering (sosfiltfilt, 2x roll-off)",
            variable=self.zero_phase_var,
            command=self._on_filter_control_changed,
        ).pack(anchor="w")
        ttk.Checkbutton(
            filt_frame,
            text="Overlay Ideal Brick-Wall Reference",
            variable=self.show_ideal_var,
            command=self._on_plot_option_changed,
        ).pack(anchor="w")
        ttk.Checkbutton(
            filt_frame,
            text="Compare All 5 IIR Families on Bode Plot",
            variable=self.compare_all_var,
            command=self._on_plot_option_changed,
        ).pack(anchor="w")

        ph_row = ttk.Frame(filt_frame, style="Panel.TFrame")
        ph_row.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(ph_row, text="Bottom Bode:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(
            ph_row,
            text="Phase (deg)",
            value="phase",
            variable=self.phase_mode_var,
            command=self._on_plot_option_changed,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            ph_row,
            text="Group Delay (ms)",
            value="group_delay",
            variable=self.phase_mode_var,
            command=self._on_plot_option_changed,
        ).pack(side=tk.LEFT)

        # 4. Live Parameter Sliders
        param_frame = ttk.LabelFrame(self.sidebar, text="Live Filter Parameters")
        param_frame.pack(**pad)

        # Single cutoff (LPF / HPF)
        self.cutoff_block = ttk.Frame(param_frame, style="Panel.TFrame")
        self.cutoff_block.pack(fill=tk.X, pady=(0, 4))
        c_hdr = ttk.Frame(self.cutoff_block, style="Panel.TFrame")
        c_hdr.pack(fill=tk.X)
        ttk.Label(c_hdr, text="Cutoff Frequency (fc):").pack(side=tk.LEFT)
        self.cutoff_val_lbl = ttk.Label(c_hdr, text="1.00 kHz", style="Value.TLabel")
        self.cutoff_val_lbl.pack(side=tk.RIGHT)
        self.cutoff_scale = ttk.Scale(
            self.cutoff_block,
            from_=0.0,
            to=1.0,
            variable=self.cutoff_slider_var,
            command=self._on_slider_moved,
        )
        self.cutoff_scale.pack(fill=tk.X)

        # Dual cutoff (BPF / BSF)
        self.band_block = ttk.Frame(param_frame, style="Panel.TFrame")
        l_hdr = ttk.Frame(self.band_block, style="Panel.TFrame")
        l_hdr.pack(fill=tk.X)
        ttk.Label(l_hdr, text="Low Cutoff (f_low):").pack(side=tk.LEFT)
        self.low_val_lbl = ttk.Label(l_hdr, text="300 Hz", style="Value.TLabel")
        self.low_val_lbl.pack(side=tk.RIGHT)
        self.low_scale = ttk.Scale(
            self.band_block,
            from_=0.0,
            to=1.0,
            variable=self.low_slider_var,
            command=self._on_low_slider_moved,
        )
        self.low_scale.pack(fill=tk.X, pady=(0, 4))

        h_hdr = ttk.Frame(self.band_block, style="Panel.TFrame")
        h_hdr.pack(fill=tk.X)
        ttk.Label(h_hdr, text="High Cutoff (f_high):").pack(side=tk.LEFT)
        self.high_val_lbl = ttk.Label(h_hdr, text="3.00 kHz", style="Value.TLabel")
        self.high_val_lbl.pack(side=tk.RIGHT)
        self.high_scale = ttk.Scale(
            self.band_block,
            from_=0.0,
            to=1.0,
            variable=self.high_slider_var,
            command=self._on_high_slider_moved,
        )
        self.high_scale.pack(fill=tk.X, pady=(0, 4))

        # Order N
        self.order_hdr = ttk.Frame(param_frame, style="Panel.TFrame")
        self.order_hdr.pack(fill=tk.X)
        ttk.Label(self.order_hdr, text="Filter Order (N):").pack(side=tk.LEFT)
        self.order_val_lbl = ttk.Label(self.order_hdr, text="4", style="Value.TLabel")
        self.order_val_lbl.pack(side=tk.RIGHT)
        self.order_scale = ttk.Scale(
            param_frame,
            from_=1,
            to=12,
            variable=self.order_var,
            command=self._on_order_moved,
        )
        self.order_scale.pack(fill=tk.X, pady=(0, 4))

        # Passband Ripple Rp
        rp_hdr = ttk.Frame(param_frame, style="Panel.TFrame")
        rp_hdr.pack(fill=tk.X)
        ttk.Label(rp_hdr, text="Passband Ripple Rp (Cheby I / Ellip):").pack(side=tk.LEFT)
        self.rp_val_lbl = ttk.Label(rp_hdr, text="1.0 dB", style="Value.TLabel")
        self.rp_val_lbl.pack(side=tk.RIGHT)
        self.rp_scale = ttk.Scale(
            param_frame,
            from_=0.1,
            to=10.0,
            variable=self.rp_var,
            command=self._on_slider_moved,
        )
        self.rp_scale.pack(fill=tk.X, pady=(0, 4))

        # Stopband Attenuation Rs
        rs_hdr = ttk.Frame(param_frame, style="Panel.TFrame")
        rs_hdr.pack(fill=tk.X)
        ttk.Label(rs_hdr, text="Stopband Atten Rs (Cheby II / Ellip):").pack(side=tk.LEFT)
        self.rs_val_lbl = ttk.Label(rs_hdr, text="40 dB", style="Value.TLabel")
        self.rs_val_lbl.pack(side=tk.RIGHT)
        self.rs_scale = ttk.Scale(
            param_frame,
            from_=10.0,
            to=100.0,
            variable=self.rs_var,
            command=self._on_slider_moved,
        )
        self.rs_scale.pack(fill=tk.X, pady=(0, 6))

        # Quick musical presets
        preset_row = ttk.Frame(param_frame, style="Panel.TFrame")
        preset_row.pack(fill=tk.X)
        ttk.Button(
            preset_row,
            text="Warm LPF",
            command=lambda: self._apply_preset("lowpass", "butterworth", 750.0, 300.0, 3000.0, 4),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(
            preset_row,
            text="Bass Cut",
            command=lambda: self._apply_preset("highpass", "cheby1", 500.0, 300.0, 3000.0, 4),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(
            preset_row,
            text="Radio BPF",
            command=lambda: self._apply_preset("bandpass", "elliptic", 1000.0, 350.0, 3200.0, 4),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(
            preset_row,
            text="Mid Scoop",
            command=lambda: self._apply_preset("bandstop", "cheby2", 1000.0, 600.0, 2400.0, 4),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        # 5. Live Metrics Readout
        metrics_frame = ttk.LabelFrame(self.sidebar, text="Filter & Signal Metrics")
        metrics_frame.pack(**pad)
        self.metrics_text = ttk.Label(
            metrics_frame,
            text="Loading...",
            style="Muted.TLabel",
            justify=tk.LEFT,
            font=("Consolas", 8),
        )
        self.metrics_text.pack(anchor="w")
        self.clip_warn_label = ttk.Label(metrics_frame, text="", style="Warn.TLabel")
        self.clip_warn_label.pack(anchor="w", pady=(3, 0))

    def _current_family(self) -> FilterFamily:
        label = self.family_label_var.get()
        for key, val in FAMILY_LABELS.items():
            if val == label:
                return key
        return "butterworth"

    def _current_config(self) -> FilterConfig:
        fs = self.track.sample_rate if self.track else 44100
        cfg = FilterConfig(
            band=self.band_var.get(),  # type: ignore[arg-type]
            family=self._current_family(),
            cutoff_hz=_slider_to_hz(self.cutoff_slider_var.get(), self.fmin_hz, self.fmax_hz),
            low_cut_hz=_slider_to_hz(self.low_slider_var.get(), self.fmin_hz, self.fmax_hz),
            high_cut_hz=_slider_to_hz(self.high_slider_var.get(), self.fmin_hz, self.fmax_hz),
            order=max(1, int(round(self.order_var.get()))),
            rp_db=float(self.rp_var.get()),
            rs_db=float(self.rs_var.get()),
            zero_phase=bool(self.zero_phase_var.get()),
        )
        return validate_config(cfg, fs)

    def _sync_control_states(self) -> None:
        band = self.band_var.get()
        fam = self._current_family()

        # Toggle single-cutoff vs dual-cutoff sliders
        if band in ("lowpass", "highpass"):
            self.band_block.pack_forget()
            if not self.cutoff_block.winfo_manager():
                self.cutoff_block.pack(fill=tk.X, pady=(0, 4), before=self.order_hdr)
        else:
            self.cutoff_block.pack_forget()
            if not self.band_block.winfo_manager():
                self.band_block.pack(fill=tk.X, pady=(0, 4), before=self.order_hdr)

        self.family_desc_label.configure(text=FAMILY_DESCRIPTIONS[fam])

        # Enable/disable order, Rp, Rs appropriately
        self.order_scale.state(["disabled"] if fam == "ideal" else ["!disabled"])
        self.rp_scale.state(
            ["!disabled"] if fam in ("cheby1", "elliptic") else ["disabled"]
        )
        self.rs_scale.state(
            ["!disabled"] if fam in ("cheby2", "elliptic") else ["disabled"]
        )

        # Update numeric labels
        fc = _slider_to_hz(self.cutoff_slider_var.get(), self.fmin_hz, self.fmax_hz)
        fl = _slider_to_hz(self.low_slider_var.get(), self.fmin_hz, self.fmax_hz)
        fh = _slider_to_hz(self.high_slider_var.get(), self.fmin_hz, self.fmax_hz)
        self.cutoff_val_lbl.configure(text=_fmt_freq(fc))
        self.low_val_lbl.configure(text=_fmt_freq(fl))
        self.high_val_lbl.configure(text=_fmt_freq(fh))
        self.order_val_lbl.configure(
            text="∞ (FFT)" if fam == "ideal" else str(int(round(self.order_var.get())))
        )
        self.rp_val_lbl.configure(text=f"{self.rp_var.get():.1f} dB")
        self.rs_val_lbl.configure(text=f"{self.rs_var.get():.0f} dB")

    def _apply_preset(
        self,
        band: FilterBand,
        family: FilterFamily,
        fc: float,
        fl: float,
        fh: float,
        order: int,
    ) -> None:
        self._suppress_callbacks = True
        try:
            self.band_var.set(band)
            self.family_label_var.set(FAMILY_LABELS[family])
            self.cutoff_slider_var.set(_hz_to_slider(fc, self.fmin_hz, self.fmax_hz))
            self.low_slider_var.set(_hz_to_slider(fl, self.fmin_hz, self.fmax_hz))
            self.high_slider_var.set(_hz_to_slider(fh, self.fmin_hz, self.fmax_hz))
            self.order_var.set(order)
        finally:
            self._suppress_callbacks = False
        self._sync_control_states()
        self._recompute_and_refresh()

    def _load_track(self, track: AudioTrack) -> None:
        self.player.stop()
        self.track = track
        self.fmin_hz = 20.0
        self.fmax_hz = max(500.0, min(20000.0, 0.48 * track.sample_rate))

        # Re-map default cutoffs cleanly within track Nyquist range
        self._suppress_callbacks = True
        try:
            self.cutoff_slider_var.set(_hz_to_slider(min(1200.0, 0.35 * self.fmax_hz), self.fmin_hz, self.fmax_hz))
            self.low_slider_var.set(_hz_to_slider(min(300.0, 0.15 * self.fmax_hz), self.fmin_hz, self.fmax_hz))
            self.high_slider_var.set(_hz_to_slider(min(3200.0, 0.65 * self.fmax_hz), self.fmin_hz, self.fmax_hz))
        finally:
            self._suppress_callbacks = False

        self.orig_mono = track.mono_mix()
        ch_str = "Stereo" if track.channels == 2 else f"{track.channels} ch"
        self.track_info_label.configure(
            text=f"{track.name}  |  {track.sample_rate} Hz, {ch_str}, {track.duration_sec:.1f} s"
        )
        self._sync_control_states()
        self._recompute_and_refresh(reset_player=True)
        self.status_label.configure(text=f"Loaded: {track.name}")

    def _load_demo(self, preset_key: str) -> None:
        track = generate_demo_track(preset_key, duration=6.0, fs=44100)
        self._load_track(track)

    def _load_file(self, path: Path) -> None:
        try:
            track = load_audio(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Load Error", f"Could not load audio file:\n{exc}")
            return
        self._load_track(track)

    # --- Event handlers ---
    def _on_open_file(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Music or Audio File",
            filetypes=SUPPORTED_AUDIO_FILETYPES,
        )
        if selected:
            self._load_file(Path(selected))

    def _on_export_file(self) -> None:
        if self.track is None:
            return
        cfg = self._current_config()
        default_name = f"filtered_{cfg.band}_{cfg.family}.wav"
        dest = filedialog.asksaveasfilename(
            title="Export Filtered Audio",
            initialfile=default_name,
            defaultextension=".wav",
            filetypes=[
                ("WAV Audio", "*.wav"),
                ("FLAC Audio", "*.flac"),
                ("OGG Audio", "*.ogg"),
            ],
        )
        if not dest:
            return
        try:
            save_audio(
                dest,
                self.filtered_samples,
                self.track.sample_rate,
                normalize=bool(self.normalize_export_var.get()),
            )
            self.status_label.configure(text=f"Exported filtered audio to {Path(dest).name}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Export Error", f"Failed to export audio:\n{exc}")

    def _on_demo_selected(self, _event: object) -> None:
        label = self.demo_label_var.get()
        for key, val in DEMO_PRESETS.items():
            if val == label:
                self._load_demo(key)
                return

    def _on_toggle_play(self) -> None:
        if self.player.is_playing:
            self.player.pause()
            self.play_btn.configure(text="▶ Play")
            self.status_label.configure(text="Playback paused.")
        else:
            ok = self.player.play()
            if ok:
                self.play_btn.configure(text="⏸ Pause")
                mode = "Original (A)" if self.ab_mode_var.get() == "original" else "Filtered (B)"
                self.status_label.configure(text=f"Playing: {mode}")
            else:
                messagebox.showwarning(
                    "Audio Device Unavailable",
                    f"Could not start audio playback:\n{self.player.last_error}\n\n"
                    "Visual filter analysis and export still work normally.",
                )

    def _on_stop(self) -> None:
        self.player.stop()
        self.play_btn.configure(text="▶ Play")
        self.progress_var.set(0.0)
        self.status_label.configure(text="Playback stopped.")

    def _on_loop_changed(self) -> None:
        self.player.set_loop(bool(self.loop_var.get()))

    def _on_ab_changed(self) -> None:
        mode = self.ab_mode_var.get()
        self.player.set_source_mode("original" if mode == "original" else "filtered")
        if self.player.is_playing:
            label = "Original (A)" if mode == "original" else "Filtered (B)"
            self.status_label.configure(text=f"Playing: {label}")

    def _on_seek_drag(self, _val: str) -> None:
        if self._seeking and self.track:
            cur = self.progress_var.get() * self.track.duration_sec
            self.time_label.configure(
                text=f"{_fmt_time(cur)} / {_fmt_time(self.track.duration_sec)}"
            )

    def _on_seek_release(self, _event: object) -> None:
        self._seeking = False
        self.player.seek_fraction(self.progress_var.get())

    def _on_filter_control_changed(self) -> None:
        if self._suppress_callbacks:
            return
        self._sync_control_states()
        self._schedule_recompute(delay_ms=20)

    def _on_plot_option_changed(self) -> None:
        self._dirty_tabs[0] = True
        self._render_active_tab()

    def _on_order_moved(self, val: str) -> None:
        if self._suppress_callbacks:
            return
        rounded = int(round(float(val)))
        if rounded != self.order_var.get():
            self.order_var.set(rounded)
        self._sync_control_states()
        self._schedule_recompute(delay_ms=70)

    def _on_low_slider_moved(self, _val: str) -> None:
        if self._suppress_callbacks:
            return
        lo = self.low_slider_var.get()
        hi = self.high_slider_var.get()
        if lo >= hi - 0.03:
            self.high_slider_var.set(min(1.0, lo + 0.03))
            if self.high_slider_var.get() <= lo + 0.01:
                self.low_slider_var.set(max(0.0, hi - 0.03))
        self._sync_control_states()
        self._schedule_recompute(delay_ms=75)

    def _on_high_slider_moved(self, _val: str) -> None:
        if self._suppress_callbacks:
            return
        lo = self.low_slider_var.get()
        hi = self.high_slider_var.get()
        if hi <= lo + 0.03:
            self.low_slider_var.set(max(0.0, hi - 0.03))
            if self.low_slider_var.get() >= hi - 0.01:
                self.high_slider_var.set(min(1.0, lo + 0.03))
        self._sync_control_states()
        self._schedule_recompute(delay_ms=75)

    def _on_slider_moved(self, _val: str) -> None:
        if self._suppress_callbacks:
            return
        self._sync_control_states()
        self._schedule_recompute(delay_ms=75)

    def _schedule_recompute(self, delay_ms: int = 75) -> None:
        if self._debounce_after_id is not None:
            self.after_cancel(self._debounce_after_id)
        self._debounce_after_id = self.after(delay_ms, self._recompute_and_refresh)

    def _recompute_and_refresh(self, reset_player: bool = False) -> None:
        self._debounce_after_id = None
        if self.track is None:
            return

        cfg = self._current_config()
        fs = self.track.sample_rate

        self.filtered_samples = apply_filter(self.track.samples, fs, cfg)
        self.filt_mono = (
            self.filtered_samples[:, 0]
            if self.filtered_samples.shape[1] == 1
            else np.mean(self.filtered_samples, axis=1)
        )

        if reset_player:
            self.player.set_tracks(self.track.samples, self.filtered_samples, fs)
            self.player.set_loop(bool(self.loop_var.get()))
            self.player.set_source_mode(
                "original" if self.ab_mode_var.get() == "original" else "filtered"
            )
            self.play_btn.configure(text="▶ Play")
        else:
            self.player.update_filtered(self.filtered_samples)

        metrics = compute_metrics(self.orig_mono, self.filt_mono, fs, cfg)
        eff_ord = "∞ (FFT)" if metrics.effective_order is None else str(metrics.effective_order)
        self.metrics_text.configure(
            text=(
                f"Cutoff / Band   : {metrics.cutoff_summary}\n"
                f"Effective Order : {eff_ord}\n"
                f"Input RMS       : {metrics.input_rms_db:6.1f} dBFS\n"
                f"Output RMS      : {metrics.output_rms_db:6.1f} dBFS ({metrics.energy_change_db:+.1f} dB)\n"
                f"Passband Ripple : {metrics.passband_ripple_db:6.2f} dB (measured)\n"
                f"Stopband Atten  : {metrics.stopband_attenuation_db:6.1f} dB (median)\n"
                f"Peak (In -> Out): {metrics.peak_in:.2f} -> {metrics.peak_out:.2f}"
            )
        )
        if metrics.clipping_risk:
            self.clip_warn_label.configure(
                text="⚠ Peak > 1.0 (ringing/ripple boost) — enable Normalize on Export"
            )
        else:
            self.clip_warn_label.configure(text="")

        self._dirty_tabs = [True, True, True]
        self._render_active_tab()

    def _on_tab_changed(self, _event: object) -> None:
        self._render_active_tab()

    def _render_active_tab(self) -> None:
        if self.track is None:
            return
        idx = self.notebook.index(self.notebook.select())
        if not self._dirty_tabs[idx]:
            return

        cfg = self._current_config()
        fs = self.track.sample_rate
        fig = self.figures[idx]

        if idx == 0:
            ph_mode: PhaseViewMode = (
                "group_delay" if self.phase_mode_var.get() == "group_delay" else "phase"
            )
            render_frequency_response(
                fig,
                cfg,
                fs,
                show_ideal=bool(self.show_ideal_var.get()),
                compare_all=bool(self.compare_all_var.get()),
                phase_mode=ph_mode,
            )
        elif idx == 1:
            render_signal_and_spectrum(fig, self.orig_mono, self.filt_mono, fs, cfg)
        elif idx == 2:
            render_spectrograms(fig, self.orig_mono, self.filt_mono, fs, cfg)

        self.canvases[idx].draw_idle()
        self._dirty_tabs[idx] = False

    def _poll_playback_ui(self) -> None:
        if self.track is not None:
            cur, total = self.player.get_position()
            if not self._seeking and total > 0:
                self.progress_var.set(min(1.0, max(0.0, cur / total)))
                self.time_label.configure(text=f"{_fmt_time(cur)} / {_fmt_time(total)}")
            if not self.player.is_playing and self.play_btn.cget("text") != "▶ Play":
                self.play_btn.configure(text="▶ Play")
        self.after(100, self._poll_playback_ui)

    def _on_close(self) -> None:
        self.player.close()
        self.destroy()
