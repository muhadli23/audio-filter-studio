"""Interactive Tkinter desktop GUI for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import queue
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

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
    FilterMetrics,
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
    SpectrogramScale,
    render_frequency_response,
    render_signal_and_spectrum,
    render_spectrograms,
)

# Studio Dark Theme Tokens (all text pairs verified >= 4.5:1 WCAG AA)
BG_BAR = "#131a25"
BG_CONTROL = "#1f2937"
BG_CONTROL_HOVER = "#2a384c"
BG_INPUT = "#0c1118"
BORDER_SUBTLE = "#2b374b"
ACCENT_BG = "#0369a1"        # #ffffff on #0369a1 = 5.93:1 (WCAG AA)
ACCENT_HOVER = "#075985"     # #ffffff on #075985 = 7.52:1
ACCENT_CYAN = "#38bdf8"      # #38bdf8 on #171f2b = 7.9:1
TEXT_DISABLED = "#52627a"
WARN_AMBER = "#fbbf24"
CLIP_ACTIVE_BG = "#991b1b"
CLIP_ACTIVE_FG = "#fef2f2"
CLIP_IDLE_BG = "#1b2432"
CLIP_IDLE_FG = "#64748b"

FAMILY_DESCRIPTIONS: dict[FilterFamily, str] = {
    "butterworth": "Maximally flat passband; smooth monotonic roll-off (-20N dB/dec).",
    "cheby1": "Equiripple passband (Rp); steeper cutoff roll-off than Butterworth.",
    "cheby2": "Flat passband with equiripple stopband (Rs) and transmission zeros.",
    "elliptic": "Sharpest possible transition for order N; ripples in both bands.",
    "bessel": "Maximally flat group delay; best transient preservation, gentlest roll-off.",
    "ideal": "FFT brick-wall reference; infinite roll-off but exhibits Gibbs ringing.",
}

BAND_OPTIONS: list[tuple[FilterBand, str]] = [
    ("lowpass", "Low-Pass (LPF)"),
    ("highpass", "High-Pass (HPF)"),
    ("bandpass", "Band-Pass (BPF)"),
    ("bandstop", "Notch (BSF)"),
]

FAMILY_ORDER: list[FilterFamily] = [
    "butterworth",
    "cheby1",
    "cheby2",
    "elliptic",
    "bessel",
    "ideal",
]

DEFAULT_CONFIG = FilterConfig(
    band="lowpass",
    family="butterworth",
    cutoff_hz=1200.0,
    low_cut_hz=300.0,
    high_cut_hz=3200.0,
    order=4,
    rp_db=1.0,
    rs_db=40.0,
    zero_phase=False,
)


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


def _parse_freq_hz(raw: str) -> float | None:
    """Parse frequency strings like '60', '60 Hz', '1.2k', or '1.25 kHz'."""
    text = raw.strip().lower().replace(",", ".")
    match = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(khz|k|hz)?$", text)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2) or ""
    if unit in ("k", "khz"):
        val *= 1000.0
    return val


def _fmt_time(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    return f"{m:02d}:{s:02d}"


def _format_audio_error(exc: Exception, action: str) -> str:
    """Translate raw library exceptions into plain-language recovery guidance."""
    raw = str(exc)
    low = raw.lower()
    if isinstance(exc, PermissionError) or "permission" in low:
        hint = "Check file/folder write permissions or choose a different folder."
    elif "format not recognised" in low or "unsupported" in low or "libsndfile" in low:
        hint = (
            "Supported formats are WAV, MP3, FLAC, OGG, and AIFF. "
            "If this is an M4A/AAC file, convert it to WAV or FLAC first."
        )
    elif "device" in low or "portaudio" in low:
        hint = (
            "Verify your default audio output device is connected and not locked by another app. "
            "Visual analysis and audio export still work normally."
        )
    else:
        hint = "Try a different audio file or switch to one of the built-in demo signals."
    return f"Could not {action}.\n\n{hint}\n\nDetails: {raw}"


def _build_app_icon(root: tk.Misc) -> tk.PhotoImage:
    """Create a crisp 32x32 dark-studio waveform icon without external assets."""
    size = 32
    img = tk.PhotoImage(master=root, width=size, height=size)
    bg = "#0f141d"
    border = "#38bdf8"
    img.put(bg, to=(0, 0, size, size))
    for i in range(size):
        img.put(border, to=(i, 0, i + 1, 2))
        img.put(border, to=(i, size - 2, i + 1, size))
        img.put(border, to=(0, i, 2, i + 1))
        img.put(border, to=(size - 2, i, size, i + 1))
    # Draw stylized LPF Bode curve + cutoff marker
    for x in range(4, size - 4):
        norm_x = (x - 4) / float(size - 9)
        if norm_x < 0.55:
            y = 10
        else:
            drop = (norm_x - 0.55) / 0.45
            y = int(round(10 + 14 * (drop ** 1.6)))
        y = max(4, min(size - 5, y))
        img.put("#38bdf8", to=(x, y - 1, x + 1, y + 2))
    # Amber ideal corner
    for x in range(4, 18):
        img.put("#fbbf24", to=(x, 8, x + 1, 9))
    for y in range(8, 25, 2):
        img.put("#fbbf24", to=(17, y, 18, y + 1))
    return img


def _build_checkbox_icons(root: tk.Misc) -> dict[str, tk.PhotoImage]:
    """Generate crisp 14x14 dark-theme checkbox icons (unchecked/checked/disabled)."""

    def _make_box(fill: str, border: str, check: str | None) -> tk.PhotoImage:
        img = tk.PhotoImage(master=root, width=14, height=14)
        img.put(border, to=(0, 0, 14, 14))
        img.put(fill, to=(1, 1, 13, 13))
        if check:
            pts = [
                (3, 7), (4, 8), (5, 9), (6, 10),
                (7, 9), (8, 8), (9, 7), (10, 6), (11, 5),
            ]
            for px, py in pts:
                img.put(check, to=(px, py, px + 1, py + 2))
        return img

    return {
        "off": _make_box(BG_INPUT, "#475569", None),
        "on": _make_box(ACCENT_BG, ACCENT_CYAN, "#ffffff"),
        "off_dis": _make_box("#131a25", "#2b374b", None),
        "on_dis": _make_box("#1e3a4c", "#334155", "#94a3b8"),
    }


def _enable_windows_dark_titlebar(window: tk.Tk | tk.Toplevel) -> None:
    """Apply dark title bar on Windows 10/11 when supported."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        val = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:  # noqa: BLE001
        pass


class _Tooltip:
    """Lightweight dark-themed hover tooltip."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 420) -> None:
        self._widget = widget
        self._text = text
        self._delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: object = None) -> None:
        self._cancel()
        self._after_id = self._widget.after(self._delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self._widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        if self._tip is not None or not self._widget.winfo_exists():
            return
        x = self._widget.winfo_rootx() + 12
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 6
        tip = tk.Toplevel(self._widget)
        tip.wm_overrideredirect(True)
        tip.configure(bg=BORDER_SUBTLE)
        lbl = tk.Label(
            tip,
            text=self._text,
            bg="#0b111b",
            fg=TEXT_MAIN,
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            wraplength=260,
            padx=8,
            pady=5,
        )
        lbl.pack(padx=1, pady=1)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _event: object = None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


class _DarkCheckbutton(tk.Checkbutton):
    """Dark-theme checkbox with crisp drawn checkmark icons (never inverted)."""

    def __init__(
        self,
        master: tk.Misc,
        text: str,
        variable: tk.BooleanVar,
        icons: dict[str, tk.PhotoImage],
        bg: str = BG_AX,
        command: Callable[[], None] | None = None,
        font: tuple[str, int] = ("Segoe UI", 9),
    ) -> None:
        self._icons = icons
        self._var = variable
        self._enabled = True
        self._user_cmd = command
        super().__init__(
            master,
            text=f" {text}",
            variable=variable,
            image=icons["off"],
            selectimage=icons["on"],
            compound=tk.LEFT,
            indicatoron=False,
            relief=tk.FLAT,
            overrelief=tk.FLAT,
            bd=0,
            bg=bg,
            fg=TEXT_MAIN,
            activebackground=bg,
            activeforeground="#ffffff",
            selectcolor=bg,
            disabledforeground=TEXT_DISABLED,
            highlightthickness=1,
            highlightbackground=bg,
            highlightcolor=ACCENT_CYAN,
            anchor="w",
            cursor="hand2",
            font=font,
            padx=2,
            pady=2,
            command=self._on_click,
        )
        self._var.trace_add("write", lambda *_a: self._refresh_icon())
        self._refresh_icon()

    def _on_click(self) -> None:
        self._refresh_icon()
        if self._user_cmd is not None:
            self._user_cmd()

    def _refresh_icon(self) -> None:
        checked = bool(self._var.get())
        if self._enabled:
            img = self._icons["on"] if checked else self._icons["off"]
        else:
            img = self._icons["on_dis"] if checked else self._icons["off_dis"]
        self.configure(image=img, selectimage=img)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self.configure(
            state=tk.NORMAL if self._enabled else tk.DISABLED,
            cursor="hand2" if self._enabled else "arrow",
        )
        self._refresh_icon()


class _SegmentedControl(tk.Frame):
    """High-contrast segmented toggle group (row or 2x2 grid) replacing inverted clam radios."""

    def __init__(
        self,
        master: tk.Misc,
        options: list[tuple[str, str]],
        variable: tk.StringVar,
        command: Callable[[], None] | None = None,
        columns: int | None = None,
        bg: str = BG_AX,
        font: tuple[str, int] | tuple[str, int, str] = ("Segoe UI", 8, "bold"),
        padx: int = 8,
        pady: int = 4,
    ) -> None:
        super().__init__(master, bg=BORDER_SUBTLE, bd=0, highlightthickness=0)
        self._var = variable
        self._cmd = command
        self._buttons: dict[str, tk.Button] = {}
        self._outer_bg = bg

        cols = columns if columns is not None else len(options)
        for c in range(cols):
            self.columnconfigure(c, weight=1, uniform="seg")

        for idx, (val, label) in enumerate(options):
            r, c = divmod(idx, cols)
            btn = tk.Button(
                self,
                text=label,
                font=font,
                relief=tk.FLAT,
                bd=0,
                padx=padx,
                pady=pady,
                cursor="hand2",
                takefocus=True,
                highlightthickness=1,
                highlightbackground=BORDER_SUBTLE,
                highlightcolor=ACCENT_CYAN,
                command=lambda v=val: self._select(v),
            )
            btn.grid(row=r, column=c, sticky="nsew", padx=1, pady=1)
            self._buttons[val] = btn

        self._var.trace_add("write", lambda *_a: self.refresh())
        self.refresh()

    def _select(self, value: str) -> None:
        if self._var.get() != value:
            self._var.set(value)
        self.refresh()
        if self._cmd is not None:
            self._cmd()

    def refresh(self) -> None:
        active_val = self._var.get()
        for val, btn in self._buttons.items():
            if val == active_val:
                btn.configure(
                    bg=ACCENT_BG,
                    fg="#ffffff",
                    activebackground=ACCENT_HOVER,
                    activeforeground="#ffffff",
                )
            else:
                btn.configure(
                    bg=BG_CONTROL,
                    fg="#cbd5e1",
                    activebackground=BG_CONTROL_HOVER,
                    activeforeground="#ffffff",
                )


class _DarkNavigationToolbar(NavigationToolbar2Tk):
    """Compact dark-themed Matplotlib toolbar with crisp dark buttons (no black-on-dark icons)."""

    toolitems = tuple(
        item
        for item in NavigationToolbar2Tk.toolitems
        if item[0] not in ("Subplots", "Customize")
    )

    _SHORT_LABELS: dict[str, str] = {
        "Home": "Reset View",
        "Back": "Back",
        "Forward": "Fwd",
        "Pan": "Pan",
        "Zoom": "Zoom",
        "Save": "Save PNG",
    }

    def __init__(self, canvas: FigureCanvasTkAgg, window: tk.Misc) -> None:
        super().__init__(canvas, window, pack_toolbar=False)
        self._apply_dark_chrome()

    def _Button(self, text: str, image_file: str, toggle: bool, command: Callable[[], None]) -> tk.Widget:
        label = self._SHORT_LABELS.get(text, text)
        common: dict[str, object] = {
            "master": self,
            "text": label,
            "command": command,
            "bg": BG_CONTROL,
            "fg": TEXT_MAIN,
            "activebackground": BG_CONTROL_HOVER,
            "activeforeground": "#ffffff",
            "disabledforeground": TEXT_DISABLED,
            "font": ("Segoe UI", 8),
            "relief": tk.FLAT,
            "bd": 0,
            "padx": 8,
            "pady": 3,
            "cursor": "hand2",
            "highlightthickness": 1,
            "highlightbackground": BORDER_SUBTLE,
            "highlightcolor": ACCENT_CYAN,
        }
        if toggle:
            var = tk.IntVar(master=self)
            b = tk.Checkbutton(
                **common,
                indicatoron=False,
                selectcolor=ACCENT_BG,
                variable=var,
            )
            b.var = var  # type: ignore[attr-defined]
        else:
            b = tk.Button(**common)
        b.pack(side=tk.LEFT, padx=(0, 3), pady=2)
        return b

    def _Spacer(self) -> tk.Frame:
        s = tk.Frame(self, height="18p", width=1, bg=BORDER_SUBTLE)
        s.pack(side=tk.LEFT, padx=4, pady=3)
        return s

    def _apply_dark_chrome(self) -> None:
        self.configure(bg=BG_FIG, bd=0, highlightthickness=0, padx=4, pady=1)
        for child in self.winfo_children():
            cls = child.winfo_class()
            if cls == "Label":
                child.configure(
                    bg=BG_FIG,
                    fg=TEXT_MUTED,
                    font=("Consolas", 8),
                )
            elif cls == "Frame":
                child.configure(bg=BORDER_SUBTLE)
        if hasattr(self, "_message_label"):
            try:
                self._message_label.configure(
                    bg=BG_FIG,
                    fg=TEXT_MUTED,
                    font=("Consolas", 8),
                )
            except tk.TclError:
                pass


class AudioFilterStudioApp(tk.Tk):
    """Main Tkinter desktop window for shaping audio signals with non-ideal filters."""

    def __init__(self, initial_file: str | Path | None = None) -> None:
        super().__init__()
        self.title("Non-Ideal Audio Filter Studio — LPF / HPF / BPF / BSF")
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        init_w = min(1340, max(1080, screen_w - 60))
        init_h = min(820, max(700, screen_h - 80))
        self.geometry(f"{init_w}x{init_h}")
        self.minsize(1080, 700)
        self.configure(bg=BG_FIG)

        self._app_icon = _build_app_icon(self)
        try:
            self.iconphoto(True, self._app_icon)
        except tk.TclError:
            pass
        _enable_windows_dark_titlebar(self)

        self._cb_icons = _build_checkbox_icons(self)
        self._configure_styles()

        # Audio & DSP state
        self.player = AudioPlayer()
        self.track: AudioTrack | None = None
        self.filtered_samples: np.ndarray = np.zeros((1, 2), dtype=np.float64)
        self.orig_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self.filt_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self.fmin_hz = 20.0
        self.fmax_hz = 20000.0
        self._has_loaded_initial = False
        self._last_clipping_risk = False

        self._debounce_after_id: str | None = None
        self._seeking = False
        self._updating_progress = False
        self._suppress_callbacks = False
        self._dirty_tabs = [True, True, True]
        self._compute_gen = 0
        self._load_gen = 0
        self._is_busy = False
        self._closed = False
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._undo_stack: list[FilterConfig] = []
        self._last_applied_cfg: FilterConfig = DEFAULT_CONFIG
        self._last_playhead_x = -1.0

        # Tkinter control variables
        self.band_var = tk.StringVar(value=DEFAULT_CONFIG.band)
        self.family_label_var = tk.StringVar(value=FAMILY_LABELS[DEFAULT_CONFIG.family])
        self.demo_label_var = tk.StringVar(value=DEMO_PRESETS["music_synth"])
        self.zero_phase_var = tk.BooleanVar(value=DEFAULT_CONFIG.zero_phase)
        self.show_ideal_var = tk.BooleanVar(value=True)
        self.compare_all_var = tk.BooleanVar(value=False)
        self.phase_mode_var = tk.StringVar(value="phase")
        self.spec_scale_var = tk.StringVar(value="log")
        self.ab_mode_var = tk.StringVar(value="filtered")
        self.loop_var = tk.BooleanVar(value=True)
        self.normalize_export_var = tk.BooleanVar(value=True)
        self.volume_var = tk.DoubleVar(value=100.0)
        self.muted_var = tk.BooleanVar(value=False)

        self.cutoff_slider_var = tk.DoubleVar(value=0.55)
        self.low_slider_var = tk.DoubleVar(value=0.38)
        self.high_slider_var = tk.DoubleVar(value=0.72)
        self.order_var = tk.IntVar(value=DEFAULT_CONFIG.order)
        self.rp_var = tk.DoubleVar(value=DEFAULT_CONFIG.rp_db)
        self.rs_var = tk.DoubleVar(value=DEFAULT_CONFIG.rs_db)
        self.progress_var = tk.DoubleVar(value=0.0)

        # Editable numeric entry vars
        self.cutoff_entry_var = tk.StringVar(value="1.20 kHz")
        self.low_entry_var = tk.StringVar(value="300 Hz")
        self.high_entry_var = tk.StringVar(value="3.20 kHz")
        self.order_entry_var = tk.StringVar(value="4")
        self.rp_entry_var = tk.StringVar(value="1.0")
        self.rs_entry_var = tk.StringVar(value="40")

        self._build_layout()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load initial audio file or default musical demo (synchronous first paint)
        if initial_file:
            self._load_file(Path(initial_file), sync=True)
        else:
            self._load_demo("music_synth", sync=True)

        self._poll_playback_ui()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # Dark Combobox popdown listbox (global Tk option database)
        self.option_add("*TCombobox*Listbox.background", BG_INPUT)
        self.option_add("*TCombobox*Listbox.foreground", TEXT_MAIN)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT_BG)
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9))

        style.configure(".", background=BG_FIG, foreground=TEXT_MAIN, font=("Segoe UI", 9))
        style.configure("TFrame", background=BG_FIG)
        style.configure("Panel.TFrame", background=BG_AX)
        style.configure("Bar.TFrame", background=BG_BAR)

        style.configure(
            "TLabelframe",
            background=BG_AX,
            foreground=ACCENT_CYAN,
            bordercolor=BORDER_SUBTLE,
            lightcolor=BORDER_SUBTLE,
            darkcolor=BORDER_SUBTLE,
            relief="solid",
            padding=(7, 4),
        )
        style.configure(
            "TLabelframe.Label",
            background=BG_AX,
            foreground=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("TLabel", background=BG_AX, foreground=TEXT_MAIN)
        style.configure("Bar.TLabel", background=BG_BAR, foreground=TEXT_MAIN)
        style.configure("BarMuted.TLabel", background=BG_BAR, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("BarTitle.TLabel", background=BG_BAR, foreground="#f8fafc", font=("Segoe UI", 9, "bold"))
        style.configure("Muted.TLabel", background=BG_AX, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("Disabled.TLabel", background=BG_AX, foreground=TEXT_DISABLED, font=("Segoe UI", 9))
        style.configure("Value.TLabel", background=BG_AX, foreground=ACCENT_CYAN, font=("Consolas", 9, "bold"))
        style.configure("MetricKey.TLabel", background=BG_AX, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("MetricVal.TLabel", background=BG_AX, foreground=TEXT_MAIN, font=("Consolas", 8, "bold"))
        style.configure("Warn.TLabel", background=BG_AX, foreground=WARN_AMBER, font=("Segoe UI", 8, "bold"))
        style.configure("Status.TLabel", background=BG_FIG, foreground=TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("StatusBusy.TLabel", background=BG_FIG, foreground=ACCENT_CYAN, font=("Segoe UI", 8, "bold"))

        style.configure(
            "TButton",
            background=BG_CONTROL,
            foreground=TEXT_MAIN,
            bordercolor="#334155",
            lightcolor=BG_CONTROL,
            darkcolor="#151d28",
            focuscolor=ACCENT_CYAN,
            padding=(8, 4),
        )
        style.map(
            "TButton",
            background=[("active", BG_CONTROL_HOVER), ("pressed", "#334155"), ("disabled", "#151c27")],
            foreground=[("disabled", TEXT_DISABLED)],
        )
        style.configure(
            "Compact.TButton",
            background=BG_CONTROL,
            foreground=TEXT_MAIN,
            bordercolor="#334155",
            lightcolor=BG_CONTROL,
            darkcolor="#151d28",
            focuscolor=ACCENT_CYAN,
            font=("Segoe UI", 8),
            padding=(6, 3),
        )
        style.map(
            "Compact.TButton",
            background=[("active", BG_CONTROL_HOVER), ("disabled", "#151c27")],
            foreground=[("disabled", TEXT_DISABLED)],
        )
        style.configure(
            "Accent.TButton",
            background=ACCENT_BG,
            foreground="#ffffff",
            bordercolor=ACCENT_CYAN,
            lightcolor=ACCENT_BG,
            darkcolor=ACCENT_HOVER,
            focuscolor="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padding=(10, 4),
        )
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_HOVER), ("pressed", "#0c4a6e"), ("disabled", "#1b2b3a")],
            foreground=[("disabled", "#64748b")],
        )

        # TCombobox: explicit maps for readonly/active/focus/disabled (fixes 1.18:1 clam bug)
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CONTROL,
            foreground=TEXT_MAIN,
            arrowcolor=TEXT_MAIN,
            bordercolor="#334155",
            lightcolor=BG_CONTROL,
            darkcolor=BG_INPUT,
            selectbackground=ACCENT_BG,
            selectforeground="#ffffff",
            padding=(6, 4),
        )
        style.map(
            "TCombobox",
            fieldbackground=[
                ("disabled", "#141b26"),
                ("readonly", BG_INPUT),
                ("focus", BG_INPUT),
            ],
            foreground=[
                ("disabled", TEXT_DISABLED),
                ("readonly", TEXT_MAIN),
            ],
            background=[
                ("disabled", "#151c27"),
                ("active", BG_CONTROL_HOVER),
                ("readonly", BG_CONTROL),
            ],
            arrowcolor=[
                ("disabled", TEXT_DISABLED),
                ("active", "#ffffff"),
                ("readonly", TEXT_MAIN),
            ],
            selectbackground=[("readonly", ACCENT_BG)],
            selectforeground=[("readonly", "#ffffff")],
        )

        # Horizontal.TScale: crisp high-contrast active thumb vs muted disabled thumb
        style.configure(
            "Horizontal.TScale",
            background="#cbd5e1",
            troughcolor=BG_INPUT,
            bordercolor="#334155",
            lightcolor="#e2e8f0",
            darkcolor="#64748b",
            gripcount=0,
        )
        style.map(
            "Horizontal.TScale",
            background=[
                ("disabled", "#253042"),
                ("active", ACCENT_CYAN),
                ("pressed", "#7dd3fc"),
                ("!disabled", "#cbd5e1"),
            ],
            bordercolor=[
                ("disabled", "#1e293b"),
                ("focus", ACCENT_CYAN),
            ],
        )

        # Dark Scrollbar
        style.configure(
            "Vertical.TScrollbar",
            background="#2b374b",
            troughcolor=BG_FIG,
            bordercolor=BG_FIG,
            lightcolor="#2b374b",
            darkcolor="#1e293b",
            arrowcolor=TEXT_MUTED,
        )
        style.map(
            "Vertical.TScrollbar",
            background=[("active", "#3b4c68"), ("disabled", "#151d28")],
            arrowcolor=[("active", TEXT_MAIN), ("disabled", TEXT_DISABLED)],
        )

        # Borderless dark Notebook with WCAG AA active tab (#ffffff on #0369a1 = 5.93:1)
        style.configure(
            "TNotebook",
            background=BG_FIG,
            bordercolor=BG_FIG,
            lightcolor=BG_FIG,
            darkcolor=BG_FIG,
            borderwidth=0,
            tabmargins=(0, 0, 0, 0),
        )
        style.configure(
            "TNotebook.Tab",
            background="#1b2432",
            foreground="#cbd5e1",
            bordercolor=BORDER_SUBTLE,
            lightcolor="#1b2432",
            darkcolor=BG_FIG,
            padding=(14, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", ACCENT_BG), ("active", "#263447")],
            foreground=[("selected", "#ffffff"), ("active", "#ffffff")],
        )

    def _build_layout(self) -> None:
        # 1. Top File & Audio Source Header Bar (packed first at TOP)
        self._build_top_header()

        # 2. Bottom Status Bar (packed FIRST at BOTTOM so it NEVER clips even at 1080x700)
        status_bar = ttk.Frame(self)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(2, 5))
        self.status_label = ttk.Label(
            status_bar,
            text="Ready — play the synth loop or open a local audio track.",
            style="Status.TLabel",
        )
        self.status_label.pack(side=tk.LEFT)
        self.shortcut_hint_label = ttk.Label(
            status_bar,
            text="Space Play · A/B Compare · L Loop · M Mute · Ctrl+Z Undo · F1 Guide",
            style="Status.TLabel",
        )
        self.shortcut_hint_label.pack(side=tk.RIGHT)

        # 3. Dedicated DAW-style Transport Bar (packed at BOTTOM right above Status Bar)
        self._build_transport_bar()

        # 4. Main Workspace Pane (Sidebar + Tabbed Analyzer)
        main_pane = ttk.Frame(self)
        main_pane.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(6, 4))

        # Left control sidebar (fits without scroll at default sizes; smooth fallback if small)
        sidebar_outer = ttk.Frame(main_pane, width=352, style="Panel.TFrame")
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        sidebar_outer.pack_propagate(False)

        self.sidebar_canvas = tk.Canvas(
            sidebar_outer,
            bg=BG_AX,
            highlightthickness=0,
            bd=0,
            width=336,
        )
        vscroll = ttk.Scrollbar(
            sidebar_outer, orient=tk.VERTICAL, command=self.sidebar_canvas.yview
        )
        self.sidebar = ttk.Frame(self.sidebar_canvas, style="Panel.TFrame")

        self.sidebar.bind(
            "<Configure>",
            lambda _e: self.sidebar_canvas.configure(
                scrollregion=self.sidebar_canvas.bbox("all")
            ),
        )
        canvas_window = self.sidebar_canvas.create_window(
            (0, 0), window=self.sidebar, anchor="nw"
        )
        self.sidebar_canvas.bind(
            "<Configure>",
            lambda e: self.sidebar_canvas.itemconfigure(canvas_window, width=e.width),
        )
        self.sidebar_canvas.configure(yscrollcommand=vscroll.set)

        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vscroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Precision-touchpad safe scrolling + never hijack Combobox wheel
        def _on_mousewheel(event: tk.Event) -> None:
            widget_cls = event.widget.winfo_class() if event.widget else ""
            if widget_cls in ("TCombobox", "Combobox", "Listbox"):
                return
            bbox = self.sidebar_canvas.bbox("all")
            if bbox and (bbox[3] - bbox[1]) <= self.sidebar_canvas.winfo_height():
                return
            step = -1 if event.delta > 0 else 1
            self.sidebar_canvas.yview_scroll(step, "units")

        self.sidebar_canvas.bind(
            "<Enter>", lambda _e: self.sidebar_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        )
        self.sidebar_canvas.bind(
            "<Leave>", lambda _e: self.sidebar_canvas.unbind_all("<MouseWheel>")
        )

        self._build_sidebar_controls()

        # Right tabbed visualization area
        right_frame = ttk.Frame(main_pane)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.figures: list[Figure] = []
        self.canvases: list[FigureCanvasTkAgg] = []
        self.toolbars: list[_DarkNavigationToolbar] = []

        tab_titles = [
            "1. Frequency Response (Bode & Phase)",
            "2. Waveform & Spectrum",
            "3. Spectrogram (Before vs. After)",
        ]
        for tab_idx, title in enumerate(tab_titles):
            tab = ttk.Frame(self.notebook)
            self.notebook.add(tab, text=title)

            if tab_idx == 0:
                self._build_bode_inline_bar(tab)
            elif tab_idx == 2:
                self._build_spectrogram_inline_bar(tab)

            fig = Figure(figsize=(8.0, 5.0), dpi=100, facecolor=BG_FIG)
            fig_canvas = FigureCanvasTkAgg(fig, master=tab)
            tk_widget = fig_canvas.get_tk_widget()
            tk_widget.configure(bg=BG_FIG, highlightthickness=0, bd=0)

            toolbar = _DarkNavigationToolbar(fig_canvas, tab)
            toolbar.update()
            toolbar.pack(side=tk.BOTTOM, fill=tk.X)
            tk_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

            if tab_idx in (1, 2):
                fig_canvas.mpl_connect(
                    "button_press_event",
                    lambda ev, i=tab_idx: self._on_plot_click_seek(ev, i),
                )

            self.figures.append(fig)
            self.canvases.append(fig_canvas)
            self.toolbars.append(toolbar)

    def _build_top_header(self) -> None:
        bar = tk.Frame(self, bg=BG_BAR, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(6, 0))

        left = tk.Frame(bar, bg=BG_BAR)
        left.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8, pady=5)

        open_btn = ttk.Button(left, text="Open Audio...", command=self._on_open_file)
        open_btn.pack(side=tk.LEFT, padx=(0, 6))
        _Tooltip(open_btn, "Open a local WAV, MP3, FLAC, OGG, or AIFF file (Ctrl+O).")

        ttk.Label(left, text="Demo:", style="BarMuted.TLabel").pack(side=tk.LEFT, padx=(2, 4))
        self.demo_combo = ttk.Combobox(
            left,
            textvariable=self.demo_label_var,
            values=list(DEMO_PRESETS.values()),
            state="readonly",
            width=34,
        )
        self.demo_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.demo_combo.bind("<<ComboboxSelected>>", self._on_demo_selected)
        _Tooltip(self.demo_combo, "Switch between built-in stereo test signals.")

        self.track_meta_label = ttk.Label(
            left,
            text="44.1 kHz · Stereo · 6.0 s",
            style="BarMuted.TLabel",
        )
        self.track_meta_label.pack(side=tk.LEFT)

        right = tk.Frame(bar, bg=BG_BAR)
        right.pack(side=tk.RIGHT, padx=8, pady=5)

        self.norm_chk = _DarkCheckbutton(
            right,
            text="Normalize (-0.4 dB)",
            variable=self.normalize_export_var,
            icons=self._cb_icons,
            bg=BG_BAR,
            font=("Segoe UI", 8),
        )
        self.norm_chk.pack(side=tk.LEFT, padx=(0, 8))
        _Tooltip(
            self.norm_chk,
            "Scale exported audio peak to -0.4 dBFS (0.95) to prevent digital clipping.",
        )

        export_btn = ttk.Button(
            right,
            text="Export Filtered...",
            style="Accent.TButton",
            command=self._on_export_file,
        )
        export_btn.pack(side=tk.LEFT, padx=(0, 6))
        _Tooltip(export_btn, "Export the filtered stereo signal to WAV, FLAC, or OGG (Ctrl+E).")

        help_btn = ttk.Button(
            right,
            text="?",
            width=3,
            style="Compact.TButton",
            command=self._show_quick_guide,
        )
        help_btn.pack(side=tk.LEFT)
        _Tooltip(help_btn, "Open Quick Guide & keyboard shortcuts (F1).")

    def _build_transport_bar(self) -> None:
        bar = tk.Frame(self, bg=BG_BAR, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        bar.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(2, 2))

        inner = tk.Frame(bar, bg=BG_BAR)
        inner.pack(fill=tk.X, padx=8, pady=5)

        self.play_btn = ttk.Button(
            inner,
            text="▶ Play",
            style="Accent.TButton",
            width=9,
            command=self._on_toggle_play,
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 4))
        _Tooltip(self.play_btn, "Start or pause real-time playback (Space).")

        stop_btn = ttk.Button(
            inner,
            text="■ Stop",
            width=7,
            command=self._on_stop,
        )
        stop_btn.pack(side=tk.LEFT, padx=(0, 6))
        _Tooltip(stop_btn, "Stop playback and rewind to 00:00.")

        self.loop_chk = _DarkCheckbutton(
            inner,
            text="Loop",
            variable=self.loop_var,
            icons=self._cb_icons,
            bg=BG_BAR,
            command=self._on_loop_changed,
            font=("Segoe UI", 8),
        )
        self.loop_chk.pack(side=tk.LEFT, padx=(0, 10))
        _Tooltip(self.loop_chk, "Continuously loop playback (L).")

        # Live A/B Segmented Switcher
        self.ab_seg = _SegmentedControl(
            inner,
            options=[("original", "A · Original"), ("filtered", "B · Filtered")],
            variable=self.ab_mode_var,
            command=self._on_ab_changed,
            columns=2,
            bg=BG_BAR,
            padx=8,
            pady=4,
        )
        self.ab_seg.pack(side=tk.LEFT, padx=(0, 12))
        _Tooltip(self.ab_seg, "Click-free 6 ms crossfade between Original (A) and Filtered (B).")

        # Seek bar + timestamp
        self.seek_scale = ttk.Scale(
            inner,
            from_=0.0,
            to=1.0,
            variable=self.progress_var,
            command=self._on_seek_drag,
        )
        self.seek_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.seek_scale.bind("<ButtonPress-1>", lambda _e: setattr(self, "_seeking", True))
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_release)
        for key in ("<KeyRelease-Left>", "<KeyRelease-Right>", "<KeyRelease-Home>", "<KeyRelease-End>"):
            self.seek_scale.bind(key, self._on_seek_key)

        self.time_label = ttk.Label(
            inner,
            text="00:00 / 00:00",
            style="BarMuted.TLabel",
            font=("Consolas", 8, "bold"),
        )
        self.time_label.pack(side=tk.LEFT, padx=(0, 12))

        # Volume + Mute + CLIP LED
        ttk.Label(inner, text="Vol:", style="BarMuted.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.volume_scale = ttk.Scale(
            inner,
            from_=0.0,
            to=125.0,
            variable=self.volume_var,
            length=78,
            command=self._on_volume_changed,
        )
        self.volume_scale.pack(side=tk.LEFT, padx=(0, 4))
        _Tooltip(self.volume_scale, "Playback output gain (0–125%). Lowering prevents live hard-clipping.")

        self.mute_btn = ttk.Button(
            inner,
            text="Mute",
            width=6,
            style="Compact.TButton",
            command=self._on_toggle_mute,
        )
        self.mute_btn.pack(side=tk.LEFT, padx=(0, 8))
        _Tooltip(self.mute_btn, "Mute or unmute live audio output (M).")

        self.clip_led = tk.Label(
            inner,
            text="SAFE",
            bg=CLIP_IDLE_BG,
            fg=CLIP_IDLE_FG,
            font=("Consolas", 8, "bold"),
            padx=7,
            pady=3,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
        )
        self.clip_led.pack(side=tk.LEFT)
        _Tooltip(
            self.clip_led,
            "Stereo peak monitor: lights red when filtered output exceeds 1.0 (0 dBFS).",
        )

    def _build_bode_inline_bar(self, tab: ttk.Frame) -> None:
        strip = tk.Frame(tab, bg=BG_BAR, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        strip.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))

        self.show_ideal_chk = _DarkCheckbutton(
            strip,
            text="Overlay Ideal Brick-Wall",
            variable=self.show_ideal_var,
            icons=self._cb_icons,
            bg=BG_BAR,
            command=self._on_plot_option_changed,
            font=("Segoe UI", 8),
        )
        self.show_ideal_chk.pack(side=tk.LEFT, padx=(8, 10), pady=4)
        _Tooltip(self.show_ideal_chk, "Draw the dashed amber ideal brick-wall reference on Bode magnitude.")

        self.compare_all_chk = _DarkCheckbutton(
            strip,
            text="Compare All 5 IIR Families",
            variable=self.compare_all_var,
            icons=self._cb_icons,
            bg=BG_BAR,
            command=self._on_plot_option_changed,
            font=("Segoe UI", 8),
        )
        self.compare_all_chk.pack(side=tk.LEFT, padx=(0, 12), pady=4)
        _Tooltip(self.compare_all_chk, "Superimpose Butterworth, Cheby I/II, Elliptic, and Bessel simultaneously.")

        right = tk.Frame(strip, bg=BG_BAR)
        right.pack(side=tk.RIGHT, padx=8, pady=3)
        ttk.Label(right, text="Lower Plot:", style="BarMuted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self.phase_seg = _SegmentedControl(
            right,
            options=[("phase", "Phase (deg)"), ("group_delay", "Group Delay (ms)")],
            variable=self.phase_mode_var,
            command=self._on_plot_option_changed,
            columns=2,
            bg=BG_BAR,
            padx=8,
            pady=2,
        )
        self.phase_seg.pack(side=tk.LEFT)
        _Tooltip(self.phase_seg, "Switch lower Bode plot between unwrapped Phase and passband Group Delay.")

    def _build_spectrogram_inline_bar(self, tab: ttk.Frame) -> None:
        strip = tk.Frame(tab, bg=BG_BAR, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        strip.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 0))

        ttk.Label(strip, text="Frequency Axis:", style="BarMuted.TLabel").pack(
            side=tk.LEFT, padx=(8, 6), pady=4
        )
        self.spec_scale_seg = _SegmentedControl(
            strip,
            options=[("log", "Log (Musical)"), ("linear", "Linear (0–16 kHz)")],
            variable=self.spec_scale_var,
            command=self._on_spec_option_changed,
            columns=2,
            bg=BG_BAR,
            padx=8,
            pady=2,
        )
        self.spec_scale_seg.pack(side=tk.LEFT, pady=3)
        _Tooltip(
            self.spec_scale_seg,
            "Log scale gives equal visual space to each musical octave; Linear matches raw STFT bins.",
        )

        ttk.Label(
            strip,
            text="Tip: click anywhere on the spectrogram to seek playback",
            style="BarMuted.TLabel",
        ).pack(side=tk.RIGHT, padx=8)

    def _make_numeric_entry(
        self,
        parent: tk.Misc,
        var: tk.StringVar,
        width: int,
        on_commit: Callable[[], None],
        tooltip_text: str,
    ) -> tk.Entry:
        entry = tk.Entry(
            parent,
            textvariable=var,
            width=width,
            bg=BG_INPUT,
            fg=ACCENT_CYAN,
            insertbackground="#ffffff",
            disabledbackground="#141b26",
            disabledforeground=TEXT_DISABLED,
            font=("Consolas", 9, "bold"),
            justify=tk.RIGHT,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=1,
            highlightbackground="#334155",
            highlightcolor=ACCENT_CYAN,
        )
        entry.bind("<Return>", lambda _e: (on_commit(), self.focus_set()))
        entry.bind("<FocusOut>", lambda _e: on_commit())
        _Tooltip(entry, tooltip_text)
        return entry

    def _build_sidebar_controls(self) -> None:
        pad = {"fill": tk.X, "padx": 6, "pady": 3}

        # 1. Filter Band & Approximation Family
        filt_frame = ttk.LabelFrame(self.sidebar, text="Filter Band & Approximation")
        filt_frame.pack(**pad)

        self.band_seg = _SegmentedControl(
            filt_frame,
            options=BAND_OPTIONS,
            variable=self.band_var,
            command=self._on_filter_control_changed,
            columns=2,
            bg=BG_AX,
            padx=6,
            pady=3,
        )
        self.band_seg.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(filt_frame, text="Approximation Family:", style="Muted.TLabel").pack(anchor="w")
        self.fam_combo = ttk.Combobox(
            filt_frame,
            textvariable=self.family_label_var,
            values=[FAMILY_LABELS[f] for f in FAMILY_ORDER],
            state="readonly",
        )
        self.fam_combo.pack(fill=tk.X, pady=(1, 3))
        self.fam_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_filter_control_changed())
        _Tooltip(
            self.fam_combo,
            "Choose a classical non-ideal IIR prototype or the FFT ideal brick-wall reference.",
        )

        self.family_desc_label = ttk.Label(
            filt_frame,
            text=FAMILY_DESCRIPTIONS["butterworth"],
            style="Muted.TLabel",
            wraplength=304,
            justify=tk.LEFT,
        )
        self.family_desc_label.pack(fill=tk.X, anchor="w", pady=(0, 3))

        self.zero_phase_chk = _DarkCheckbutton(
            filt_frame,
            text="Zero-Phase (Bidirectional, 2× slope)",
            variable=self.zero_phase_var,
            icons=self._cb_icons,
            bg=BG_AX,
            command=self._on_filter_control_changed,
            font=("Segoe UI", 8),
        )
        self.zero_phase_chk.pack(fill=tk.X, anchor="w")
        _Tooltip(
            self.zero_phase_chk,
            "Forward-backward filtering cancels phase distortion and doubles roll-off steepness.",
        )

        # 2. Live Filter Parameters (with progressive disclosure + editable numeric inputs)
        param_frame = ttk.LabelFrame(self.sidebar, text="Filter Parameters")
        param_frame.pack(**pad)

        # Single cutoff (LPF / HPF)
        self.cutoff_block = ttk.Frame(param_frame, style="Panel.TFrame")
        self.cutoff_block.pack(fill=tk.X, pady=(0, 4))
        c_hdr = ttk.Frame(self.cutoff_block, style="Panel.TFrame")
        c_hdr.pack(fill=tk.X)
        ttk.Label(c_hdr, text="Cutoff Frequency (fc):").pack(side=tk.LEFT)
        self.cutoff_entry = self._make_numeric_entry(
            c_hdr,
            self.cutoff_entry_var,
            width=10,
            on_commit=self._commit_cutoff_entry,
            tooltip_text="Type an exact cutoff (e.g. 60 Hz, 440, 1.2 kHz) and press Enter.",
        )
        self.cutoff_entry.pack(side=tk.RIGHT)
        self.cutoff_scale = ttk.Scale(
            self.cutoff_block,
            from_=0.0,
            to=1.0,
            variable=self.cutoff_slider_var,
            command=self._on_slider_moved,
        )
        self.cutoff_scale.pack(fill=tk.X, pady=(2, 0))

        # Dual cutoff (BPF / BSF)
        self.band_block = ttk.Frame(param_frame, style="Panel.TFrame")
        l_hdr = ttk.Frame(self.band_block, style="Panel.TFrame")
        l_hdr.pack(fill=tk.X)
        ttk.Label(l_hdr, text="Low Cutoff (f_low):").pack(side=tk.LEFT)
        self.low_entry = self._make_numeric_entry(
            l_hdr,
            self.low_entry_var,
            width=10,
            on_commit=self._commit_low_entry,
            tooltip_text="Type lower band edge (e.g. 250 Hz, 1.5k) and press Enter.",
        )
        self.low_entry.pack(side=tk.RIGHT)
        self.low_scale = ttk.Scale(
            self.band_block,
            from_=0.0,
            to=1.0,
            variable=self.low_slider_var,
            command=self._on_low_slider_moved,
        )
        self.low_scale.pack(fill=tk.X, pady=(2, 4))

        h_hdr = ttk.Frame(self.band_block, style="Panel.TFrame")
        h_hdr.pack(fill=tk.X)
        ttk.Label(h_hdr, text="High Cutoff (f_high):").pack(side=tk.LEFT)
        self.high_entry = self._make_numeric_entry(
            h_hdr,
            self.high_entry_var,
            width=10,
            on_commit=self._commit_high_entry,
            tooltip_text="Type upper band edge (e.g. 3.2 kHz) and press Enter.",
        )
        self.high_entry.pack(side=tk.RIGHT)
        self.high_scale = ttk.Scale(
            self.band_block,
            from_=0.0,
            to=1.0,
            variable=self.high_slider_var,
            command=self._on_high_slider_moved,
        )
        self.high_scale.pack(fill=tk.X, pady=(2, 0))

        # Order N block (hidden on Ideal)
        self.order_block = ttk.Frame(param_frame, style="Panel.TFrame")
        self.order_block.pack(fill=tk.X, pady=(0, 4))
        o_hdr = ttk.Frame(self.order_block, style="Panel.TFrame")
        o_hdr.pack(fill=tk.X)
        ttk.Label(o_hdr, text="Filter Order (N):").pack(side=tk.LEFT)
        self.order_entry = self._make_numeric_entry(
            o_hdr,
            self.order_entry_var,
            width=6,
            on_commit=self._commit_order_entry,
            tooltip_text="Filter order (1–12). Higher order yields steeper roll-off.",
        )
        self.order_entry.pack(side=tk.RIGHT)
        self.order_scale = ttk.Scale(
            self.order_block,
            from_=1,
            to=12,
            variable=self.order_var,
            command=self._on_order_moved,
        )
        self.order_scale.pack(fill=tk.X, pady=(2, 0))

        # Passband Ripple Rp block (progressively disclosed for Cheby I / Elliptic)
        self.rp_block = ttk.Frame(param_frame, style="Panel.TFrame")
        rp_hdr = ttk.Frame(self.rp_block, style="Panel.TFrame")
        rp_hdr.pack(fill=tk.X)
        ttk.Label(rp_hdr, text="Passband Ripple (Rp, dB):").pack(side=tk.LEFT)
        self.rp_entry = self._make_numeric_entry(
            rp_hdr,
            self.rp_entry_var,
            width=6,
            on_commit=self._commit_rp_entry,
            tooltip_text="Maximum passband ripple in dB (0.1–10.0) for Chebyshev I & Elliptic.",
        )
        self.rp_entry.pack(side=tk.RIGHT)
        self.rp_scale = ttk.Scale(
            self.rp_block,
            from_=0.1,
            to=10.0,
            variable=self.rp_var,
            command=self._on_slider_moved,
        )
        self.rp_scale.pack(fill=tk.X, pady=(2, 0))

        # Stopband Attenuation Rs block (progressively disclosed for Cheby II / Elliptic)
        self.rs_block = ttk.Frame(param_frame, style="Panel.TFrame")
        rs_hdr = ttk.Frame(self.rs_block, style="Panel.TFrame")
        rs_hdr.pack(fill=tk.X)
        ttk.Label(rs_hdr, text="Stopband Attenuation (Rs, dB):").pack(side=tk.LEFT)
        self.rs_entry = self._make_numeric_entry(
            rs_hdr,
            self.rs_entry_var,
            width=6,
            on_commit=self._commit_rs_entry,
            tooltip_text="Minimum stopband attenuation in dB (10–100) for Chebyshev II & Elliptic.",
        )
        self.rs_entry.pack(side=tk.RIGHT)
        self.rs_scale = ttk.Scale(
            self.rs_block,
            from_=10.0,
            to=100.0,
            variable=self.rs_var,
            command=self._on_slider_moved,
        )
        self.rs_scale.pack(fill=tk.X, pady=(2, 0))

        # Anchor frame for presets + Undo/Reset
        self.preset_container = ttk.Frame(param_frame, style="Panel.TFrame")
        self.preset_container.pack(fill=tk.X, pady=(2, 0))

        ttk.Label(self.preset_container, text="Quick Presets:", style="Muted.TLabel").pack(
            anchor="w", pady=(0, 2)
        )
        preset_grid = ttk.Frame(self.preset_container, style="Panel.TFrame")
        preset_grid.pack(fill=tk.X)
        preset_grid.columnconfigure(0, weight=1, uniform="preset")
        preset_grid.columnconfigure(1, weight=1, uniform="preset")

        presets = [
            ("Warm LPF", ("lowpass", "butterworth", 750.0, 300.0, 3000.0, 4, 1.0, 40.0, False)),
            ("Bass Cut", ("highpass", "cheby1", 500.0, 300.0, 3000.0, 4, 1.0, 40.0, False)),
            ("Radio BPF", ("bandpass", "elliptic", 1000.0, 350.0, 3200.0, 4, 1.0, 45.0, False)),
            ("Mid Scoop", ("bandstop", "cheby2", 1000.0, 600.0, 2400.0, 4, 1.0, 40.0, False)),
        ]
        for idx, (label, args) in enumerate(presets):
            r, c = divmod(idx, 2)
            ttk.Button(
                preset_grid,
                text=label,
                style="Compact.TButton",
                command=lambda a=args: self._apply_preset(*a),
            ).grid(row=r, column=c, sticky="ew", padx=(0, 3) if c == 0 else (3, 0), pady=1)

        action_row = ttk.Frame(self.preset_container, style="Panel.TFrame")
        action_row.pack(fill=tk.X, pady=(3, 0))
        self.undo_btn = ttk.Button(
            action_row,
            text="Undo (Ctrl+Z)",
            style="Compact.TButton",
            command=self._on_undo,
        )
        self.undo_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self.undo_btn.state(["disabled"])
        reset_btn = ttk.Button(
            action_row,
            text="Reset Default",
            style="Compact.TButton",
            command=self._on_reset_filter,
        )
        reset_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        # 3. Live Metrics Readout (structured 2-column table, always visible above fold)
        metrics_frame = ttk.LabelFrame(self.sidebar, text="Filter & Signal Metrics")
        metrics_frame.pack(**pad)

        self.metric_labels: dict[str, ttk.Label] = {}
        metric_rows = [
            ("cutoff", "Cutoff / Band"),
            ("order", "Effective Order"),
            ("in_rms", "Input RMS"),
            ("out_rms", "Output RMS"),
            ("ripple", "Passband Ripple"),
            ("atten", "Stopband Atten"),
            ("peak", "Stereo Peak (In → Out)"),
        ]
        grid = ttk.Frame(metrics_frame, style="Panel.TFrame")
        grid.pack(fill=tk.X)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=0)

        for r, (key, title) in enumerate(metric_rows):
            ttk.Label(grid, text=title, style="MetricKey.TLabel").grid(
                row=r, column=0, sticky="w", pady=0
            )
            val_lbl = ttk.Label(grid, text="—", style="MetricVal.TLabel")
            val_lbl.grid(row=r, column=1, sticky="e", pady=0)
            self.metric_labels[key] = val_lbl

        self.clip_warn_label = ttk.Label(
            metrics_frame,
            text="",
            style="Warn.TLabel",
            wraplength=304,
            justify=tk.LEFT,
        )
        self.clip_warn_label.pack(fill=tk.X, anchor="w", pady=(2, 0))

        # Dynamic wraplength sync so sidebar labels never clip horizontally
        def _sync_wrap(event: tk.Event) -> None:
            w = max(240, event.width - 36)
            self.family_desc_label.configure(wraplength=w)
            self.clip_warn_label.configure(wraplength=w)

        self.sidebar.bind("<Configure>", _sync_wrap, add="+")

    def _bind_shortcuts(self) -> None:
        def _in_text_input() -> bool:
            w = self.focus_get()
            return w is not None and w.winfo_class() in ("Entry", "TEntry", "Spinbox", "TCombobox")

        def _guard(fn: Callable[[], None]) -> Callable[[tk.Event], str | None]:
            def _handler(_event: tk.Event) -> str | None:
                if _in_text_input():
                    return None
                fn()
                return "break"
            return _handler

        self.bind("<space>", _guard(self._on_toggle_play))
        self.bind("a", _guard(lambda: self._set_ab_mode("original")))
        self.bind("A", _guard(lambda: self._set_ab_mode("original")))
        self.bind("b", _guard(lambda: self._set_ab_mode("filtered")))
        self.bind("B", _guard(lambda: self._set_ab_mode("filtered")))
        self.bind("l", _guard(self._toggle_loop_shortcut))
        self.bind("L", _guard(self._toggle_loop_shortcut))
        self.bind("m", _guard(self._on_toggle_mute))
        self.bind("M", _guard(self._on_toggle_mute))
        self.bind("<Control-o>", lambda _e: (self._on_open_file(), "break")[1])
        self.bind("<Control-O>", lambda _e: (self._on_open_file(), "break")[1])
        self.bind("<Control-e>", lambda _e: (self._on_export_file(), "break")[1])
        self.bind("<Control-E>", lambda _e: (self._on_export_file(), "break")[1])
        self.bind("<Control-z>", _guard(self._on_undo))
        self.bind("<Control-Z>", _guard(self._on_undo))
        self.bind("<Control-r>", _guard(self._on_reset_filter))
        self.bind("<Control-R>", _guard(self._on_reset_filter))
        self.bind("<Control-Key-1>", lambda _e: (self.notebook.select(0), "break")[1])
        self.bind("<Control-Key-2>", lambda _e: (self.notebook.select(1), "break")[1])
        self.bind("<Control-Key-3>", lambda _e: (self.notebook.select(2), "break")[1])
        self.bind("<F1>", lambda _e: (self._show_quick_guide(), "break")[1])

    def _set_ab_mode(self, mode: str) -> None:
        if self.ab_mode_var.get() != mode:
            self.ab_mode_var.set(mode)
            self._on_ab_changed()

    def _toggle_loop_shortcut(self) -> None:
        self.loop_var.set(not self.loop_var.get())
        self._on_loop_changed()

    def _push_undo(self) -> None:
        cfg = self._last_applied_cfg
        if not self._undo_stack or self._undo_stack[-1] != cfg:
            self._undo_stack.append(cfg)
            if len(self._undo_stack) > 25:
                self._undo_stack.pop(0)
        self.undo_btn.state(["!disabled"])

    def _apply_config_to_vars(self, cfg: FilterConfig) -> None:
        self._suppress_callbacks = True
        try:
            self.band_var.set(cfg.band)
            self.family_label_var.set(FAMILY_LABELS[cfg.family])
            self.cutoff_slider_var.set(_hz_to_slider(cfg.cutoff_hz, self.fmin_hz, self.fmax_hz))
            self.low_slider_var.set(_hz_to_slider(cfg.low_cut_hz, self.fmin_hz, self.fmax_hz))
            self.high_slider_var.set(_hz_to_slider(cfg.high_cut_hz, self.fmin_hz, self.fmax_hz))
            self.order_var.set(cfg.order)
            self.rp_var.set(cfg.rp_db)
            self.rs_var.set(cfg.rs_db)
            self.zero_phase_var.set(cfg.zero_phase)
        finally:
            self._suppress_callbacks = False
        self._sync_control_states()

    def _on_undo(self) -> None:
        if not self._undo_stack:
            return
        prev = self._undo_stack.pop()
        if not self._undo_stack:
            self.undo_btn.state(["disabled"])
        self._apply_config_to_vars(prev)
        self._recompute_and_refresh(record_undo=False)
        self.status_label.configure(text="Restored previous filter settings.")

    def _on_reset_filter(self) -> None:
        self._push_undo()
        self._apply_config_to_vars(DEFAULT_CONFIG)
        self._recompute_and_refresh(record_undo=False)
        self.status_label.configure(text="Reset filter to default Butterworth LPF (1.20 kHz, Order 4).")

    # --- Numeric entry commits ---
    def _commit_cutoff_entry(self) -> None:
        val = _parse_freq_hz(self.cutoff_entry_var.get())
        if val is not None:
            clamped = max(self.fmin_hz, min(self.fmax_hz, val))
            self._push_undo()
            self._suppress_callbacks = True
            self.cutoff_slider_var.set(_hz_to_slider(clamped, self.fmin_hz, self.fmax_hz))
            self._suppress_callbacks = False
            self._sync_control_states()
            self._schedule_recompute(delay_ms=20)
        else:
            self._sync_control_states()

    def _commit_low_entry(self) -> None:
        val = _parse_freq_hz(self.low_entry_var.get())
        if val is not None:
            hi_hz = _slider_to_hz(self.high_slider_var.get(), self.fmin_hz, self.fmax_hz)
            clamped = max(self.fmin_hz, min(hi_hz * 0.92, val))
            self._push_undo()
            self._suppress_callbacks = True
            self.low_slider_var.set(_hz_to_slider(clamped, self.fmin_hz, self.fmax_hz))
            self._suppress_callbacks = False
            self._sync_control_states()
            self._schedule_recompute(delay_ms=20)
        else:
            self._sync_control_states()

    def _commit_high_entry(self) -> None:
        val = _parse_freq_hz(self.high_entry_var.get())
        if val is not None:
            lo_hz = _slider_to_hz(self.low_slider_var.get(), self.fmin_hz, self.fmax_hz)
            clamped = max(lo_hz * 1.08, min(self.fmax_hz, val))
            self._push_undo()
            self._suppress_callbacks = True
            self.high_slider_var.set(_hz_to_slider(clamped, self.fmin_hz, self.fmax_hz))
            self._suppress_callbacks = False
            self._sync_control_states()
            self._schedule_recompute(delay_ms=20)
        else:
            self._sync_control_states()

    def _commit_order_entry(self) -> None:
        try:
            n = int(round(float(self.order_entry_var.get().strip())))
        except ValueError:
            self._sync_control_states()
            return
        n = max(1, min(12, n))
        self._push_undo()
        self._suppress_callbacks = True
        self.order_var.set(n)
        self._suppress_callbacks = False
        self._sync_control_states()
        self._schedule_recompute(delay_ms=20)

    def _commit_rp_entry(self) -> None:
        try:
            rp = float(self.rp_entry_var.get().strip().lower().replace("db", ""))
        except ValueError:
            self._sync_control_states()
            return
        rp = max(0.1, min(10.0, rp))
        self._push_undo()
        self._suppress_callbacks = True
        self.rp_var.set(rp)
        self._suppress_callbacks = False
        self._sync_control_states()
        self._schedule_recompute(delay_ms=20)

    def _commit_rs_entry(self) -> None:
        try:
            rs = float(self.rs_entry_var.get().strip().lower().replace("db", ""))
        except ValueError:
            self._sync_control_states()
            return
        rs = max(10.0, min(100.0, rs))
        self._push_undo()
        self._suppress_callbacks = True
        self.rs_var.set(rs)
        self._suppress_callbacks = False
        self._sync_control_states()
        self._schedule_recompute(delay_ms=20)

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

        # Progressive disclosure: single vs dual cutoff, Order, Rp, Rs
        for blk in (self.cutoff_block, self.band_block, self.order_block, self.rp_block, self.rs_block):
            blk.pack_forget()

        if band in ("lowpass", "highpass"):
            self.cutoff_block.pack(fill=tk.X, pady=(0, 4), before=self.preset_container)
        else:
            self.band_block.pack(fill=tk.X, pady=(0, 4), before=self.preset_container)

        if fam != "ideal":
            self.order_block.pack(fill=tk.X, pady=(0, 4), before=self.preset_container)
        if fam in ("cheby1", "elliptic"):
            self.rp_block.pack(fill=tk.X, pady=(0, 4), before=self.preset_container)
        if fam in ("cheby2", "elliptic"):
            self.rs_block.pack(fill=tk.X, pady=(0, 4), before=self.preset_container)

        self.family_desc_label.configure(text=FAMILY_DESCRIPTIONS[fam])

        # Disable no-op checkboxes on Ideal (brick-wall is inherently zero-phase & is itself ideal)
        is_ideal = fam == "ideal"
        self.zero_phase_chk.set_enabled(not is_ideal)
        self.show_ideal_chk.set_enabled(not is_ideal)

        # Sync numeric entry text (avoid clobbering while user is actively typing in that box)
        focused = self.focus_get()
        fc = _slider_to_hz(self.cutoff_slider_var.get(), self.fmin_hz, self.fmax_hz)
        fl = _slider_to_hz(self.low_slider_var.get(), self.fmin_hz, self.fmax_hz)
        fh = _slider_to_hz(self.high_slider_var.get(), self.fmin_hz, self.fmax_hz)

        if focused is not self.cutoff_entry:
            self.cutoff_entry_var.set(_fmt_freq(fc))
        if focused is not self.low_entry:
            self.low_entry_var.set(_fmt_freq(fl))
        if focused is not self.high_entry:
            self.high_entry_var.set(_fmt_freq(fh))
        if focused is not self.order_entry:
            self.order_entry_var.set(str(int(round(self.order_var.get()))))
        if focused is not self.rp_entry:
            self.rp_entry_var.set(f"{self.rp_var.get():.1f}")
        if focused is not self.rs_entry:
            self.rs_entry_var.set(f"{self.rs_var.get():.0f}")

    def _apply_preset(
        self,
        band: FilterBand,
        family: FilterFamily,
        fc: float,
        fl: float,
        fh: float,
        order: int,
        rp_db: float = 1.0,
        rs_db: float = 40.0,
        zero_phase: bool = False,
    ) -> None:
        self._push_undo()
        preset_cfg = FilterConfig(
            band=band,
            family=family,
            cutoff_hz=fc,
            low_cut_hz=fl,
            high_cut_hz=fh,
            order=order,
            rp_db=rp_db,
            rs_db=rs_db,
            zero_phase=zero_phase,
        )
        self._apply_config_to_vars(preset_cfg)
        self._recompute_and_refresh(record_undo=False)

    def _set_busy(self, busy: bool, message: str | None = None) -> None:
        self._is_busy = busy
        try:
            self.configure(cursor="watch" if busy else "")
            if message is not None:
                self.status_label.configure(
                    text=message,
                    style="StatusBusy.TLabel" if busy else "Status.TLabel",
                )
        except tk.TclError:
            pass

    def _load_track(self, track: AudioTrack, sync: bool = False) -> None:
        self.player.stop()
        self.track = track
        old_fmin, old_fmax = self.fmin_hz, self.fmax_hz
        self.fmin_hz = 20.0
        self.fmax_hz = max(500.0, min(20000.0, 0.48 * track.sample_rate))

        self._suppress_callbacks = True
        try:
            if not self._has_loaded_initial:
                self.cutoff_slider_var.set(
                    _hz_to_slider(min(1200.0, 0.35 * self.fmax_hz), self.fmin_hz, self.fmax_hz)
                )
                self.low_slider_var.set(
                    _hz_to_slider(min(300.0, 0.15 * self.fmax_hz), self.fmin_hz, self.fmax_hz)
                )
                self.high_slider_var.set(
                    _hz_to_slider(min(3200.0, 0.65 * self.fmax_hz), self.fmin_hz, self.fmax_hz)
                )
                self._has_loaded_initial = True
            else:
                # Preserve user's tuned cutoffs across tracks (only clamp to new Nyquist)
                cur_fc = _slider_to_hz(self.cutoff_slider_var.get(), old_fmin, old_fmax)
                cur_fl = _slider_to_hz(self.low_slider_var.get(), old_fmin, old_fmax)
                cur_fh = _slider_to_hz(self.high_slider_var.get(), old_fmin, old_fmax)
                self.cutoff_slider_var.set(_hz_to_slider(cur_fc, self.fmin_hz, self.fmax_hz))
                self.low_slider_var.set(_hz_to_slider(cur_fl, self.fmin_hz, self.fmax_hz))
                self.high_slider_var.set(_hz_to_slider(cur_fh, self.fmin_hz, self.fmax_hz))
        finally:
            self._suppress_callbacks = False

        self.orig_mono = track.mono_mix()
        ch_str = "Stereo" if track.channels == 2 else f"{track.channels} ch"
        sr_str = f"{track.sample_rate / 1000.0:.1f} kHz"
        if track.source_path is not None:
            short_name = track.name if len(track.name) <= 26 else track.name[:23] + "..."
            meta_txt = f"{short_name} · {sr_str} · {ch_str} · {track.duration_sec:.1f} s"
        else:
            meta_txt = f"{sr_str} · {ch_str} · {track.duration_sec:.1f} s"
        self.track_meta_label.configure(text=meta_txt)
        self.time_label.configure(text=f"00:00 / {_fmt_time(track.duration_sec)}")
        self._sync_control_states()
        self._recompute_and_refresh(reset_player=True, sync=sync, record_undo=False)
        if sync:
            self._set_busy(False, f"Loaded: {track.name}")

    def _load_demo(self, preset_key: str, sync: bool = False) -> None:
        self.demo_label_var.set(DEMO_PRESETS[preset_key])
        track = generate_demo_track(preset_key, duration=6.0, fs=44100)
        self._load_track(track, sync=sync)

    def _load_file(self, path: Path, sync: bool = False) -> None:
        if sync:
            try:
                track = load_audio(path)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Load Error", _format_audio_error(exc, f"load '{path.name}'"))
                return
            self.demo_label_var.set("— Local File Loaded —")
            self._load_track(track, sync=True)
            return

        self._load_gen += 1
        gen = self._load_gen
        self._set_busy(True, f"Loading {path.name}...")

        def _worker() -> None:
            try:
                track = load_audio(path)
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(lambda e=exc: self._on_file_load_error(gen, path, e))
                return
            self._ui_queue.put(lambda t=track: self._on_file_loaded(gen, t))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_file_load_error(self, gen: int, path: Path, exc: Exception) -> None:
        if gen != self._load_gen:
            return
        self._set_busy(False, f"Failed to load {path.name}.")
        messagebox.showerror("Load Error", _format_audio_error(exc, f"load '{path.name}'"))

    def _on_file_loaded(self, gen: int, track: AudioTrack) -> None:
        if gen != self._load_gen:
            return
        self.demo_label_var.set("— Local File Loaded —")
        self._load_track(track, sync=False)

    # --- Event handlers ---
    def _on_open_file(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Music or Audio File",
            filetypes=SUPPORTED_AUDIO_FILETYPES,
        )
        if selected:
            self._load_file(Path(selected), sync=False)

    def _on_export_file(self) -> None:
        if self.track is None:
            return
        normalize = bool(self.normalize_export_var.get())
        if self._last_clipping_risk and not normalize:
            choice = messagebox.askyesnocancel(
                "Clipping Risk Detected",
                "The filtered stereo peak exceeds 1.0 (0 dBFS) and Peak Normalization is off.\n\n"
                "Yes — Enable normalization (-0.4 dBFS) and export cleanly (Recommended)\n"
                "No — Export hard-clipped audio as-is\n"
                "Cancel — Return to studio",
            )
            if choice is None:
                return
            if choice is True:
                normalize = True
                self.normalize_export_var.set(True)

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
                normalize=normalize,
            )
            norm_note = " (normalized -0.4 dBFS)" if normalize else ""
            self._set_busy(False, f"Exported {Path(dest).name}{norm_note}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Export Error", _format_audio_error(exc, "export filtered audio"))

    def _on_demo_selected(self, _event: object) -> None:
        label = self.demo_label_var.get()
        for key, val in DEMO_PRESETS.items():
            if val == label:
                self._load_demo(key, sync=False)
                return

    def _on_toggle_play(self) -> None:
        if self.player.is_playing:
            self.player.pause()
            self.play_btn.configure(text="▶ Play")
            self._set_busy(False, "Playback paused.")
        else:
            ok = self.player.play()
            if ok:
                self.play_btn.configure(text="⏸ Pause")
                mode = "Original (A)" if self.ab_mode_var.get() == "original" else "Filtered (B)"
                self._set_busy(False, f"Playing: {mode}")
            else:
                messagebox.showwarning(
                    "Audio Device Unavailable",
                    _format_audio_error(
                        RuntimeError(self.player.last_error or "Audio device unavailable"),
                        "start audio playback",
                    ),
                )

    def _on_stop(self) -> None:
        self.player.stop()
        self.play_btn.configure(text="▶ Play")
        self._updating_progress = True
        self.progress_var.set(0.0)
        self._updating_progress = False
        if self.track:
            self.time_label.configure(text=f"00:00 / {_fmt_time(self.track.duration_sec)}")
        self._update_playhead_lines(0.0)
        self._set_busy(False, "Playback stopped.")

    def _on_loop_changed(self) -> None:
        self.player.set_loop(bool(self.loop_var.get()))

    def _on_ab_changed(self) -> None:
        mode = self.ab_mode_var.get()
        self.player.set_source_mode("original" if mode == "original" else "filtered")
        if self.player.is_playing:
            label = "Original (A)" if mode == "original" else "Filtered (B)"
            self._set_busy(False, f"Playing: {label}")

    def _on_volume_changed(self, _val: str) -> None:
        self.player.set_gain(self.volume_var.get() / 100.0)

    def _on_toggle_mute(self) -> None:
        muted = not self.muted_var.get()
        self.muted_var.set(muted)
        self.player.set_muted(muted)
        self.mute_btn.configure(text="Muted" if muted else "Mute")

    def _on_seek_drag(self, _val: str) -> None:
        if self._updating_progress or self.track is None:
            return
        if self._seeking:
            cur = self.progress_var.get() * self.track.duration_sec
            self.time_label.configure(
                text=f"{_fmt_time(cur)} / {_fmt_time(self.track.duration_sec)}"
            )
            self._update_playhead_lines(cur)

    def _on_seek_release(self, _event: object) -> None:
        self._seeking = False
        frac = self.progress_var.get()
        self.player.seek_fraction(frac)
        if self.track:
            self._update_playhead_lines(frac * self.track.duration_sec)

    def _on_seek_key(self, _event: object) -> None:
        if self.track is None:
            return
        frac = float(self.progress_var.get())
        self.player.seek_fraction(frac)
        cur = frac * self.track.duration_sec
        self.time_label.configure(
            text=f"{_fmt_time(cur)} / {_fmt_time(self.track.duration_sec)}"
        )
        self._update_playhead_lines(cur)

    def _on_plot_click_seek(self, event: object, tab_idx: int) -> None:
        if self.track is None or self.track.duration_sec <= 0:
            return
        # Ignore clicks when Matplotlib zoom/pan tool is active
        if self.toolbars[tab_idx].mode:
            return
        inaxes = getattr(event, "inaxes", None)
        xdata = getattr(event, "xdata", None)
        fig = self.figures[tab_idx]
        seek_axes = getattr(fig, "_seek_axes", [])
        if inaxes in seek_axes and xdata is not None:
            frac = max(0.0, min(1.0, float(xdata) / self.track.duration_sec))
            self.player.seek_fraction(frac)
            self._updating_progress = True
            self.progress_var.set(frac)
            self._updating_progress = False
            cur = frac * self.track.duration_sec
            self.time_label.configure(
                text=f"{_fmt_time(cur)} / {_fmt_time(self.track.duration_sec)}"
            )
            self._update_playhead_lines(cur)

    def _on_filter_control_changed(self) -> None:
        if self._suppress_callbacks:
            return
        self._push_undo()
        self._sync_control_states()
        self._schedule_recompute(delay_ms=20)

    def _on_plot_option_changed(self) -> None:
        self._dirty_tabs[0] = True
        self._render_active_tab()

    def _on_spec_option_changed(self) -> None:
        self._dirty_tabs[2] = True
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

    def _recompute_and_refresh(
        self,
        reset_player: bool = False,
        sync: bool = False,
        record_undo: bool = True,
    ) -> None:
        self._debounce_after_id = None
        if self.track is None:
            return

        cfg = self._current_config()
        if record_undo and cfg != self._last_applied_cfg:
            self._push_undo()
        self._last_applied_cfg = cfg

        track = self.track
        fs = track.sample_rate
        self._compute_gen += 1
        gen = self._compute_gen

        def _compute_job() -> tuple[np.ndarray, np.ndarray, FilterMetrics]:
            filtered = apply_filter(track.samples, fs, cfg)
            filt_mono = (
                filtered[:, 0] if filtered.shape[1] == 1 else np.mean(filtered, axis=1)
            )
            # Compute peak/clipping against full stereo buffer (fixes mono blind spot)
            metrics = compute_metrics(track.samples, filtered, fs, cfg)
            return filtered, filt_mono, metrics

        if sync:
            filtered, filt_mono, metrics = _compute_job()
            self._apply_compute_result(gen, track, cfg, filtered, filt_mono, metrics, reset_player)
            return

        self._set_busy(True, f"Filtering ({FAMILY_LABELS[cfg.family]})...")

        def _worker() -> None:
            try:
                filtered, filt_mono, metrics = _compute_job()
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(lambda e=exc: self._set_busy(False, f"Filter error: {e}"))
                return
            self._ui_queue.put(
                lambda: self._apply_compute_result(
                    gen, track, cfg, filtered, filt_mono, metrics, reset_player
                )
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_compute_result(
        self,
        gen: int,
        track: AudioTrack,
        cfg: FilterConfig,
        filtered: np.ndarray,
        filt_mono: np.ndarray,
        metrics: FilterMetrics,
        reset_player: bool,
    ) -> None:
        if gen != self._compute_gen or self.track is not track:
            return

        self.filtered_samples = filtered
        self.filt_mono = filt_mono
        self._last_clipping_risk = metrics.clipping_risk

        if reset_player:
            self.player.set_tracks(track.samples, filtered, track.sample_rate)
            self.player.set_loop(bool(self.loop_var.get()))
            self.player.set_gain(self.volume_var.get() / 100.0)
            self.player.set_muted(bool(self.muted_var.get()))
            self.player.set_source_mode(
                "original" if self.ab_mode_var.get() == "original" else "filtered"
            )
            self.play_btn.configure(text="▶ Play")
        else:
            self.player.update_filtered(filtered)

        eff_ord = "∞ (FFT)" if metrics.effective_order is None else str(metrics.effective_order)
        self.metric_labels["cutoff"].configure(text=metrics.cutoff_summary)
        self.metric_labels["order"].configure(text=eff_ord)
        self.metric_labels["in_rms"].configure(text=f"{metrics.input_rms_db:6.1f} dBFS")
        self.metric_labels["out_rms"].configure(
            text=f"{metrics.output_rms_db:6.1f} dBFS ({metrics.energy_change_db:+.1f} dB)"
        )
        self.metric_labels["ripple"].configure(text=f"{metrics.passband_ripple_db:.2f} dB")
        self.metric_labels["atten"].configure(text=f"{metrics.stopband_attenuation_db:.1f} dB")
        self.metric_labels["peak"].configure(
            text=f"{metrics.peak_in:.2f} → {metrics.peak_out:.2f}"
        )

        if metrics.clipping_risk:
            self.clip_led.configure(
                text="CLIP",
                bg=CLIP_ACTIVE_BG,
                fg=CLIP_ACTIVE_FG,
                highlightbackground="#ef4444",
            )
            self.clip_warn_label.configure(
                text="⚠ Stereo peak > 1.0 (ringing/ripple boost) — lower Vol or keep Normalize enabled on Export."
            )
        else:
            self.clip_led.configure(
                text="SAFE",
                bg=CLIP_IDLE_BG,
                fg=CLIP_IDLE_FG,
                highlightbackground=BORDER_SUBTLE,
            )
            self.clip_warn_label.configure(text="")

        self._dirty_tabs = [True, True, True]
        self._render_active_tab()
        if self.player.is_playing:
            mode = "Original (A)" if self.ab_mode_var.get() == "original" else "Filtered (B)"
            self._set_busy(False, f"Playing: {mode}")
        elif reset_player:
            self._set_busy(False, f"Loaded: {track.name}")
        else:
            self._set_busy(False, f"Updated: {FAMILY_LABELS[cfg.family]} ({metrics.cutoff_summary})")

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
        cur_sec, _ = self.player.get_position()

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
            render_signal_and_spectrum(
                fig, self.orig_mono, self.filt_mono, fs, cfg, playhead_sec=cur_sec
            )
        elif idx == 2:
            scale: SpectrogramScale = (
                "linear" if self.spec_scale_var.get() == "linear" else "log"
            )
            render_spectrograms(
                fig,
                self.orig_mono,
                self.filt_mono,
                fs,
                cfg,
                freq_scale=scale,
                playhead_sec=cur_sec,
            )

        self.canvases[idx].draw_idle()
        self._dirty_tabs[idx] = False

    def _update_playhead_lines(self, cur_sec: float) -> None:
        if abs(cur_sec - self._last_playhead_x) < 0.015:
            return
        self._last_playhead_x = cur_sec
        idx = self.notebook.index(self.notebook.select())
        if idx in (1, 2) and not self._dirty_tabs[idx]:
            lines = getattr(self.figures[idx], "_playhead_lines", [])
            if lines:
                for ln in lines:
                    ln.set_xdata([cur_sec, cur_sec])
                self.canvases[idx].draw_idle()

    def _poll_playback_ui(self) -> None:
        if self._closed:
            return
        while True:
            try:
                cb = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            cb()

        if self.track is not None:
            cur, total = self.player.get_position()
            if not self._seeking and total > 0:
                self._updating_progress = True
                self.progress_var.set(min(1.0, max(0.0, cur / total)))
                self._updating_progress = False
                self.time_label.configure(text=f"{_fmt_time(cur)} / {_fmt_time(total)}")
                if self.player.is_playing:
                    self._update_playhead_lines(cur)
            if not self.player.is_playing and self.play_btn.cget("text") != "▶ Play":
                self.play_btn.configure(text="▶ Play")
                self._set_busy(False, "Playback finished.")
        self.after(50, self._poll_playback_ui)

    def _show_quick_guide(self) -> None:
        dlg = tk.Toplevel(self)
        dlg.title("Quick Guide — Non-Ideal Audio Filter Studio")
        dlg.configure(bg=BG_FIG)
        dlg.resizable(False, False)
        dlg.transient(self)
        _enable_windows_dark_titlebar(dlg)

        body = tk.Frame(dlg, bg=BG_AX, padx=16, pady=14, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(
            body,
            text="Keyboard Shortcuts",
            bg=BG_AX,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        shortcuts = (
            "Space          Play / Pause audio\n"
            "A / B          Switch Original (A) vs. Filtered (B)\n"
            "L / M          Toggle Loop / Mute output\n"
            "Ctrl+O / E     Open audio file / Export filtered audio\n"
            "Ctrl+1 / 2 / 3 Switch Bode, Waveform, or Spectrogram tab\n"
            "Ctrl+Z / R     Undo filter change / Reset default"
        )
        tk.Label(
            body,
            text=shortcuts,
            bg=BG_AX,
            fg=TEXT_MAIN,
            font=("Consolas", 9),
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 10))

        tk.Label(
            body,
            text="Filter Family Cheat Sheet",
            bg=BG_AX,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        guide = (
            "• Butterworth — Flattest passband, smooth natural roll-off.\n"
            "• Chebyshev I — Steeper slope; adds Passband Ripple (Rp).\n"
            "• Chebyshev II — Flat passband; notches & ripple in Stopband (Rs).\n"
            "• Elliptic — Steepest possible cutoff for Order N; ripples in both bands.\n"
            "• Bessel — Flattest Group Delay; best transient clarity, gentle slope.\n"
            "• Ideal (FFT) — Instant brick-wall cutoff; exhibits pre/post Gibbs ringing.\n"
            "• Zero-Phase — Forward-backward filtering: 0° phase shift, 2× effective slope."
        )
        tk.Label(
            body,
            text=guide,
            bg=BG_AX,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 12))

        ttk.Button(body, text="Close", style="Accent.TButton", command=dlg.destroy).pack(anchor="e")
        dlg.bind("<Escape>", lambda _e: dlg.destroy())

    def _on_close(self) -> None:
        self._closed = True
        self.player.close()
        self.destroy()
