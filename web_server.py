"""Local HTTP + JSON API server powering the Web UI for Non-Ideal Audio Filter Studio.

Uses only Python standard library (`http.server`) alongside the existing DSP (`filters.py`)
and audio I/O (`audio_io.py`) modules — no external web framework required.
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
import mimetypes
from pathlib import Path
import socket
import tempfile
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy import signal
import soundfile as sf

from audio_io import (
    DEMO_PRESETS,
    AudioTrack,
    generate_demo_track,
    load_audio,
    save_audio,
)
from filters import (
    BAND_LABELS,
    FAMILY_LABELS,
    IIR_FAMILIES,
    FilterConfig,
    apply_filter,
    compute_frequency_response,
    compute_ideal_mask,
    compute_metrics,
    validate_config,
)

WEB_DIR = Path(__file__).resolve().parent / "web"

FAMILY_DESCRIPTIONS: dict[str, str] = {
    "butterworth": "Maximally flat passband; smooth monotonic roll-off (-20N dB/dec).",
    "cheby1": "Equiripple passband (Rp); steeper cutoff roll-off than Butterworth.",
    "cheby2": "Flat passband with equiripple stopband (Rs) and transmission zeros.",
    "elliptic": "Sharpest possible transition for order N; ripples in both bands.",
    "bessel": "Maximally flat group delay; best transient preservation, gentlest roll-off.",
    "ideal": "FFT brick-wall reference; infinite roll-off but exhibits Gibbs ringing.",
}

SHORT_DEMO_LABELS: dict[str, str] = {
    "music_synth": "Synth Music Loop",
    "multitone_noise": "Multi-Tone + Noise",
    "log_chirp": "Log Sweep (40 Hz–16 kHz)",
}


def _decimate_minmax_pairs(y: np.ndarray, bins: int = 700) -> tuple[list[float], list[float]]:
    """Return min and max arrays of length `bins` for sharp envelope rendering."""
    n = len(y)
    if n == 0:
        return [0.0], [0.0]
    bins = max(16, min(bins, n))
    idx = np.linspace(0, n, bins + 1, dtype=int)
    mins = np.empty(bins, dtype=np.float64)
    maxs = np.empty(bins, dtype=np.float64)
    for i in range(bins):
        seg = y[idx[i] : idx[i + 1]]
        if seg.size == 0:
            mins[i] = maxs[i] = 0.0
        else:
            mins[i] = float(np.min(seg))
            maxs[i] = float(np.max(seg))
    return [round(float(v), 4) for v in mins], [round(float(v), 4) for v in maxs]


def _bar_energies(y: np.ndarray, num_bars: int = 84) -> list[float]:
    """Compute normalized RMS bar heights (0..1) for the bottom bar visualizer dock."""
    n = len(y)
    if n == 0:
        return [0.0] * num_bars
    idx = np.linspace(0, n, num_bars + 1, dtype=int)
    vals = np.empty(num_bars, dtype=np.float64)
    for i in range(num_bars):
        seg = y[idx[i] : idx[i + 1]]
        vals[i] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
    peak = float(np.max(vals))
    if peak > 1e-12:
        vals = vals / peak
    return [round(float(v), 3) for v in vals]


def _wav_bytes(samples: np.ndarray, fs: int) -> bytes:
    """Encode float audio array into PCM-16 WAV bytes with clipping protection."""
    buf = io.BytesIO()
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    sf.write(buf, np.clip(data, -1.0, 1.0), int(fs), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _sanitize_list(arr: np.ndarray, decimals: int = 2) -> list[float | None]:
    out: list[float | None] = []
    for v in arr:
        fv = float(v)
        out.append(round(fv, decimals) if np.isfinite(fv) else None)
    return out


class StudioState:
    """Thread-safe in-memory session state for the Audio Filter Studio web server."""

    def __init__(self, initial_file: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.track: AudioTrack
        self.demo_key: str | None = "music_synth"
        self.config = FilterConfig(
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
        self.show_ideal = True
        self.compare_all = False
        self.phase_mode = "phase"
        self.spec_scale = "log"
        self.audio_version = 1

        self.filtered_samples: np.ndarray = np.zeros((1, 2), dtype=np.float64)
        self.orig_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self.filt_mono: np.ndarray = np.zeros(1, dtype=np.float64)
        self._orig_wav: bytes = b""
        self._filt_wav: bytes = b""
        self._cached_payload: dict[str, Any] = {}
        self._cached_spec: dict[str, Any] | None = None

        if initial_file is not None:
            self.load_local_file(initial_file)
        else:
            self.load_demo("music_synth")

    def _recompute_unlocked(self, track_changed: bool = False) -> None:
        fs = self.track.sample_rate
        cfg = validate_config(self.config, fs)
        self.config = cfg

        if track_changed:
            self.orig_mono = self.track.mono_mix()
            self._orig_wav = _wav_bytes(self.track.samples, fs)

        self.filtered_samples = apply_filter(self.track.samples, fs, cfg)
        self.filt_mono = (
            self.filtered_samples[:, 0]
            if self.filtered_samples.shape[1] == 1
            else np.mean(self.filtered_samples, axis=1)
        )
        self._filt_wav = _wav_bytes(self.filtered_samples, fs)
        self.audio_version += 1
        self._cached_spec = None
        self._cached_payload = self._build_payload_unlocked()

    def _build_payload_unlocked(self) -> dict[str, Any]:
        fs = float(self.track.sample_rate)
        cfg = self.config
        fmin = 20.0
        fmax = max(100.0, 0.49 * fs)
        freqs = np.geomspace(fmin, fmax, 360)

        metrics = compute_metrics(self.track.samples, self.filtered_samples, fs, cfg)

        # Active frequency response
        resp = compute_frequency_response(cfg, fs, freqs)
        gd_masked = np.where(resp.magnitude_db < -25.0, np.nan, resp.group_delay_ms)

        ideal_mask = compute_ideal_mask(cfg, freqs, fs)
        ideal_db = np.where(ideal_mask > 0.5, 0.0, -90.0)

        compare_curves: dict[str, dict[str, list[float | None]]] = {}
        if self.compare_all:
            for fam in IIR_FAMILIES:
                fam_resp = compute_frequency_response(replace(cfg, family=fam), fs, freqs)
                fam_gd = np.where(fam_resp.magnitude_db < -25.0, np.nan, fam_resp.group_delay_ms)
                compare_curves[fam] = {
                    "mag_db": _sanitize_list(fam_resp.magnitude_db, 2),
                    "phase_deg": _sanitize_list(fam_resp.phase_deg, 1),
                    "gd_ms": _sanitize_list(fam_gd, 2),
                }

        # Waveform envelope + bottom dock bars
        orig_min, orig_max = _decimate_minmax_pairs(self.orig_mono, bins=560)
        filt_min, filt_max = _decimate_minmax_pairs(self.filt_mono, bins=560)
        bars_orig = _bar_energies(self.orig_mono, num_bars=84)
        bars_filt = _bar_energies(self.filt_mono, num_bars=84)

        # Welch PSD Spectrum
        spec_freqs: list[float] = []
        spec_orig_db: list[float] = []
        spec_filt_db: list[float] = []
        n = len(self.orig_mono)
        if n >= 32:
            nperseg = min(4096, n)
            f_w, p_o = signal.welch(self.orig_mono, fs=fs, nperseg=nperseg, window="hann")
            _, p_f = signal.welch(self.filt_mono, fs=fs, nperseg=nperseg, window="hann")
            valid = (f_w >= fmin) & (f_w <= fmax)
            f_v = f_w[valid]
            db_o = 10.0 * np.log10(np.maximum(p_o[valid], 1e-16))
            db_f = 10.0 * np.log10(np.maximum(p_f[valid], 1e-16))
            ref = float(np.max(db_o)) if db_o.size else 0.0
            # Interpolate onto clean 320-point log grid for lightweight JSON & crisp log curve
            grid_f = np.geomspace(fmin, fmax, 320)
            spec_freqs = [round(float(x), 2) for x in grid_f]
            spec_orig_db = [round(float(v), 2) for v in np.interp(grid_f, f_v, db_o - ref)]
            spec_filt_db = [round(float(v), 2) for v in np.interp(grid_f, f_v, db_f - ref)]

        return {
            "audio_version": self.audio_version,
            "track": {
                "name": self.track.name,
                "sample_rate": self.track.sample_rate,
                "channels": self.track.channels,
                "duration_sec": round(self.track.duration_sec, 3),
                "demo_key": self.demo_key,
                "fmin_hz": fmin,
                "fmax_hz": round(min(20000.0, 0.48 * fs), 1),
            },
            "config": {
                "band": cfg.band,
                "family": cfg.family,
                "cutoff_hz": round(cfg.cutoff_hz, 2),
                "low_cut_hz": round(cfg.low_cut_hz, 2),
                "high_cut_hz": round(cfg.high_cut_hz, 2),
                "order": cfg.order,
                "rp_db": round(cfg.rp_db, 2),
                "rs_db": round(cfg.rs_db, 1),
                "zero_phase": cfg.zero_phase,
            },
            "view_options": {
                "show_ideal": self.show_ideal,
                "compare_all": self.compare_all,
                "phase_mode": self.phase_mode,
                "spec_scale": self.spec_scale,
            },
            "metrics": {
                "input_rms_db": round(metrics.input_rms_db, 1),
                "output_rms_db": round(metrics.output_rms_db, 1),
                "energy_change_db": round(metrics.energy_change_db, 1),
                "peak_in": round(metrics.peak_in, 2),
                "peak_out": round(metrics.peak_out, 2),
                "clipping_risk": bool(metrics.clipping_risk),
                "effective_order": metrics.effective_order,
                "cutoff_summary": metrics.cutoff_summary,
                "passband_ripple_db": round(metrics.passband_ripple_db, 2),
                "stopband_attenuation_db": round(metrics.stopband_attenuation_db, 1),
            },
            "bode": {
                "freqs": [round(float(x), 2) for x in freqs],
                "mag_db": _sanitize_list(resp.magnitude_db, 2),
                "phase_deg": _sanitize_list(resp.phase_deg, 1),
                "gd_ms": _sanitize_list(gd_masked, 2),
                "ideal_db": [round(float(v), 1) for v in ideal_db],
                "compare": compare_curves,
            },
            "waveform": {
                "orig_min": orig_min,
                "orig_max": orig_max,
                "filt_min": filt_min,
                "filt_max": filt_max,
                "bars_orig": bars_orig,
                "bars_filt": bars_filt,
            },
            "spectrum": {
                "freqs": spec_freqs,
                "orig_db": spec_orig_db,
                "filt_db": spec_filt_db,
            },
            "catalog": {
                "demos": [
                    {"key": k, "label": SHORT_DEMO_LABELS.get(k, v), "detail": v}
                    for k, v in DEMO_PRESETS.items()
                ],
                "bands": [{"key": k, "label": v} for k, v in BAND_LABELS.items()],
                "families": [
                    {
                        "key": k,
                        "label": FAMILY_LABELS[k],
                        "description": FAMILY_DESCRIPTIONS[k],
                    }
                    for k in ("butterworth", "cheby1", "cheby2", "elliptic", "bessel", "ideal")
                ],
            },
        }

    def get_spectrogram(self, scale: str = "log") -> dict[str, Any]:
        """Compute compact quantized STFT spectrogram grids (uint8 0..255) for fast canvas rendering."""
        with self._lock:
            if self._cached_spec is not None and self._cached_spec.get("scale") == scale:
                return self._cached_spec

            fs = float(self.track.sample_rate)
            n = len(self.orig_mono)
            if n < 256:
                res = {"scale": scale, "rows": 0, "cols": 0, "orig": [], "filt": [], "fmin": 20.0, "fmax": 1000.0, "duration": self.track.duration_sec}
                self._cached_spec = res
                return res

            nperseg = min(1024, n)
            noverlap = int(0.75 * nperseg)
            f1, t1, s_orig = signal.spectrogram(
                self.orig_mono, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann"
            )
            _, _, s_filt = signal.spectrogram(
                self.filt_mono, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann"
            )

            db_orig = 10.0 * np.log10(np.maximum(s_orig, 1e-14))
            db_filt = 10.0 * np.log10(np.maximum(s_filt, 1e-14))

            vmax = float(np.percentile(db_orig, 99.5))
            vmin = vmax - 80.0

            f_cap = min(20000.0, 0.49 * fs)
            target_rows = 96
            target_cols = min(240, max(32, len(t1)))

            if scale == "log" and len(f1) > 2:
                f_lo = max(20.0, float(f1[1]))
                f_grid = np.geomspace(f_lo, f_cap, target_rows)
            else:
                f_lo = 0.0
                f_grid = np.linspace(0.0, f_cap, target_rows)

            t_idx = np.linspace(0, len(t1) - 1, target_cols, dtype=int)
            f_idx = np.clip(np.searchsorted(f1, f_grid), 0, len(f1) - 1)

            def _quantize(mat: np.ndarray) -> list[int]:
                sub = mat[np.ix_(f_idx, t_idx)]
                norm = np.clip((sub - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
                q = np.round(norm * 255.0).astype(np.uint8)
                return q.ravel().tolist()

            res = {
                "scale": scale,
                "rows": target_rows,
                "cols": target_cols,
                "fmin": round(f_lo, 2),
                "fmax": round(f_cap, 1),
                "vmin": round(vmin, 1),
                "vmax": round(vmax, 1),
                "duration": round(self.track.duration_sec, 3),
                "orig": _quantize(db_orig),
                "filt": _quantize(db_filt),
            }
            self._cached_spec = res
            return res

    def load_demo(self, preset_key: str) -> dict[str, Any]:
        track = generate_demo_track(preset_key, duration=6.0, fs=44100)
        with self._lock:
            self.track = track
            self.demo_key = preset_key
            self._recompute_unlocked(track_changed=True)
            return self._cached_payload

    def load_local_file(self, path: Path) -> dict[str, Any]:
        track = load_audio(path)
        with self._lock:
            self.track = track
            self.demo_key = None
            self._recompute_unlocked(track_changed=True)
            return self._cached_payload

    def load_uploaded_bytes(self, filename: str, raw: bytes) -> dict[str, Any]:
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            track = load_audio(tmp_path)
            track = AudioTrack(
                name=Path(filename).name,
                samples=track.samples,
                sample_rate=track.sample_rate,
                source_path=None,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
        with self._lock:
            self.track = track
            self.demo_key = None
            self._recompute_unlocked(track_changed=True)
            return self._cached_payload

    def update_filter(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cfg_in = body.get("config", body)
            new_cfg = FilterConfig(
                band=cfg_in.get("band", self.config.band),
                family=cfg_in.get("family", self.config.family),
                cutoff_hz=float(cfg_in.get("cutoff_hz", self.config.cutoff_hz)),
                low_cut_hz=float(cfg_in.get("low_cut_hz", self.config.low_cut_hz)),
                high_cut_hz=float(cfg_in.get("high_cut_hz", self.config.high_cut_hz)),
                order=int(round(float(cfg_in.get("order", self.config.order)))),
                rp_db=float(cfg_in.get("rp_db", self.config.rp_db)),
                rs_db=float(cfg_in.get("rs_db", self.config.rs_db)),
                zero_phase=bool(cfg_in.get("zero_phase", self.config.zero_phase)),
            )
            if "show_ideal" in body:
                self.show_ideal = bool(body["show_ideal"])
            if "compare_all" in body:
                self.compare_all = bool(body["compare_all"])
            if "phase_mode" in body and body["phase_mode"] in ("phase", "group_delay"):
                self.phase_mode = body["phase_mode"]
            if "spec_scale" in body and body["spec_scale"] in ("log", "linear"):
                self.spec_scale = body["spec_scale"]

            self.config = new_cfg
            self._recompute_unlocked(track_changed=False)
            return self._cached_payload

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._cached_payload

    def get_wav(self, which: str) -> bytes:
        with self._lock:
            return self._orig_wav if which == "original" else self._filt_wav

    def export_audio_bytes(self, fmt: str = "wav", normalize: bool = True) -> tuple[str, bytes]:
        ext = fmt.lower().lstrip(".")
        if ext not in ("wav", "flac", "ogg"):
            ext = "wav"
        with self._lock:
            samples = self.filtered_samples.copy()
            fs = self.track.sample_rate
            cfg = self.config
        filename = f"filtered_{cfg.band}_{cfg.family}.{ext}"
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            save_audio(tmp_path, samples, fs, normalize=normalize)
            data = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)
        return filename, data


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    initial_file: Path | None = None,
) -> tuple[ThreadingHTTPServer, StudioState]:
    """Create a configured ThreadingHTTPServer bound to localhost."""
    state = StudioState(initial_file=initial_file)

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # Keep terminal output quiet

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/state":
                self._send_json(state.get_state())
                return
            if path == "/api/spectrogram":
                scale = qs.get("scale", ["log"])[0]
                self._send_json(state.get_spectrogram(scale))
                return
            if path == "/api/audio/original.wav":
                self._send_bytes(state.get_wav("original"), "audio/wav")
                return
            if path == "/api/audio/filtered.wav":
                self._send_bytes(state.get_wav("filtered"), "audio/wav")
                return
            if path == "/api/export":
                fmt = qs.get("format", ["wav"])[0]
                norm = qs.get("normalize", ["1"])[0] not in ("0", "false", "False")
                try:
                    fname, data = state.export_audio_bytes(fmt=fmt, normalize=norm)
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": str(exc)}, status=400)
                    return
                mime = mimetypes.guess_type(fname)[0] or "application/octet-stream"
                self._send_bytes(
                    data,
                    mime,
                    extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

            # Static web assets
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            asset = (WEB_DIR / rel).resolve()
            if not str(asset).startswith(str(WEB_DIR.resolve())) or not asset.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            mime = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
            if mime.startswith("text/") or mime.endswith("javascript"):
                mime = f"{mime}; charset=utf-8"
            self._send_bytes(asset.read_bytes(), mime)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            raw = self._read_body()

            try:
                if path == "/api/filter":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    self._send_json(state.update_filter(body))
                    return
                if path == "/api/demo":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    preset = str(body.get("preset", "music_synth"))
                    self._send_json(state.load_demo(preset))
                    return
                if path == "/api/upload":
                    fname = self.headers.get("X-Filename", "uploaded.wav")
                    if not raw:
                        self._send_json({"error": "Empty audio upload."}, status=400)
                        return
                    self._send_json(state.load_uploaded_bytes(fname, raw))
                    return
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"error": "Not found"}, status=404)

    server = ThreadingHTTPServer((host, port), StudioHandler)
    return server, state


def find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])
