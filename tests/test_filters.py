"""Automated test suite for Non-Ideal Audio Filter Studio."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_io import DEMO_PRESETS, AudioPlayer, generate_demo_track, load_audio, save_audio
from filters import (
    BAND_LABELS,
    FAMILY_LABELS,
    FilterBand,
    FilterConfig,
    FilterFamily,
    apply_filter,
    compute_frequency_response,
    compute_metrics,
    validate_config,
)
from plotting import (
    render_frequency_response,
    render_signal_and_spectrum,
    render_spectrograms,
)


def _tone_power_db(sig: np.ndarray, fs: int, target_hz: float) -> float:
    """Measure narrowband FFT magnitude (dB) near target_hz."""
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win)) / (np.sum(win) * 0.5)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    lo = max(0, idx - 2)
    hi = min(len(spec), idx + 3)
    peak = float(np.max(spec[lo:hi]))
    return float(20.0 * np.log10(max(peak, 1e-12)))


class TestFiltersAndStudio(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 44100
        self.t = np.arange(self.fs, dtype=np.float64) / self.fs
        self.three_tone = (
            0.3 * np.sin(2.0 * np.pi * 120.0 * self.t)
            + 0.3 * np.sin(2.0 * np.pi * 1200.0 * self.t)
            + 0.3 * np.sin(2.0 * np.pi * 8000.0 * self.t)
        )
        self.three_tone_stereo = np.column_stack([self.three_tone, 0.8 * self.three_tone])

    def test_all_24_band_family_combinations_mono_and_stereo(self) -> None:
        bands: list[FilterBand] = list(BAND_LABELS.keys())
        families: list[FilterFamily] = list(FAMILY_LABELS.keys())

        for band in bands:
            for family in families:
                for zero_phase in (False, True):
                    cfg = FilterConfig(
                        band=band,
                        family=family,
                        cutoff_hz=1200.0,
                        low_cut_hz=400.0,
                        high_cut_hz=3200.0,
                        order=4,
                        rp_db=1.0,
                        rs_db=40.0,
                        zero_phase=zero_phase,
                    )
                    out_mono = apply_filter(self.three_tone, self.fs, cfg)
                    out_stereo = apply_filter(self.three_tone_stereo, self.fs, cfg)

                    self.assertEqual(out_mono.shape, self.three_tone.shape)
                    self.assertEqual(out_stereo.shape, self.three_tone_stereo.shape)
                    self.assertTrue(
                        np.all(np.isfinite(out_mono)),
                        f"Non-finite mono output for {band}/{family}/zp={zero_phase}",
                    )
                    self.assertTrue(
                        np.all(np.isfinite(out_stereo)),
                        f"Non-finite stereo output for {band}/{family}/zp={zero_phase}",
                    )
                    self.assertLess(float(np.max(np.abs(out_mono))), 3.0)

    def test_frequency_selectivity_lpf_hpf_bpf_bsf(self) -> None:
        families: list[FilterFamily] = list(FAMILY_LABELS.keys())
        in_120 = _tone_power_db(self.three_tone, self.fs, 120.0)
        in_1200 = _tone_power_db(self.three_tone, self.fs, 1200.0)
        in_8000 = _tone_power_db(self.three_tone, self.fs, 8000.0)

        for fam in families:
            # LPF: pass 120 Hz, attenuate 8000 Hz
            lpf = apply_filter(
                self.three_tone,
                self.fs,
                FilterConfig(band="lowpass", family=fam, cutoff_hz=500.0, order=4),
            )
            self.assertGreater(_tone_power_db(lpf, self.fs, 120.0), in_120 - 3.0, fam)
            self.assertLess(_tone_power_db(lpf, self.fs, 8000.0), in_8000 - 25.0, fam)

            # HPF: pass 8000 Hz, attenuate 120 Hz
            hpf = apply_filter(
                self.three_tone,
                self.fs,
                FilterConfig(band="highpass", family=fam, cutoff_hz=3000.0, order=4),
            )
            self.assertGreater(_tone_power_db(hpf, self.fs, 8000.0), in_8000 - 3.0, fam)
            self.assertLess(_tone_power_db(hpf, self.fs, 120.0), in_120 - 25.0, fam)

            # BPF: pass 1200 Hz, attenuate 120 Hz & 8000 Hz
            bpf = apply_filter(
                self.three_tone,
                self.fs,
                FilterConfig(
                    band="bandpass",
                    family=fam,
                    low_cut_hz=450.0,
                    high_cut_hz=2600.0,
                    order=4,
                ),
            )
            self.assertGreater(_tone_power_db(bpf, self.fs, 1200.0), in_1200 - 3.5, fam)
            self.assertLess(_tone_power_db(bpf, self.fs, 120.0), in_120 - 15.0, fam)
            self.assertLess(_tone_power_db(bpf, self.fs, 8000.0), in_8000 - 15.0, fam)

            # BSF: reject 1200 Hz, pass 120 Hz & 8000 Hz
            bsf = apply_filter(
                self.three_tone,
                self.fs,
                FilterConfig(
                    band="bandstop",
                    family=fam,
                    low_cut_hz=500.0,
                    high_cut_hz=2500.0,
                    order=4,
                ),
            )
            self.assertLess(_tone_power_db(bsf, self.fs, 1200.0), in_1200 - 18.0, fam)
            self.assertGreater(_tone_power_db(bsf, self.fs, 120.0), in_120 - 3.0, fam)
            self.assertGreater(_tone_power_db(bsf, self.fs, 8000.0), in_8000 - 3.0, fam)

    def test_non_ideal_family_tradeoffs_and_zero_phase(self) -> None:
        freqs = np.geomspace(50.0, 10000.0, 1000)
        idx_1500 = int(np.argmin(np.abs(freqs - 1500.0)))
        idx_2000 = int(np.argmin(np.abs(freqs - 2000.0)))

        r_butter = compute_frequency_response(
            FilterConfig(band="lowpass", family="butterworth", cutoff_hz=1000.0, order=4),
            self.fs,
            freqs,
        )
        r_ellip = compute_frequency_response(
            FilterConfig(
                band="lowpass",
                family="elliptic",
                cutoff_hz=1000.0,
                order=4,
                rp_db=1.0,
                rs_db=40.0,
            ),
            self.fs,
            freqs,
        )
        r_bessel = compute_frequency_response(
            FilterConfig(band="lowpass", family="bessel", cutoff_hz=1000.0, order=4),
            self.fs,
            freqs,
        )
        r_butter_zp = compute_frequency_response(
            FilterConfig(
                band="lowpass",
                family="butterworth",
                cutoff_hz=1000.0,
                order=4,
                zero_phase=True,
            ),
            self.fs,
            freqs,
        )

        # Transition steepness at 1.5*fc: Elliptic < Butterworth < Bessel (in dB)
        self.assertLess(r_ellip.magnitude_db[idx_1500], r_butter.magnitude_db[idx_1500])
        self.assertLess(r_butter.magnitude_db[idx_1500], r_bessel.magnitude_db[idx_1500])

        # Group delay flatness in passband [100 Hz, 700 Hz]: Bessel flatter than Elliptic
        pb = (freqs >= 100.0) & (freqs <= 700.0)
        bessel_gd_std = float(np.nanstd(r_bessel.group_delay_ms[pb]))
        ellip_gd_std = float(np.nanstd(r_ellip.group_delay_ms[pb]))
        self.assertLess(bessel_gd_std, ellip_gd_std)

        # Zero-phase doubles dB attenuation and cancels phase
        self.assertAlmostEqual(
            r_butter_zp.magnitude_db[idx_2000],
            2.0 * r_butter.magnitude_db[idx_2000],
            places=2,
        )
        self.assertTrue(np.allclose(r_butter_zp.phase_deg, 0.0))

    def test_validate_config_and_metrics(self) -> None:
        bad_cfg = FilterConfig(
            band="bandpass",
            family="cheby1",
            cutoff_hz=99999.0,
            low_cut_hz=5000.0,
            high_cut_hz=200.0,
            order=99,
            rp_db=-1.0,
            rs_db=2.0,
        )
        fixed = validate_config(bad_cfg, self.fs)
        self.assertLess(fixed.low_cut_hz, fixed.high_cut_hz)
        self.assertLess(fixed.cutoff_hz, 0.5 * self.fs)
        self.assertEqual(fixed.order, 12)

        out = apply_filter(self.three_tone, self.fs, fixed)
        metrics = compute_metrics(self.three_tone, out, self.fs, fixed)
        self.assertEqual(metrics.effective_order, 12)
        self.assertTrue(np.isfinite(metrics.energy_change_db))

    def test_demo_tracks_and_wav_roundtrip(self) -> None:
        for preset in DEMO_PRESETS:
            track = generate_demo_track(preset, duration=1.5, fs=44100)
            self.assertEqual(track.channels, 2)
            self.assertEqual(track.sample_rate, 44100)
            self.assertGreater(track.num_samples, 44100)
            self.assertLessEqual(float(np.max(np.abs(track.samples))), 1.0)

        track = generate_demo_track("music_synth", duration=1.0, fs=44100)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "filtered_test.wav"
            save_audio(out_wav, track.samples, track.sample_rate, normalize=True)
            reloaded = load_audio(out_wav)
            self.assertEqual(reloaded.sample_rate, 44100)
            self.assertEqual(reloaded.channels, 2)
            self.assertEqual(reloaded.num_samples, track.num_samples)

    def test_headless_plotting_all_tabs(self) -> None:
        track = generate_demo_track("music_synth", duration=1.0, fs=44100)
        orig_mono = track.mono_mix()
        cfg = FilterConfig(
            band="lowpass",
            family="cheby1",
            cutoff_hz=1000.0,
            order=4,
            rp_db=1.5,
        )
        filt_mono = apply_filter(orig_mono, track.sample_rate, cfg)

        fig = Figure(figsize=(8, 6), dpi=80)

        for phase_mode in ("phase", "group_delay"):
            render_frequency_response(
                fig,
                cfg,
                track.sample_rate,
                show_ideal=True,
                compare_all=True,
                phase_mode=phase_mode,  # type: ignore[arg-type]
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            self.assertGreater(buf.tell(), 1000)

        render_signal_and_spectrum(fig, orig_mono, filt_mono, track.sample_rate, cfg)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        self.assertGreater(buf.tell(), 1000)

        for scale in ("log", "linear"):
            render_spectrograms(
                fig,
                orig_mono,
                filt_mono,
                track.sample_rate,
                cfg,
                freq_scale=scale,  # type: ignore[arg-type]
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            self.assertGreater(buf.tell(), 1000)

    def test_stereo_clipping_and_narrow_bpf_metrics(self) -> None:
        # Opposite-phase stereo peaks cancel in mono mixdown but still clip in stereo
        n = 4096
        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        left[1000] = 1.15
        right[1000] = -0.85
        stereo_out = np.column_stack([left, right])
        stereo_in = stereo_out * 0.5

        cfg = FilterConfig(band="lowpass", family="butterworth", cutoff_hz=1200.0, order=4)
        metrics_stereo = compute_metrics(stereo_in, stereo_out, self.fs, cfg)
        self.assertGreater(metrics_stereo.peak_out, 1.0)
        self.assertTrue(metrics_stereo.clipping_risk)

        # Narrow BPF should still measure positive Chebyshev I passband ripple
        narrow_cfg = FilterConfig(
            band="bandpass",
            family="cheby1",
            low_cut_hz=950.0,
            high_cut_hz=1050.0,
            order=4,
            rp_db=3.0,
        )
        metrics_narrow = compute_metrics(self.three_tone, self.three_tone, self.fs, narrow_cfg)
        self.assertGreater(metrics_narrow.passband_ripple_db, 0.1)

    def test_audio_player_gain_and_mute_state(self) -> None:
        player = AudioPlayer()
        player.set_gain(0.65)
        self.assertAlmostEqual(player.gain, 0.65, places=3)
        player.set_gain(5.0)
        self.assertAlmostEqual(player.gain, 1.5, places=3)
        player.set_muted(True)
        self.assertTrue(player.is_muted)
        player.set_muted(False)
        self.assertFalse(player.is_muted)
        player.close()

    def test_web_studio_state_and_assets(self) -> None:
        from web_server import WEB_DIR, StudioState

        # Verify web UI assets exist and carry core markers
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
        js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("filterstudio", html)
        self.assertIn("--indigo-bar", css)
        self.assertIn("drawBarVisualizer", js)

        # Verify StudioState API methods end-to-end
        studio = StudioState()
        state = studio.get_state()
        self.assertEqual(state["config"]["band"], "lowpass")
        self.assertGreater(len(state["bode"]["freqs"]), 100)
        self.assertEqual(len(state["waveform"]["bars_filt"]), 84)

        updated = studio.update_filter(
            {
                "config": {
                    "band": "bandpass",
                    "family": "elliptic",
                    "low_cut_hz": 350.0,
                    "high_cut_hz": 3200.0,
                    "order": 4,
                    "rp_db": 1.0,
                    "rs_db": 45.0,
                    "zero_phase": False,
                },
                "compare_all": True,
                "phase_mode": "group_delay",
            }
        )
        self.assertEqual(updated["config"]["band"], "bandpass")
        self.assertEqual(updated["config"]["family"], "elliptic")
        self.assertIn("butterworth", updated["bode"]["compare"])

        spec = studio.get_spectrogram("log")
        self.assertEqual(spec["scale"], "log")
        self.assertGreater(spec["rows"], 0)
        self.assertEqual(len(spec["filt"]), spec["rows"] * spec["cols"])

        wav = studio.get_wav("filtered")
        self.assertTrue(wav.startswith(b"RIFF"))

        fname, exp = studio.export_audio_bytes(fmt="wav", normalize=True)
        self.assertTrue(fname.endswith(".wav"))
        self.assertTrue(exp.startswith(b"RIFF"))


if __name__ == "__main__":
    unittest.main()
