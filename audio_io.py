"""Audio file I/O, musical demo signal synthesis, and real-time A/B playback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Literal

import numpy as np
import sounddevice as sd
import soundfile as sf

PlaybackSource = Literal["original", "filtered"]

DEMO_PRESETS: dict[str, str] = {
    "music_synth": "Synth Music Loop (Bass + Chords + Lead + Hi-Hat)",
    "multitone_noise": "Multi-Tone + Noise (120 / 600 / 2500 / 8000 Hz)",
    "log_chirp": "Log Frequency Sweep (40 Hz -> 16 kHz)",
}

SUPPORTED_AUDIO_FILETYPES: list[tuple[str, str]] = [
    ("Audio Files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif"),
    ("WAV Audio", "*.wav"),
    ("MP3 Audio", "*.mp3"),
    ("FLAC Audio", "*.flac"),
    ("OGG Audio", "*.ogg"),
    ("All Files", "*.*"),
]


@dataclass
class AudioTrack:
    """In-memory representation of a loaded or synthesized audio track."""

    name: str
    samples: np.ndarray  # shape (N, C), float64
    sample_rate: int
    source_path: Path | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        self.samples = arr

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_sec(self) -> float:
        return self.num_samples / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def mono_mix(self) -> np.ndarray:
        """Return a 1D mono mixdown for analysis and plotting."""
        if self.channels == 1:
            return self.samples[:, 0]
        return np.mean(self.samples, axis=1)


def load_audio(path: str | Path) -> AudioTrack:
    """Load an audio file (WAV, MP3, FLAC, OGG, AIFF) into an AudioTrack."""
    file_path = Path(path)
    data, fs = sf.read(str(file_path), dtype="float64", always_2d=True)
    return AudioTrack(
        name=file_path.name,
        samples=data,
        sample_rate=int(fs),
        source_path=file_path,
    )


def save_audio(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    normalize: bool = False,
) -> None:
    """Export audio samples to disk with clipping protection or normalization."""
    file_path = Path(path)
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]

    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if normalize and peak > 1e-12:
        data = data * (0.95 / peak)
    else:
        data = np.clip(data, -1.0, 1.0)

    sf.write(str(file_path), data, int(sample_rate))


def _synthesize_music_loop(duration: float, fs: int) -> np.ndarray:
    """Create a rich, full-spectrum stereo musical loop for filter exploration."""
    n = int(round(duration * fs))
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(42)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # 120 BPM => 0.5 s per beat, 2.0 s per 4-beat bar
    beat_sec = 0.5
    # Chord progression: Am - F - C - G (repeats cleanly over duration)
    chords = [
        (110.0, [220.0, 261.63, 329.63, 440.0]),   # Am
        (87.31, [174.61, 220.0, 261.63, 349.23]),  # F
        (130.81, [261.63, 329.63, 392.0, 523.25]), # C
        (98.00, [196.0, 246.94, 293.66, 392.0]),   # G
    ]
    bar_sec = 4.0 * beat_sec

    # 1. Sub-bass + warm harmonic bass & stereo chord pad per bar
    num_bars = max(1, int(np.ceil(duration / bar_sec)))
    for bar_idx in range(num_bars):
        start_s = bar_idx * bar_sec
        end_s = min(duration, (bar_idx + 1) * bar_sec)
        i0 = int(round(start_s * fs))
        i1 = int(round(end_s * fs))
        if i1 <= i0:
            continue

        seg_t = t[i0:i1] - start_s
        seg_len = i1 - i0
        bass_f, chord_freqs = chords[bar_idx % len(chords)]

        # Smooth bar envelope
        fade = min(int(0.04 * fs), seg_len // 4)
        env = np.ones(seg_len, dtype=np.float64)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)

        # Bass (sub + 2nd + 3rd harmonic)
        bass = (
            0.34 * np.sin(2.0 * np.pi * bass_f * seg_t)
            + 0.14 * np.sin(2.0 * np.pi * (2.0 * bass_f) * seg_t)
            + 0.05 * np.sin(2.0 * np.pi * (3.0 * bass_f) * seg_t)
        ) * env

        # Stereo slightly-detuned warm pad
        pad_l = np.zeros(seg_len, dtype=np.float64)
        pad_r = np.zeros(seg_len, dtype=np.float64)
        for cf in chord_freqs:
            pad_l += 0.08 * np.sin(2.0 * np.pi * (cf * 0.998) * seg_t)
            pad_r += 0.08 * np.sin(2.0 * np.pi * (cf * 1.002) * seg_t)
            pad_l += 0.03 * np.sin(2.0 * np.pi * (2.0 * cf) * seg_t)
            pad_r += 0.03 * np.sin(2.0 * np.pi * (2.0 * cf) * seg_t)

        left[i0:i1] += bass + pad_l * env
        right[i0:i1] += bass + pad_r * env

    # 2. Bright arpeggio pluck (mid-high 800 Hz - 3.5 kHz) on 8th notes
    eighth_sec = 0.5 * beat_sec
    num_eighths = int(np.floor(duration / eighth_sec))
    for step in range(num_eighths):
        start_s = step * eighth_sec
        i0 = int(round(start_s * fs))
        note_len = min(int(0.28 * fs), n - i0)
        if note_len <= 0:
            continue

        bar_idx = int(start_s // bar_sec)
        _, chord_freqs = chords[bar_idx % len(chords)]
        note_f = chord_freqs[step % len(chord_freqs)] * 2.0  # octave up

        nt = np.arange(note_len, dtype=np.float64) / fs
        pluck_env = np.exp(-nt / 0.075) * (1.0 - np.exp(-nt / 0.004))
        pluck = (
            0.16 * np.sin(2.0 * np.pi * note_f * nt)
            + 0.09 * np.sin(2.0 * np.pi * 2.0 * note_f * nt)
            + 0.04 * np.sin(2.0 * np.pi * 3.0 * note_f * nt)
        ) * pluck_env

        pan = 0.35 if (step % 2 == 0) else 0.65
        left[i0 : i0 + note_len] += pluck * (1.0 - pan + 0.3)
        right[i0 : i0 + note_len] += pluck * (pan + 0.3)

    # 3. Kick drum (low pitch drop 135 Hz -> 48 Hz) on quarter beats
    num_beats = int(np.floor(duration / beat_sec))
    for beat in range(num_beats):
        i0 = int(round(beat * beat_sec * fs))
        kick_len = min(int(0.18 * fs), n - i0)
        if kick_len <= 0:
            continue
        kt = np.arange(kick_len, dtype=np.float64) / fs
        freq_sweep = 48.0 + 90.0 * np.exp(-kt / 0.025)
        phase = 2.0 * np.pi * np.cumsum(freq_sweep) / fs
        kick = 0.32 * np.sin(phase) * np.exp(-kt / 0.065)
        left[i0 : i0 + kick_len] += kick
        right[i0 : i0 + kick_len] += kick

    # 4. Crisp hi-hat shimmer (high-frequency noise 5 kHz - 14 kHz) on off-beats
    for step in range(num_eighths):
        i0 = int(round(step * eighth_sec * fs))
        hat_len = min(int(0.06 * fs), n - i0)
        if hat_len <= 4:
            continue
        ht = np.arange(hat_len, dtype=np.float64) / fs
        noise = rng.standard_normal(hat_len)
        # First-difference high-pass emphasizes treble frequencies naturally
        bright_noise = np.diff(noise, prepend=noise[0])
        bright_noise = np.diff(bright_noise, prepend=bright_noise[0])
        accent = 0.10 if (step % 2 == 1) else 0.055
        hat = accent * bright_noise * np.exp(-ht / 0.016)
        left[i0 : i0 + hat_len] += hat * 0.9
        right[i0 : i0 + hat_len] += hat * 1.1

    stereo = np.column_stack([left, right])
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = stereo * (0.82 / peak)
    return stereo


def _synthesize_multitone_noise(duration: float, fs: int) -> np.ndarray:
    """Create a 4-tone test signal (120, 600, 2500, 8000 Hz) plus light noise."""
    n = int(round(duration * fs))
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(123)

    sig = (
        0.26 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.24 * np.sin(2.0 * np.pi * 600.0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 2500.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 8000.0 * t)
        + 0.03 * rng.standard_normal(n)
    )

    fade = min(int(0.03 * fs), n // 8)
    if fade > 0:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)

    sig = sig * (0.80 / max(float(np.max(np.abs(sig))), 1e-12))
    return np.column_stack([sig, sig])


def _synthesize_log_chirp(duration: float, fs: int) -> np.ndarray:
    """Create a logarithmic frequency sweep from 40 Hz to 16 kHz."""
    n = int(round(duration * fs))
    t = np.arange(n, dtype=np.float64) / fs
    f0 = 40.0
    f1 = min(16000.0, 0.42 * fs)
    k = (f1 / f0) ** (1.0 / max(duration, 1e-6))
    phase = 2.0 * np.pi * f0 * ((k ** t - 1.0) / np.log(k))
    sig = 0.72 * np.sin(phase)

    fade = min(int(0.05 * fs), n // 10)
    if fade > 0:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)

    return np.column_stack([sig, sig])


def generate_demo_track(
    preset: str = "music_synth",
    duration: float = 6.0,
    fs: int = 44100,
) -> AudioTrack:
    """Generate a built-in stereo demo track for immediate filtering & listening."""
    if preset == "music_synth":
        samples = _synthesize_music_loop(duration, fs)
    elif preset == "multitone_noise":
        samples = _synthesize_multitone_noise(duration, fs)
    elif preset == "log_chirp":
        samples = _synthesize_log_chirp(duration, fs)
    else:
        raise ValueError(f"Unknown demo preset: {preset}")

    label = DEMO_PRESETS[preset]
    return AudioTrack(name=label, samples=samples, sample_rate=int(fs), source_path=None)


class AudioPlayer:
    """Thread-safe streaming audio player with live A/B Original/Filtered toggle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: sd.OutputStream | None = None
        self._original: np.ndarray = np.zeros((1, 2), dtype=np.float32)
        self._filtered: np.ndarray = np.zeros((1, 2), dtype=np.float32)
        self._fs: int = 44100
        self._channels: int = 2
        self._pos: int = 0
        self._playing: bool = False
        self._loop: bool = True
        self._source_mode: PlaybackSource = "filtered"
        self._gain: float = 1.0
        self._muted: bool = False
        self._prev_buffer: np.ndarray | None = None
        self._xfade_remaining: int = 0
        self._xfade_total: int = 256
        self.last_error: str | None = None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def source_mode(self) -> PlaybackSource:
        with self._lock:
            return self._source_mode

    @property
    def gain(self) -> float:
        with self._lock:
            return self._gain

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    def _prepare_buffer(self, data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _active_buffer_unlocked(self) -> np.ndarray:
        return self._original if self._source_mode == "original" else self._filtered

    def set_tracks(
        self,
        original: np.ndarray,
        filtered: np.ndarray,
        sample_rate: int,
    ) -> None:
        """Load a new audio track pair and reset the playhead."""
        orig_buf = self._prepare_buffer(original)
        filt_buf = self._prepare_buffer(filtered)
        need_reopen = False

        with self._lock:
            was_playing = self._playing
            if sample_rate != self._fs or orig_buf.shape[1] != self._channels:
                need_reopen = True
            self._original = orig_buf
            self._filtered = filt_buf
            self._fs = int(sample_rate)
            self._channels = int(orig_buf.shape[1])
            self._pos = 0
            self._prev_buffer = None
            self._xfade_remaining = 0

        if need_reopen:
            self._close_stream()
            if was_playing:
                self.play()

    def update_filtered(self, filtered: np.ndarray) -> None:
        """Hot-swap the filtered audio buffer with a short click-free crossfade."""
        filt_buf = self._prepare_buffer(filtered)
        with self._lock:
            if filt_buf.shape == self._filtered.shape:
                if self._playing and self._source_mode == "filtered":
                    self._prev_buffer = self._filtered
                    self._xfade_total = min(256, max(16, int(0.006 * self._fs)))
                    self._xfade_remaining = self._xfade_total
                self._filtered = filt_buf

    def set_source_mode(self, mode: PlaybackSource) -> None:
        """Switch seamlessly between 'original' and 'filtered' during playback."""
        with self._lock:
            if mode == self._source_mode:
                return
            if self._playing:
                self._prev_buffer = self._active_buffer_unlocked()
                self._xfade_total = min(256, max(16, int(0.006 * self._fs)))
                self._xfade_remaining = self._xfade_total
            self._source_mode = mode

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def set_gain(self, gain: float) -> None:
        """Set playback output gain (0.0 to 1.5 linear)."""
        with self._lock:
            self._gain = float(np.clip(gain, 0.0, 1.5))

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def seek_fraction(self, fraction: float) -> None:
        with self._lock:
            n = self._original.shape[0]
            self._pos = int(np.clip(fraction, 0.0, 1.0) * max(0, n - 1))

    def get_position(self) -> tuple[float, float]:
        """Return (current_seconds, total_seconds)."""
        with self._lock:
            total_samples = self._original.shape[0]
            fs = max(1, self._fs)
            return self._pos / fs, total_samples / fs

    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: object,
        _status: object,
    ) -> None:
        with self._lock:
            if not self._playing or self._original.shape[0] == 0:
                outdata.fill(0.0)
                return

            buf = self._active_buffer_unlocked()
            n = buf.shape[0]
            out_idx = 0

            while out_idx < frames:
                remaining = frames - out_idx
                avail = n - self._pos
                if avail <= 0:
                    if self._loop:
                        self._pos = 0
                        avail = n
                    else:
                        outdata[out_idx:].fill(0.0)
                        self._playing = False
                        break

                chunk = min(remaining, avail)
                new_slice = buf[self._pos : self._pos + chunk]

                if self._xfade_remaining > 0 and self._prev_buffer is not None:
                    xf = min(chunk, self._xfade_remaining)
                    prev_slice = self._prev_buffer[self._pos : self._pos + xf]
                    done = self._xfade_total - self._xfade_remaining
                    alpha = (
                        np.arange(done, done + xf, dtype=np.float32)
                        / float(self._xfade_total)
                    )[:, np.newaxis]
                    outdata[out_idx : out_idx + xf] = (
                        (1.0 - alpha) * prev_slice + alpha * new_slice[:xf]
                    )
                    if chunk > xf:
                        outdata[out_idx + xf : out_idx + chunk] = new_slice[xf:]
                    self._xfade_remaining -= xf
                    if self._xfade_remaining <= 0:
                        self._prev_buffer = None
                else:
                    outdata[out_idx : out_idx + chunk] = new_slice

                self._pos += chunk
                out_idx += chunk

            effective_gain = 0.0 if self._muted else self._gain
            if effective_gain == 0.0:
                outdata.fill(0.0)
            else:
                if effective_gain != 1.0:
                    outdata *= effective_gain
                np.clip(outdata, -1.0, 1.0, out=outdata)

    def _ensure_stream(self) -> bool:
        if self._stream is not None and self._stream.active:
            return True
        self._close_stream()
        try:
            self._stream = sd.OutputStream(
                samplerate=self._fs,
                channels=self._channels,
                dtype="float32",
                blocksize=1024,
                callback=self._callback,
            )
            self._stream.start()
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self._stream = None
            return False

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

    def play(self) -> bool:
        """Start or resume audio playback."""
        with self._lock:
            if self._pos >= self._original.shape[0]:
                self._pos = 0
            self._playing = True
        if not self._ensure_stream():
            with self._lock:
                self._playing = False
            return False
        return True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pos = 0

    def close(self) -> None:
        self.stop()
        self._close_stream()
