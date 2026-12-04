# Non-Ideal Audio Filter Studio

An interactive Python desktop application for shaping and analyzing music and audio signals with **LPF**, **HPF**, **BPF**, and **BSF** filters using classical non-ideal IIR approximations compared directly against an **Ideal (brick-wall)** reference filter.

## Features

- **4 Filter Band Modes**: Low-Pass (`LPF`), High-Pass (`HPF`), Band-Pass (`BPF`), and Band-Stop / Notch (`BSF`).
- **5 Classical Non-Ideal IIR Families + Ideal Reference**:
  - **Butterworth** — Maximally flat passband, smooth monotonic roll-off ($-20N\text{ dB/decade}$).
  - **Chebyshev Type I** — Equiripple passband ($R_p$), steeper transition than Butterworth.
  - **Chebyshev Type II (Inverse)** — Flat passband, equiripple stopband ($R_s$) with transmission zeros.
  - **Elliptic (Cauer)** — Steepest possible roll-off for a given order $N$, with ripples in both passband and stopband.
  - **Bessel (Thomson)** — Maximally flat group delay (linear phase / minimal transient ringing), gentlest roll-off.
  - **Ideal (Brick-Wall)** — FFT-domain sharp cutoff reference for visual and audible comparison (including Gibbs ringing).
- **Causal vs. Zero-Phase Filtering**: Switch between causal `sosfilt` (real-world phase shift & group delay) and zero-phase `sosfiltfilt` (flat zero phase, doubled effective roll-off).
- **Music & Signal Support**:
  - Load local `.wav`, `.mp3`, `.flac`, `.ogg`, or `.aiff` music files.
  - Built-in stereo **Synth Music Loop**, **Multi-Tone + Noise**, and **Log Frequency Sweep** generators for instant testing.
  - Real-time **A/B Original ↔ Filtered** playback switching while adjusting sliders live.
  - Export filtered audio to `.wav`, `.flac`, or `.ogg` with optional peak normalization.
- **3 Interactive Visualization Tabs**:
  1. **Frequency Response**: Bode magnitude (with Ideal overlay and optional all-5-IIR comparison) + Phase / Group Delay.
  2. **Waveform & Spectrum**: Original vs. Filtered time-domain waveform and Welch PSD frequency spectrum.
  3. **Spectrogram**: Original vs. Filtered STFT spectrograms with cutoff markers.

## Setup & Usage

```powershell
# Launch the desktop GUI
C:\Users\Muhadli\audio_filter_studio\.venv\Scripts\python.exe C:\Users\Muhadli\audio_filter_studio\main.py

# Or open a specific song directly
C:\Users\Muhadli\audio_filter_studio\.venv\Scripts\python.exe C:\Users\Muhadli\audio_filter_studio\main.py --file "path\to\song.mp3"
```

## Running Automated Tests

```powershell
C:\Users\Muhadli\audio_filter_studio\.venv\Scripts\python.exe -m unittest discover -s C:\Users\Muhadli\audio_filter_studio\tests -v
```
