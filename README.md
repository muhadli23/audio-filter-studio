# Non-Ideal Audio Filter Studio

Aplikasi untuk mencoba filter frekuensi pada audio dan melihat dampaknya secara langsung. Aplikasi berjalan secara lokal di komputer: antarmuka utama dibuka di browser, sedangkan pemrosesan audio dilakukan oleh Python.

## Fitur

- Empat jenis filter:
  - **LPF (Low-Pass)** melewatkan frekuensi rendah.
  - **HPF (High-Pass)** melewatkan frekuensi tinggi.
  - **BPF (Band-Pass)** melewatkan rentang frekuensi tertentu.
  - **BSF (Band-Stop)** meredam rentang frekuensi tertentu.
- Pilihan pendekatan filter **Butterworth**, **Chebyshev I/II**, **Elliptic**, **Bessel**, dan **Ideal (brick-wall)**.
- Pengaturan frekuensi cutoff, orde filter, ripple, dan zero-phase.
- Audio demo bawaan atau buka file audio sendiri.
- Bandingkan pemutaran audio asli dan hasil filter.
- Lihat respons frekuensi, waveform, spektrum, spektrogram, serta metrik hasil filter.
- Ekspor audio hasil pemrosesan.

## Kebutuhan

- Python yang dapat digunakan untuk memasang dependensi di `requirements.txt`.
- Browser modern untuk antarmuka web.
- Untuk memuat dan mengekspor audio, format yang tersedia bergantung pada dukungan `soundfile`/`libsndfile` di sistem.

## Instalasi dan menjalankan di Windows

Jalankan perintah berikut dari folder proyek:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Server lokal akan berjalan dan browser akan terbuka otomatis. Alamatnya ditampilkan di terminal, biasanya `http://127.0.0.1:8765/`. Biarkan terminal tetap terbuka selama aplikasi digunakan. Tekan `Ctrl+C` di terminal untuk menghentikan server.

Jika PowerShell tidak mengizinkan aktivasi environment, jalankan Python di dalamnya secara langsung:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

## Menjalankan di macOS atau Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## Opsi

Buka file audio saat aplikasi mulai:

```powershell
python main.py --file "C:\path\ke\audio.wav"
```

Pilih port lokal tertentu:

```powershell
python main.py --port 9000
```

Jalankan server tanpa membuka tab browser otomatis:

```powershell
python main.py --no-browser
```

Versi desktop Tkinter lama tersedia secara opsional:

```powershell
python main.py --legacy-tk
```

Mode Tkinter memerlukan komponen Tcl/Tk yang disertakan dalam instalasi Python.

## Menjalankan tes

```powershell
python -m unittest discover -s tests -v
```
