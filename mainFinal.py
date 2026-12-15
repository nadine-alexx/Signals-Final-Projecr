import scipy as sp
import scipy.io.wavfile as wavfile
import scipy.fft as ftform
import numpy as np
import matplotlib.pyplot as plt
import math;
import shorttimetransforms as stft;
import phasevocoder as pv;

def compute_hannwindow(size):
    out = np.zeros((1000, 1))
    for n in range(0, len(out)):
        out[n, 0] = (math.cos( ((2*math.pi)/size) * (n - (size/2)) ) + 1)/2 ;
    return out
        
hann = compute_hannwindow(1000);


samprate, data = wavfile.read("tetosamps/ka.wav");
data = np.array(data)/(2**15);
print("Loaded wavfile.")


mag, ang = stft.take(data, 1000, hann);

# CHANGE THIS VARIABLE HERE. THIS IS THE VARIABLE WHICH CONTROLS PITCH OUTPUT.
pitchshift = 2;

nmag, nang = pv.execute(mag, ang, 44100, pitchshift);

output = stft.invert(nmag, nang);

wavfile.write("output.wav", round(44100*pitchshift), output);


import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, lfilter, resample_poly

# Constants
FS = 16000  # the filter bank is designed for 16 kHz; all audio is resampled to this
N = 128     # taps / frequency bins of the FIR filters
BANDS = np.array([[250, 375], [375, 1250], [1250, 2500],
                  [2500, 4000], [4000, 6000], [6000, 8000]])
BAND_LABELS = ["250-375", "375-1250", "1250-2500", "2500-4000", "4000-6000", "6000-8000"]

# Comb filter settings (from the original comb-filter script)
FF_DELAY, FF_GAIN = 0.1, 0.75
FB_COMBS = [(0.10, 0.75), (0.09, 0.80), (0.12, 0.77), (0.11, 0.73)]  # (delay s, gain)

DEFAULT_GAINS = [1, 2, 1, 1, 1, 1]
DEFAULT_DRIVE = 5.0
DEFAULT_RATE = 5.0
DEFAULT_DEPTH = 0.002
DEFAULT_DECAY = 0.85
DEFAULT_TREM_RATE = 5.0
DEFAULT_TREM_DEPTH = 0.5


# Audio I/O
def load_wav(path):
    """Read a wav file, convert to mono float in [-1, 1], resample to 16 kHz."""
    fs_in, data = wavfile.read(path)

    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:  # 8-bit wavs are unsigned
            data = (data.astype(np.float64) - 128) / 128
        else:
            data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)

    if data.ndim > 1:  # stereo / multichannel -> mono
        data = data.mean(axis=1)

    if fs_in != FS:
        g = gcd(int(fs_in), FS)
        data = resample_poly(data, FS // g, int(fs_in) // g)

    return data


def save_wav(path, y, rate=FS):
    """Write y as a float32 wav, scaling down only if it would clip."""
    peak = np.abs(y).max()
    if peak > 1:
        y = y * (0.99 / peak)
    wavfile.write(str(path), rate, y.astype(np.float32))

# FIR bandpass filter 
def build_filters(fs=FS, n=N, bands=BANDS):
    """Build one FIR bandpass filter per band."""
    freqs = np.arange(n) * fs / n
    f_bin = fs / n
    filters = []
    for bw in bands:
        idxs = bw / f_bin
        window_len = int(3 + np.round(idxs[1]) - np.round(idxs[0]))
        window = np.hanning(window_len)
        window /= np.sum(window)
        filter_window = np.zeros(n + 1)
        start_idx = np.abs(bw[0] - freqs).argmin() - 1
        filter_window[start_idx:start_idx + len(window)] += window
        filter_window[-start_idx - len(window):-start_idx] += window[::-1]
        filter_window = filter_window[:n]
        td_filter = np.fft.fftshift(np.fft.ifft(filter_window))
        td_filter /= np.sum(np.abs(td_filter)) * 0.5
        filters.append(td_filter)
    return np.asarray(filters)


_FILTERS = build_filters()

#multiplies bandpass filter coefficients by gain vector
#applies filters to output.wav using convolution
def apply_filter_bank(waveform, gain, filters=_FILTERS, n=N):
    """Sum the bands with per-band gains and convolve (group delay removed)."""
    kernel = (np.asarray(gain)[:, None] * filters).sum(0).real
    full = fftconvolve(waveform, kernel)
    return full[n // 2: n // 2 + len(waveform)]


# Comb filters
def ffcf(x, N, g):
    # converts x to numpy array of type float
    x = np.asarray(x, dtype=float)
    # creates numpy array with same type and dimensions as x
    y = np.zeros_like(x)
    for n in range(len(x)):
        if n - N >= 0:
            delayed = x[n - N]
        else:  # accounts for initial rest
            delayed = 0.0
        y[n] = x[n] + g * delayed
    return y


def fbcf(x, N, g):
    # converts x to numpy array of type float
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    for n in range(len(x)):
        if n - N >= 0:
            delayed = y[n - N]
        else:  # accounts for initial rest
            delayed = 0.0
        y[n] = x[n] + g * delayed
    return y


# Distortion and vibrato
def distort(audio, drive=5.0):
    """Soft-clipping distortion. Higher drive means more distortion."""
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    return np.tanh(drive * audio) / np.tanh(drive) * 0.9


def vibrato(audio, rate=5.0, depth=0.002, fs=FS):
    """Vibrato: rate in Hz, depth = delay swing in seconds."""
    n = np.arange(len(audio))
    delay = depth * fs * (1 + np.sin(2 * np.pi * rate * n / fs))
    position = np.clip(n - delay, 0, len(audio) - 1)
    return np.interp(position, n, audio)


# Reverb and tremolo
def reverb_filter(audio, decay=0.85):
    audio = np.asarray(audio, dtype=float)
    comb_delay_seconds = (0.0297, 0.0371, 0.0411, 0.0437)
    comb_delay_samples = [int(seconds * FS) for seconds in comb_delay_seconds]
    comb_outputs = [fbcf(audio, delay, decay) for delay in comb_delay_samples]
    output = np.mean(comb_outputs, axis=0)
    mix = 0.5
    return (1 - mix) * audio + mix * output


def tremolo_filter(audio, rate=5.0, depth=0.5):
    audio = np.asarray(audio, dtype=float)
    n = np.arange(len(audio))
    modulation = (1 + depth * np.sin(2 * np.pi * rate * n / FS)) / (1 + depth)
    return audio * modulation


# Full pipeline
def run_pipeline(x, gains, drive, rate, depth,
                 decay=DEFAULT_DECAY, trem_rate=DEFAULT_TREM_RATE,
                 trem_depth=DEFAULT_TREM_DEPTH):
    """Return an ordered list of (stage name, signal)."""
    stages = [("Original", x)]
    y = apply_filter_bank(x, gains)
    stages.append(("After FIR filter bank", y))
    y = ffcf(y, int(FF_DELAY * FS), FF_GAIN)
    stages.append(("After feedforward comb", y))
    outs = [fbcf(y, int(d * FS), g) for d, g in FB_COMBS]  # fixed: fbcf needs (x, N, g)
    y = np.mean(outs, axis=0)
    stages.append(("After feedback comb bank", y))
    y = distort(y, drive)
    stages.append((f"After distortion (drive {drive:.1f})", y))
    y = vibrato(y, rate, depth)
    stages.append((f"After vibrato ({rate:.1f} Hz, {depth * 1000:.1f} ms)", y))
    y = reverb_filter(y, decay)
    stages.append((f"After reverb (decay {decay:.2f})", y))
    y = tremolo_filter(y, trem_rate, trem_depth)
    stages.append((f"After tremolo ({trem_rate:.1f} Hz, depth {trem_depth:.2f})", y))
    return stages


FILE_NAMES = ["original.wav", "bandpass.wav", "ffcf.wav", "fbcf.wav",
              "distorted.wav", "vibrato.wav", "reverb.wav", "tremolo.wav"]

# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    class App:
        def __init__(self, root, initial_path):
            self.root = root
            root.title("Audio Studio")
            root.geometry("1350x980")
            self.x = None
            self.stages = []
            self._job = None

            # ---- left control panel ----
            panel = ttk.Frame(root, padding=10)
            panel.pack(side="left", fill="y")

            ttk.Label(panel, text="Input file", font=("", 11, "bold")).pack(anchor="w")
            self.path_var = tk.StringVar(value=initial_path)
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=(2, 10))
            ttk.Entry(row, textvariable=self.path_var, width=28).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse…", command=self.browse).pack(side="left", padx=(4, 0))
            ttk.Button(panel, text="Load", command=self.load).pack(fill="x")

            # band gains
            ttk.Label(panel, text="Filter bank gains (Hz)", font=("", 11, "bold")).pack(anchor="w", pady=(14, 2))
            self.gain_vars = []
            for lbl, g in zip(BAND_LABELS, DEFAULT_GAINS):
                self.gain_vars.append(self.make_slider(panel, lbl, g, 0, 4, "{:.2f}"))

            # effects
            ttk.Label(panel, text="Effects", font=("", 11, "bold")).pack(anchor="w", pady=(14, 2))
            self.drive_var = self.make_slider(panel, "Distortion drive", DEFAULT_DRIVE, 0.1, 100, "{:.1f}")
            self.rate_var = self.make_slider(panel, "Vibrato rate (Hz)", DEFAULT_RATE, 0.1, 20, "{:.1f}")
            self.depth_var = self.make_slider(panel, "Vibrato depth (ms)", DEFAULT_DEPTH * 1000, 0, 10, "{:.2f}")
            self.decay_var = self.make_slider(panel, "Reverb decay", DEFAULT_DECAY, 0.0, 0.95, "{:.2f}")
            self.trem_rate_var = self.make_slider(panel, "Tremolo rate (Hz)", DEFAULT_TREM_RATE, 0.1, 20, "{:.1f}")
            self.trem_depth_var = self.make_slider(panel, "Tremolo depth", DEFAULT_TREM_DEPTH, 0, 1, "{:.2f}")

            # plot window
            ttk.Label(panel, text="Plot window (ms)", font=("", 11, "bold")).pack(anchor="w", pady=(14, 2))
            wrow = ttk.Frame(panel)
            wrow.pack(fill="x")
            self.start_var = tk.StringVar(value="0")
            self.dur_var = tk.StringVar(value="1000")
            ttk.Label(wrow, text="Start").pack(side="left")
            ttk.Entry(wrow, textvariable=self.start_var, width=7).pack(side="left", padx=4)
            ttk.Label(wrow, text="Length").pack(side="left")
            ttk.Entry(wrow, textvariable=self.dur_var, width=7).pack(side="left", padx=4)
            ttk.Button(panel, text="Update plots", command=self.update_now).pack(fill="x", pady=(8, 0))

            ttk.Button(panel, text="Reset controls", command=self.reset).pack(fill="x", pady=(14, 0))
            ttk.Button(panel, text="Save all stages as .wav…", command=self.save_all).pack(fill="x", pady=(4, 0))

            self.status = tk.StringVar(value="No file loaded")
            ttk.Label(panel, textvariable=self.status, wraplength=260, foreground="gray30").pack(anchor="w", pady=10)

            # ---- plot area ----
            plot_frame = ttk.Frame(root)
            plot_frame.pack(side="right", fill="both", expand=True)
            self.fig = Figure(figsize=(9, 8), dpi=100, constrained_layout=True)
            self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
            NavigationToolbar2Tk(self.canvas, plot_frame).update()
            self.canvas.get_tk_widget().pack(fill="both", expand=True)

            if Path(initial_path).is_file():
                self.load()

        # ---- widgets ----
        def make_slider(self, parent, label, value, lo, hi, fmt):
            var = tk.DoubleVar(value=value)
            frame = ttk.Frame(parent)
            frame.pack(fill="x", pady=1)
            ttk.Label(frame, text=label, width=17).pack(side="left")
            val_lbl = ttk.Label(frame, text=fmt.format(value), width=6)
            val_lbl.pack(side="right")
            ttk.Scale(frame, from_=lo, to=hi, variable=var, orient="horizontal", length=140,
                      command=lambda _v: (val_lbl.config(text=fmt.format(var.get())),
                                          self.schedule())).pack(side="right")
            var._label, var._fmt = val_lbl, fmt
            return var

        def set_slider(self, var, value):
            var.set(value)
            var._label.config(text=var._fmt.format(value))

        # ---- actions ----
        def browse(self):
            p = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
            if p:
                self.path_var.set(p)
                self.load()

        def load(self):
            try:
                self.x = load_wav(self.path_var.get())
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Could not load file", str(e))
                return
            self.status.set(f"Loaded {Path(self.path_var.get()).name}: "
                            f"{len(self.x) / FS:.2f} s (resampled to {FS} Hz mono)")
            self.update_now()

        def reset(self):
            for v, g in zip(self.gain_vars, DEFAULT_GAINS):
                self.set_slider(v, g)
            self.set_slider(self.drive_var, DEFAULT_DRIVE)
            self.set_slider(self.rate_var, DEFAULT_RATE)
            self.set_slider(self.depth_var, DEFAULT_DEPTH * 1000)
            self.set_slider(self.decay_var, DEFAULT_DECAY)
            self.set_slider(self.trem_rate_var, DEFAULT_TREM_RATE)
            self.set_slider(self.trem_depth_var, DEFAULT_TREM_DEPTH)
            self.update_now()

        def schedule(self):
            """Debounce slider drags so we recompute only when the user pauses."""
            if self._job:
                self.root.after_cancel(self._job)
            self._job = self.root.after(250, self.update_now)

        def update_now(self):
            self._job = None
            if self.x is None:
                return
            gains = [v.get() for v in self.gain_vars]
            self.stages = run_pipeline(self.x, gains, self.drive_var.get(),
                                       self.rate_var.get(), self.depth_var.get() / 1000,
                                       self.decay_var.get(), self.trem_rate_var.get(),
                                       self.trem_depth_var.get())
            self.draw()

        def draw(self):
            try:
                start_ms = float(self.start_var.get())
                dur_ms = float(self.dur_var.get())
                if dur_ms <= 0:
                    raise ValueError
            except ValueError:
                start_ms, dur_ms = 0.0, 1000.0

            n = len(self.x)
            i0 = int(start_ms * FS / 1000)
            if i0 >= n:
                i0 = 0
            i1 = min(i0 + int(dur_ms * FS / 1000), n)
            t = np.arange(i0, i1) / FS
            marker = "." if (i1 - i0) <= 400 else None

            self.fig.clear()
            axes = self.fig.subplots(len(self.stages), 1, sharex=True, sharey=True)
            ymax = max(np.abs(s[i0:i1]).max() for _, s in self.stages) * 1.1 or 1.0
            colors = [f"C{i}" for i in range(len(self.stages))]
            for ax, (name, sig), c in zip(axes, self.stages, colors):
                ax.plot(t, sig[i0:i1], marker=marker, linewidth=0.9, color=c)
                ax.set_title(name, fontsize=10, loc="left")
                ax.set_ylim(-ymax, ymax)
                ax.set_ylabel("Amp")
                ax.grid(True, alpha=0.4)
            axes[-1].set_xlabel("Time (s)")
            self.canvas.draw_idle()

        def save_all(self):
            if not self.stages:
                messagebox.showinfo("Nothing to save", "Load a wav file first.")
                return
            folder = filedialog.askdirectory(title="Choose output folder")
            if not folder:
                return
            for fname, (_, sig) in zip(FILE_NAMES, self.stages):
                save_wav(Path(folder) / fname, sig)
            self.status.set(f"Saved {len(self.stages)} files to {folder}")

    default = "output.wav"  # written by the phase vocoder section above
    root = tk.Tk()
    App(root, default)
    root.mainloop()


if __name__ == "__main__":
    main()
