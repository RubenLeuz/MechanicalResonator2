#!/usr/bin/env python3
"""Generate all lab-report figures for Mechanical Resonator 2."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

# ── Paths ──────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "MechRes2")
PLOTS  = os.path.join(BASE, "plots")
SINGLE = os.path.join(PLOTS, "single_plots")
os.makedirs(PLOTS,  exist_ok=True)
os.makedirs(SINGLE, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "lines.linewidth": 1.0,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
})

# ── I/O helpers ────────────────────────────────────────────────────────────

def load(path):
    return np.loadtxt(path, delimiter=",", comments="%")

def saveto(folder, name):
    plt.savefig(os.path.join(folder, name), bbox_inches="tight")
    plt.close()
    print(f"  {name}")

def save_single(draw_fn, name, figsize=(7, 4.5)):
    """Render one panel function into its own figure and save to SINGLE."""
    fig, ax = plt.subplots(figsize=figsize)
    draw_fn(ax)
    plt.tight_layout()
    saveto(SINGLE, name)

# ── Physics models ─────────────────────────────────────────────────────────

def lorentz_asd(f, f0, gamma_hz, S_F, S_det):
    """ASD model: sqrt(S_det + S_F / |(ω₀²−ω²)²+ω²Γ²|^½). gamma_hz in Hz."""
    w  = 2.0 * np.pi * f
    w0 = 2.0 * np.pi * f0
    G  = 2.0 * np.pi * gamma_hz
    return np.sqrt(np.clip(S_det + S_F / np.sqrt((w0**2-w**2)**2 + w**2*G**2), 0, None))

def lorentz_mag(f, f0, gamma_hz, A):
    """Linear-scale Lorentzian magnitude for FRA fitting."""
    w  = 2.0 * np.pi * f
    w0 = 2.0 * np.pi * f0
    G  = 2.0 * np.pi * gamma_hz
    return A / np.sqrt((w0**2-w**2)**2 + w**2*G**2)

# ══════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════
print("Loading data …")

sine_os  = load(f"{DATA}/1 Sine wired loop OS/"
                "MokuOscilloscopeSlot1Data_20260420_090156_HighRes.csv")
noise_os = load(f"{DATA}/2 noise wired loop OS/"
                "MokuOscilloscopeSlot1Data_20260420_091551_HighRes.csv")
det_os   = load(f"{DATA}/3 noise unwired OS/"
                "MokuOscilloscopeData_20260420_092528_HighRes.csv")

sine_sa  = load(f"{DATA}/1 Sine wired Loop SA/"
                "MokuSpectrumAnalyzerSlot1Data_20260420_091008_Traces.csv")
noise_sa = load(f"{DATA}/2 noise wired loop SA/"
                "MokuSpectrumAnalyzerSlot1Data_20260420_091950_Traces.csv")
det_sa   = load(f"{DATA}/3 noise unwired SA/"
                "MokuSpectrumAnalyzerData_20260420_092640_Traces.csv")

fra1 = load(f"{DATA}/4 FRA sweeps/1/"
            "MokuFrequencyResponseAnalyzerData_20260420_093135_Traces.csv")
fra2 = load(f"{DATA}/4 FRA sweeps/2/"
            "MokuFrequencyResponseAnalyzerData_20260420_093430_Traces.csv")
fra3 = load(f"{DATA}/4 FRA sweeps/3/"
            "MokuFrequencyResponseAnalyzerData_20260420_093846_Traces.csv")
for arr in (fra1, fra2, fra3):
    arr[:] = arr[np.argsort(arr[:, 0])]

osc_sa = load(f"{DATA}/5 Noise driven oscillator SA/"
              "MokuSpectrumAnalyzerSlot1Data_20260420_095829_Traces.csv")

sq_info = {
     80: ("80 Hz",   "MokuSpectrumAnalyzerSlot1Data_20260420_101311_Traces.csv"),
    200: ("200 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_101431_Traces.csv"),
    279: ("279 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_102147_Traces.csv"),
    350: ("350 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_101518_Traces.csv"),
    418: ("418 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_101611_Traces.csv"),
    600: ("600 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_101726_Traces.csv"),
    835: ("835 Hz",  "MokuSpectrumAnalyzerSlot1Data_20260420_101835_Traces.csv"),
   1000: ("1000 Hz", "MokuSpectrumAnalyzerSlot1Data_20260420_102024_Traces.csv"),
}
sq_data = {}
for freq, (folder, fname) in sq_info.items():
    d = load(f"{DATA}/7 square fct/{folder}/{fname}")
    sq_data[freq] = d[d[:, 0] > 0]

# Strip negative-frequency artefacts
noise_sa = noise_sa[noise_sa[:, 0] > 0]
det_sa   = det_sa[det_sa[:, 0]   > 0]
osc_sa   = osc_sa[osc_sa[:, 0]   > 0]

print("Done.\n")

# ══════════════════════════════════════════════════════════════════════════
# Fits
# ══════════════════════════════════════════════════════════════════════════
print("Fitting …")

# ── FRA sweep 3 ────────────────────────────────────────────────────────────
f3    = fra3[:, 0]
H3    = 10 ** (fra3[:, 1] / 20)
ph3   = np.degrees(np.unwrap(np.radians(fra3[:, 2])))
sg    = 101
H3_sm  = savgol_filter(H3,  sg, 3)
ph3_sm = savgol_filter(ph3, sg, 3)

A_init = H3_sm.max() * 835.68 * 1.35 * (2*np.pi)**2
try:
    popt_f, pcov_f = curve_fit(lorentz_mag, f3, H3_sm,
                                p0=[835.68, 1.35, A_init],
                                bounds=([825, 0.05, 0], [845, 20, np.inf]),
                                maxfev=20000)
    f0_f, gam_f, A_f = popt_f
    perr_f = np.sqrt(np.diag(pcov_f))
    Q_f    = f0_f / gam_f
    print(f"  FRA  f0={f0_f:.3f}±{perr_f[0]:.3f} Hz  "
          f"Γ={gam_f:.4f}±{perr_f[1]:.4f} Hz  Q={Q_f:.0f}")
except Exception as e:
    print(f"  FRA fit failed: {e}")
    f0_f, gam_f, A_f, Q_f = 835.68, 1.35, A_init, 619

# ── Noise-driven ASD ───────────────────────────────────────────────────────
f_osc   = osc_sa[:, 0]
asd_osc = osc_sa[:, 1]
mask_fit = (f_osc > 100) & ~((f_osc > 46) & (f_osc < 54))
S_det0  = float(np.median(asd_osc[f_osc > 950])**2)
peak_sq = float(np.max(asd_osc[(f_osc > 820) & (f_osc < 850)])**2)
w0i     = 2*np.pi*835.68
Gi      = 2*np.pi*1.35
S_F0    = max((peak_sq - S_det0) * w0i * Gi, 1e-10)

try:
    popt_o, pcov_o = curve_fit(
        lorentz_asd, f_osc[mask_fit], asd_osc[mask_fit],
        p0=[835.68, 1.35, S_F0, S_det0],
        bounds=([810, 0.1, 0, 0], [860, 30, np.inf, np.inf]),
        maxfev=30000)
    f0_o, gam_o, SF_o, Sdet_o = popt_o
    perr_o = np.sqrt(np.diag(pcov_o))
    Q_o    = f0_o / gam_o
    bg_val = float(np.sqrt(Sdet_o))
    print(f"  ASD  f0={f0_o:.3f}±{perr_o[0]:.3f} Hz  "
          f"Γ={gam_o:.4f}±{perr_o[1]:.4f} Hz  Q={Q_o:.0f}  "
          f"√Sdet={bg_val*1e3:.2f} mVpp/√Hz")
except Exception as e:
    print(f"  ASD fit failed: {e}")
    f0_o, gam_o, SF_o, Sdet_o, Q_o = 835.68, 1.35, S_F0, S_det0, 619
    bg_val = float(np.sqrt(Sdet_o))

print()

# ══════════════════════════════════════════════════════════════════════════
# Panel drawing functions
# Each function fully sets up one axis (labels, title, data, legend).
# ══════════════════════════════════════════════════════════════════════════

# ── Time domain ────────────────────────────────────────────────────────────

def panel_sine_time(ax):
    t = sine_os[:, 0] * 1e3
    v = sine_os[:, 1]
    m = (t >= -3) & (t <= 3)
    ax.plot(t[m], v[m], color="C0", lw=0.9)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Sine Wave – Time Domain")

def panel_noise_time(ax):
    t = noise_os[:, 0] * 1e3
    v = noise_os[:, 1]
    m = (t >= -25) & (t <= 25)
    ax.plot(t[m], v[m], color="C1", lw=0.7)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("White Noise – Time Domain")

def panel_det_time(ax):
    t = det_os[:, 0] * 1e6
    ax.plot(t, det_os[:, 1] * 1e3, color="C2", lw=0.8)
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("Voltage (mV)")
    ax.set_title("Detection Noise – Time Domain")

# ── Frequency domain ───────────────────────────────────────────────────────

def panel_sine_sa(ax):
    ax.semilogy(sine_sa[:, 0], sine_sa[:, 1], color="C0", lw=1.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (Vpp)")
    ax.set_title("Sine Wave – Spectrum")

def panel_noise_sa(ax):
    m = noise_sa[:, 0] < 5000
    ax.plot(noise_sa[m, 0] / 1e3, noise_sa[m, 1] * 1e3, color="C1", lw=0.7)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel(r"ASD (mVpp/$\sqrt{\mathrm{Hz}}$)")
    ax.set_title("White Noise – ASD (0–5 kHz)")

def panel_det_sa(ax):
    m = det_sa[:, 0] < 5e6
    ax.plot(det_sa[m, 0] / 1e6, det_sa[m, 1], color="C2", lw=0.8)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("PSD (dBm/Hz)")
    ax.set_title("Detection Noise – Spectrum")

# ── FRA sweeps ─────────────────────────────────────────────────────────────

def _fra_mag(ax, fra, title):
    ax.scatter(fra[:, 0], fra[:, 1], s=1, color="C0", alpha=0.5, rasterized=True)
    ax.set_ylabel("Magnitude (dB)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title)

def _fra_phase(ax, fra, title):
    ph = np.degrees(np.unwrap(np.radians(fra[:, 2])))
    ax.scatter(fra[:, 0], ph, s=1, color="C3", alpha=0.5, rasterized=True)
    ax.set_ylabel("Phase (deg)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title)

def panel_fra1_mag(ax):   _fra_mag(ax,   fra1, "FRA Sweep 1 – Magnitude (500–1500 Hz)")
def panel_fra1_phase(ax): _fra_phase(ax, fra1, "FRA Sweep 1 – Phase (500–1500 Hz)")
def panel_fra2_mag(ax):   _fra_mag(ax,   fra2, "FRA Sweep 2 – Magnitude (800–900 Hz)")
def panel_fra2_phase(ax): _fra_phase(ax, fra2, "FRA Sweep 2 – Phase (800–900 Hz)")
def panel_fra3_mag(ax):   _fra_mag(ax,   fra3, "FRA Sweep 3 – Magnitude (830–840 Hz)")
def panel_fra3_phase(ax): _fra_phase(ax, fra3, "FRA Sweep 3 – Phase (830–840 Hz)")

# ── FRA fine fit ───────────────────────────────────────────────────────────

def panel_fra_fit_mag(ax):
    f_dense  = np.linspace(f3.min(), f3.max(), 8000)
    H_fit_dB = 20 * np.log10(lorentz_mag(f_dense, f0_f, gam_f, A_f))
    ax.scatter(f3, fra3[:, 1], s=1, color="gray", alpha=0.25,
               rasterized=True, label="Raw")
    ax.plot(f3, 20*np.log10(H3_sm), color="C0", lw=1.2, label="Smoothed")
    ax.plot(f_dense, H_fit_dB, color="C3", lw=2.0,
            label=rf"Fit  $f_0$={f0_f:.2f} Hz, $\Gamma$={gam_f:.3f} Hz, Q={Q_f:.0f}")
    ax.axvline(f0_f, color="C3", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel("Magnitude (dB)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("FRA Fine Sweep – Magnitude with Fit")

def panel_fra_fit_phase(ax):
    ax.scatter(f3, ph3, s=1, color="gray", alpha=0.25,
               rasterized=True, label="Raw")
    ax.plot(f3, ph3_sm, color="C1", lw=1.2, label="Smoothed")
    ax.axvline(f0_f, color="C3", lw=0.8, ls="--", alpha=0.5,
               label=rf"$f_0$={f0_f:.2f} Hz")
    ax.set_ylabel("Phase (deg)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("FRA Fine Sweep – Phase")

# ── Noise-driven ASD ───────────────────────────────────────────────────────

def panel_noise_asd(ax):
    f_plt    = np.linspace(1, 1000, 8000)
    asd_plt  = lorentz_asd(f_plt, f0_o, gam_o, SF_o, Sdet_o)
    ax.semilogy(f_osc, asd_osc * 1e3, color="C0", lw=0.8, alpha=0.8,
                label="Measured ASD")
    ax.semilogy(f_plt, asd_plt * 1e3, color="C3", lw=2.0,
                label=rf"Fit  $f_0$={f0_o:.1f} Hz, Q={Q_o:.0f}")
    ax.axhline(bg_val * 1e3, color="C2", lw=1.5, ls="--",
               label=rf"$\sqrt{{S_\mathrm{{det}}}}$ = {bg_val*1e3:.2f} mVpp/$\sqrt{{\mathrm{{Hz}}}}$")
    ax.axvline(50, color="C4", lw=1.0, ls=":", alpha=0.9,
               label="50 Hz power-line artefact")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"ASD (mVpp/$\sqrt{\mathrm{Hz}}$)")
    ax.set_xlim(0, 1000)
    ax.legend(fontsize=9)
    ax.set_title("Noise-Driven Cantilever – ASD")

# ── Resonance zoom ─────────────────────────────────────────────────────────

def panel_resonance_zoom(ax):
    m_z      = (f_osc > 780) & (f_osc < 900)
    f_zoom   = np.linspace(780, 900, 5000)
    asd_zoom = lorentz_asd(f_zoom, f0_o, gam_o, SF_o, Sdet_o)
    ax.plot(f_osc[m_z], asd_osc[m_z] * 1e3, "o", ms=3, color="C0",
            alpha=0.7, label="Measured ASD")
    ax.plot(f_zoom, asd_zoom * 1e3, color="C3", lw=2.0,
            label=rf"Fit  $f_0$={f0_o:.1f} Hz, Q={Q_o:.0f}")
    ax.axhline(bg_val * 1e3, color="C2", lw=1.5, ls="--",
               label=rf"$\sqrt{{S_\mathrm{{det}}}}$")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"ASD (mVpp/$\sqrt{\mathrm{Hz}}$)")
    ax.legend(fontsize=9)
    ax.set_title("Resonance Peak – ASD Zoom")

# ── Square-wave panels ─────────────────────────────────────────────────────

def panel_squarewave(ax, fsq, color="C0"):
    d = sq_data[fsq]
    ax.semilogy(d[:, 0], d[:, 1] * 1e3, lw=0.8, color=color)
    ax.axvline(f0_o, color="C3", lw=1.2, ls="--", alpha=0.85,
               label=rf"$f_0$={f0_o:.1f} Hz")
    for n in range(1, 25, 2):
        hf = fsq * n
        if hf > d[:, 0].max():
            break
        ax.axvline(hf, color="steelblue", lw=0.6, ls=":", alpha=0.55)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"ASD (mVpp/$\sqrt{\mathrm{Hz}}$)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(rf"Square Wave – $f_\mathrm{{sq}}$ = {fsq} Hz")

# ══════════════════════════════════════════════════════════════════════════
# Combined figures  (saved to PLOTS/)
# ══════════════════════════════════════════════════════════════════════════
print("Combined figures …")

# ── Fig 1 – Time domain ────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))
panel_sine_time(ax1)
panel_noise_time(ax2)
fig.suptitle("Time-Domain Signals", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "01_time_domain_sine_noise.pdf")

# ── Fig 2 – Frequency domain ───────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))
panel_sine_sa(ax1)
panel_noise_sa(ax2)
fig.suptitle("Frequency-Domain Signals", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "02_frequency_domain_sine_noise.pdf")

# ── Fig 3 – Detection noise ────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
panel_det_time(ax1)
panel_det_sa(ax2)
fig.suptitle("Detection Noise Floor", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "03_detection_noise.pdf")

# ── Fig 4 – FRA overview ───────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 8))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.38)
panels_fra = [
    (panel_fra1_mag, panel_fra1_phase),
    (panel_fra2_mag, panel_fra2_phase),
    (panel_fra3_mag, panel_fra3_phase),
]
for col, (pmag, pph) in enumerate(panels_fra):
    pmag(fig.add_subplot(gs[0, col]))
    pph( fig.add_subplot(gs[1, col]))
fig.suptitle("FRA Sweeps", fontweight="bold", y=1.01)
saveto(PLOTS, "04_fra_sweeps_overview.pdf")

# ── Fig 5 – FRA fine fit ───────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
panel_fra_fit_mag(ax1)
panel_fra_fit_phase(ax2)
fig.suptitle("FRA Fine Sweep – Lorentzian Fit", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "05_fra_fine_lorentzian_fit.pdf")

# ── Fig 6 – Noise-driven ASD ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
panel_noise_asd(ax)
fig.suptitle("Noise-Driven Cantilever ASD", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "06_noise_driven_asd_fit.pdf")

# ── Fig 7 – Square-wave spectra ────────────────────────────────────────────
freqs_sorted = sorted(sq_data.keys())
cmap = plt.cm.plasma(np.linspace(0.1, 0.9, len(freqs_sorted)))
fig, axes = plt.subplots(4, 2, figsize=(13, 14))
for ax, fsq, color in zip(axes.flatten(), freqs_sorted, cmap):
    panel_squarewave(ax, fsq, color)
fig.suptitle(
    "Square-Wave Driving Spectra\n"
    r"(red dashed: $f_0$ · blue dotted: odd harmonics)",
    fontweight="bold",
)
plt.tight_layout()
saveto(PLOTS, "07_square_wave_spectra.pdf")

# ── Fig 8 – Resonance zoom ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
panel_resonance_zoom(ax)
fig.suptitle("Resonance Peak", fontweight="bold")
plt.tight_layout()
saveto(PLOTS, "08_resonance_peak_zoom.pdf")

# ══════════════════════════════════════════════════════════════════════════
# Single plots  (saved to SINGLE/)
# ══════════════════════════════════════════════════════════════════════════
print("\nSingle plots …")

save_single(panel_sine_time,       "01a_sine_time.pdf")
save_single(panel_noise_time,      "01b_noise_time.pdf")
save_single(panel_sine_sa,         "02a_sine_spectrum.pdf")
save_single(panel_noise_sa,        "02b_noise_asd.pdf")
save_single(panel_det_time,        "03a_detection_noise_time.pdf")
save_single(panel_det_sa,          "03b_detection_noise_spectrum.pdf")
save_single(panel_fra1_mag,        "04a_fra_sweep1_magnitude.pdf")
save_single(panel_fra1_phase,      "04b_fra_sweep1_phase.pdf")
save_single(panel_fra2_mag,        "04c_fra_sweep2_magnitude.pdf")
save_single(panel_fra2_phase,      "04d_fra_sweep2_phase.pdf")
save_single(panel_fra3_mag,        "04e_fra_sweep3_magnitude.pdf")
save_single(panel_fra3_phase,      "04f_fra_sweep3_phase.pdf")
save_single(panel_fra_fit_mag,     "05a_fra_fit_magnitude.pdf",  figsize=(8, 5))
save_single(panel_fra_fit_phase,   "05b_fra_fit_phase.pdf",      figsize=(8, 5))
save_single(panel_noise_asd,       "06_noise_driven_asd.pdf",    figsize=(10, 6))
save_single(panel_resonance_zoom,  "08_resonance_zoom.pdf",      figsize=(8, 5))

cmap_sq = plt.cm.plasma(np.linspace(0.1, 0.9, len(freqs_sorted)))
for fsq, color in zip(freqs_sorted, cmap_sq):
    save_single(lambda ax, f=fsq, c=color: panel_squarewave(ax, f, c),
                f"07_square_wave_{fsq:04d}hz.pdf")

# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*50}")
print("Fit results:")
print(f"  FRA : f0={f0_f:.3f} Hz  Γ={gam_f:.4f} Hz  Q={Q_f:.0f}")
print(f"  ASD : f0={f0_o:.3f} Hz  Γ={gam_o:.4f} Hz  Q={Q_o:.0f}")
print(f"  √Sdet = {bg_val*1e3:.3f} mVpp/√Hz")
print(f"{'─'*50}")
print(f"\nCombined figures → {PLOTS}/")
print(f"Single panels    → {SINGLE}/\n")
