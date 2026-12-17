import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

OUT = os.environ.get("WAVELET_FIGURE_DIR", "results/generated/figures")
os.makedirs(OUT, exist_ok=True)

def save(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {path}")


# ==========================================================
# 1) espectro_fourier.png
# Señal temporal + espectro frecuencial
# ==========================================================

fs = 1000
t = np.linspace(0, 1, fs, endpoint=False)

x = (
    1.0 * np.sin(2 * np.pi * 8 * t)
    + 0.6 * np.sin(2 * np.pi * 20 * t)
    + 0.3 * np.sin(2 * np.pi * 45 * t)
)

freq = np.fft.rfftfreq(len(x), d=1/fs)
X = np.abs(np.fft.rfft(x))
X = X / np.max(X)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freq, X, linewidth=2)
ax.set_xlim(0, 80)
ax.set_ylim(0, 1.1)
ax.set_xlabel("Frecuencia [Hz]")
ax.set_ylabel("Magnitud normalizada")
ax.set_title("Espectro de Fourier de una señal con varias componentes")
ax.grid(True, alpha=0.4)

for f in [8, 20, 45]:
    ax.axvline(f, linestyle="--", linewidth=1)
    ax.text(f + 1, 0.92, f"{f} Hz", rotation=90, va="top")

save("espectro_fourier.png")


# ==========================================================
# 2) stft_window.png
# Ventana deslizante sobre una señal
# ==========================================================

fs = 1000
t = np.linspace(0, 2, 2 * fs, endpoint=False)

x = np.sin(2 * np.pi * 8 * t)
x += np.exp(-80 * (t - 1.1) ** 2) * np.sin(2 * np.pi * 60 * t)

center = 1.1
sigma = 0.12
window = np.exp(-0.5 * ((t - center) / sigma) ** 2)

fig, ax1 = plt.subplots(figsize=(10, 4))

ax1.plot(t, x, linewidth=1.5, label="Señal")
ax1.fill_between(
    t,
    np.min(x) - 0.2,
    np.max(x) + 0.2,
    where=window > 0.15,
    alpha=0.18,
    label="Ventana temporal"
)

ax1.plot(t, window * np.max(x), linestyle="--", linewidth=2, label="Ventana STFT")
ax1.set_xlabel("Tiempo [s]")
ax1.set_ylabel("Amplitud")
ax1.set_title("Idea de ventana deslizante en la STFT")
ax1.grid(True, alpha=0.4)
ax1.legend(loc="upper right")

save("stft_window.png")


# ==========================================================
# 3) stft_resolution.png
# Compromiso entre resolución temporal y frecuencial
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 5))
ax.axis("off")

# Títulos
ax.text(0.25, 0.92, "Ventana corta", ha="center", fontsize=14, fontweight="bold")
ax.text(0.75, 0.92, "Ventana larga", ha="center", fontsize=14, fontweight="bold")

# Ventana corta: buena temporal, mala frecuencial
for i in range(5):
    rect = plt.Rectangle((0.07 + i * 0.075, 0.55), 0.055, 0.22, fill=False, linewidth=1.8)
    ax.add_patch(rect)

ax.annotate(
    "Buena resolución temporal",
    xy=(0.25, 0.50),
    xytext=(0.25, 0.38),
    ha="center",
    arrowprops=dict(arrowstyle="->")
)

ax.text(0.25, 0.25, "Mala resolución\nfrecuencial", ha="center", fontsize=11)

# Ventana larga: mala temporal, buena frecuencial
for i in range(2):
    rect = plt.Rectangle((0.60 + i * 0.18, 0.55), 0.15, 0.22, fill=False, linewidth=1.8)
    ax.add_patch(rect)

ax.annotate(
    "Buena resolución frecuencial",
    xy=(0.75, 0.50),
    xytext=(0.75, 0.38),
    ha="center",
    arrowprops=dict(arrowstyle="->")
)

ax.text(0.75, 0.25, "Mala resolución\ntemporal", ha="center", fontsize=11)

# Ejes conceptuales
ax.annotate("", xy=(0.48, 0.18), xytext=(0.04, 0.18), arrowprops=dict(arrowstyle="->"))
ax.text(0.26, 0.10, "Tiempo", ha="center")

ax.annotate("", xy=(0.96, 0.18), xytext=(0.52, 0.18), arrowprops=dict(arrowstyle="->"))
ax.text(0.74, 0.10, "Tiempo", ha="center")

ax.text(
    0.5,
    0.02,
    "La STFT usa una ventana fija: elegir su tamaño implica un compromiso entre tiempo y frecuencia.",
    ha="center",
    fontsize=11
)

save("stft_resolution.png")
