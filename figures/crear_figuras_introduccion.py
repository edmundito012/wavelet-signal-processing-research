import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import pywt

OUT = os.environ.get("WAVELET_FIGURE_DIR", "results/generated/figures")
os.makedirs(OUT, exist_ok=True)

def save(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {path}")

# =========================================================
# 1) Señal estacionaria vs no estacionaria
# =========================================================

fs = 1000
t = np.linspace(0, 2, 2 * fs, endpoint=False)

senal_estacionaria = np.sin(2 * np.pi * 10 * t)

senal_no_estacionaria = np.sin(2 * np.pi * 10 * t)
senal_no_estacionaria += np.exp(-200 * (t - 1.1) ** 2) * np.sin(2 * np.pi * 80 * t)

plt.figure(figsize=(10, 5))

plt.subplot(2, 1, 1)
plt.plot(t, senal_estacionaria)
plt.title("Señal estacionaria")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(t, senal_no_estacionaria)
plt.title("Señal no estacionaria con evento transitorio")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

save("intro_estacionaria_vs_no_estacionaria.png")


# =========================================================
# 2) Fourier vs Wavelet sobre señal con transitorio
# =========================================================

x = senal_no_estacionaria

freq = np.fft.rfftfreq(len(x), d=1/fs)
fft_mag = np.abs(np.fft.rfft(x))

scales = np.arange(1, 128)
coef, freqs = pywt.cwt(x, scales, "morl", sampling_period=1/fs)

plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(t, x)
plt.title("Señal no estacionaria")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(3, 1, 2)
plt.plot(freq, fft_mag)
plt.xlim(0, 120)
plt.title("Transformada de Fourier: información frecuencial global")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Magnitud")
plt.grid(True)

plt.subplot(3, 1, 3)
plt.imshow(
    np.abs(coef),
    extent=[t[0], t[-1], freqs[-1], freqs[0]],
    aspect="auto",
    origin="lower"
)
plt.ylim(0, 120)
plt.title("Transformada Wavelet Continua: localización tiempo-frecuencia")
plt.xlabel("Tiempo [s]")
plt.ylabel("Frecuencia [Hz]")
plt.colorbar(label="|Coeficientes|")

save("intro_fourier_vs_wavelet_transitorio.png")


# =========================================================
# 3) Esquema visual de aplicaciones
# =========================================================

fig, ax = plt.subplots(figsize=(10, 5))
ax.axis("off")

items = [
    ("ECG", 0.15, 0.70),
    ("Telecomunicaciones", 0.50, 0.70),
    ("Compresión\nde imagen", 0.85, 0.70),
    ("Audio", 0.25, 0.30),
    ("Radar / sonar", 0.50, 0.30),
    ("Visión artificial", 0.75, 0.30),
]

for text, x0, y0 in items:
    ax.add_patch(
        plt.Rectangle((x0 - 0.13, y0 - 0.09), 0.26, 0.18, fill=False, linewidth=1.8)
    )
    ax.text(x0, y0, text, ha="center", va="center", fontsize=12)

ax.text(
    0.5, 0.95,
    "Aplicaciones del análisis Wavelet",
    ha="center",
    va="center",
    fontsize=16,
    fontweight="bold"
)

save("intro_aplicaciones_wavelet.png")
