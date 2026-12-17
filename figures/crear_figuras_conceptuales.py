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


# 1. Fourier vs Wavelet
t = np.linspace(-2, 2, 1000)
fourier = np.sin(2 * np.pi * 3 * t)
wavelet = np.cos(2 * np.pi * 5 * t) * np.exp(-8 * t**2)

plt.figure(figsize=(9, 4))
plt.plot(t, fourier, label="Base de Fourier: seno global")
plt.plot(t, wavelet, label="Wavelet: oscilación localizada")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud")
plt.title("Comparación conceptual: Fourier vs Wavelet")
plt.grid(True)
plt.legend()
save("fourier_vs_wavelet.png")


# 2. STFT vs Wavelet resolution
fig, ax = plt.subplots(figsize=(9, 4))

# STFT fixed rectangles
for i in range(8):
    ax.add_patch(plt.Rectangle((i, 2.2), 0.9, 0.6, fill=False, linewidth=1.5))
ax.text(0, 3.05, "STFT: ventana fija", fontsize=11)

# Wavelet adaptive rectangles
widths = [0.5, 0.5, 0.7, 0.9, 1.2, 1.5, 1.9]
x = 0
for w in widths:
    ax.add_patch(plt.Rectangle((x, 0.7), w, 0.6, fill=False, linewidth=1.5))
    x += w
ax.text(0, 1.55, "Wavelet: ventana adaptable", fontsize=11)

ax.set_xlim(-0.2, 8.2)
ax.set_ylim(0, 3.5)
ax.set_xlabel("Tiempo")
ax.set_ylabel("Frecuencia / escala")
ax.set_title("Resolución fija en STFT frente a resolución adaptable en Wavelet")
ax.grid(True)
save("stft_vs_wavelet.png")


# 3. Multiresolution
x = np.linspace(0, 1, 1000)
original = np.sin(2*np.pi*5*x) + 0.4*np.sin(2*np.pi*30*x)
approx = np.sin(2*np.pi*5*x)
detail1 = 0.4*np.sin(2*np.pi*30*x)
detail2 = 0.15*np.sin(2*np.pi*70*x)

plt.figure(figsize=(9, 6))
offsets = [3, 2, 1, 0]
labels = ["Señal original", "Aproximación", "Detalle D1", "Detalle D2"]
signals = [original, approx, detail1, detail2]

for s, off, lab in zip(signals, offsets, labels):
    plt.plot(x, s + off, label=lab)

plt.xlabel("Tiempo")
plt.ylabel("Nivel")
plt.title("Idea de análisis multirresolución")
plt.grid(True)
plt.legend(loc="upper right")
save("multirresolucion.png")


# 4. DWT filter bank diagram
fig, ax = plt.subplots(figsize=(9, 4))
ax.axis("off")

ax.text(0.05, 0.5, r"$x[n]$", fontsize=16, va="center")
ax.annotate("", xy=(0.25, 0.7), xytext=(0.13, 0.52), arrowprops=dict(arrowstyle="->"))
ax.annotate("", xy=(0.25, 0.3), xytext=(0.13, 0.48), arrowprops=dict(arrowstyle="->"))

ax.add_patch(plt.Rectangle((0.25, 0.6), 0.18, 0.18, fill=False, linewidth=1.5))
ax.text(0.34, 0.69, r"$H_0$", fontsize=14, ha="center", va="center")
ax.text(0.34, 0.57, "Paso-bajo", fontsize=9, ha="center")

ax.add_patch(plt.Rectangle((0.25, 0.2), 0.18, 0.18, fill=False, linewidth=1.5))
ax.text(0.34, 0.29, r"$H_1$", fontsize=14, ha="center", va="center")
ax.text(0.34, 0.17, "Paso-alto", fontsize=9, ha="center")

ax.annotate("", xy=(0.55, 0.69), xytext=(0.43, 0.69), arrowprops=dict(arrowstyle="->"))
ax.annotate("", xy=(0.55, 0.29), xytext=(0.43, 0.29), arrowprops=dict(arrowstyle="->"))

ax.add_patch(plt.Rectangle((0.55, 0.6), 0.13, 0.18, fill=False, linewidth=1.5))
ax.text(0.615, 0.69, r"$\downarrow 2$", fontsize=14, ha="center", va="center")

ax.add_patch(plt.Rectangle((0.55, 0.2), 0.13, 0.18, fill=False, linewidth=1.5))
ax.text(0.615, 0.29, r"$\downarrow 2$", fontsize=14, ha="center", va="center")

ax.annotate("", xy=(0.86, 0.69), xytext=(0.68, 0.69), arrowprops=dict(arrowstyle="->"))
ax.annotate("", xy=(0.86, 0.29), xytext=(0.68, 0.29), arrowprops=dict(arrowstyle="->"))

ax.text(0.88, 0.69, "Aproximación", fontsize=13, va="center")
ax.text(0.88, 0.29, "Detalle", fontsize=13, va="center")

ax.set_title("Banco de filtros de la Transformada Wavelet Discreta", fontsize=14)
save("dwt_filterbank.png")


# 5. Parseval / energy conservation
t = np.linspace(0, 1, 1000)
sig = np.sin(2*np.pi*8*t) + 0.5*np.sin(2*np.pi*20*t)
freq = np.fft.rfftfreq(len(sig), d=t[1]-t[0])
spec = np.abs(np.fft.rfft(sig))

plt.figure(figsize=(9, 4))
plt.plot(t, sig)
plt.xlabel("Tiempo")
plt.ylabel("Amplitud")
plt.title("Señal en el dominio temporal")
plt.grid(True)
save("parseval_tiempo.png")

plt.figure(figsize=(9, 4))
plt.plot(freq, spec)
plt.xlim(0, 40)
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Magnitud")
plt.title("Misma señal en el dominio frecuencial")
plt.grid(True)
save("parseval_frecuencia.png")


# 6. Convolution / filtering idea
t = np.linspace(0, 1, 1000)
entrada = np.sin(2*np.pi*8*t) + 0.5*np.random.default_rng(1).normal(size=len(t))
b, a = signal.butter(4, 0.08)
salida = signal.filtfilt(b, a, entrada)

plt.figure(figsize=(9, 4))
plt.plot(t, entrada, label="Entrada ruidosa")
plt.plot(t, salida, label="Salida filtrada")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud")
plt.title("Interpretación de filtrado mediante convolución")
plt.grid(True)
plt.legend()
save("convolucion_filtrado.png")
