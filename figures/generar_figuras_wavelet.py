import os
import numpy as np
import matplotlib.pyplot as plt
import pywt

from scipy import signal
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


# ============================================================
# Carpeta de salida
# ============================================================

OUT = os.environ.get("WAVELET_FIGURE_DIR", "results/generated/figures")
os.makedirs(OUT, exist_ok=True)


# ============================================================
# Estilo general de las figuras
# ============================================================

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.30,
})


def savefig(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardado: {path}")


# ============================================================
# 1. Wavelet madre: escalado y traslación
# ============================================================

def mexican_hat(t):
    return (1 - t**2) * np.exp(-t**2 / 2)


def fig_escalado_traslacion():
    t = np.linspace(-6, 6, 2000)

    configs = [
        (1.0, 0.0, "Wavelet madre: a=1, b=0"),
        (0.5, 0.0, "Escala pequeña: a=0.5"),
        (2.0, 0.0, "Escala grande: a=2"),
        (1.0, 2.0, "Traslación: b=2"),
    ]

    plt.figure(figsize=(12, 7))

    for i, (a, b, title) in enumerate(configs, 1):
        psi = (1 / np.sqrt(a)) * mexican_hat((t - b) / a)

        plt.subplot(2, 2, i)
        plt.plot(t, psi, linewidth=2)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title(title)
        plt.xlabel("Tiempo")
        plt.ylabel("Amplitud")
        plt.xlim(-6, 6)

    savefig("wavelet_escalado_traslacion.png")


# ============================================================
# 2. Familias wavelet
# ============================================================

def fig_familias_wavelet():
    wavelets = ["haar", "db4", "db6", "sym4", "coif5", "morl"]

    plt.figure(figsize=(12, 10))

    for i, wname in enumerate(wavelets, 1):
        plt.subplot(3, 2, i)

        if wname == "morl":
            wavelet = pywt.ContinuousWavelet("morl")
            psi, x = wavelet.wavefun(level=10)
        else:
            wavelet = pywt.Wavelet(wname)
            values = wavelet.wavefun(level=8)

            if len(values) == 3:
                phi, psi, x = values
            else:
                phi_d, psi_d, phi_r, psi_r, x = values
                psi = psi_d

        plt.plot(x, psi, linewidth=2)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title(wname.upper())
        plt.xlabel("Tiempo normalizado")
        plt.ylabel("Amplitud")

    savefig("familias_wavelet.png")


# ============================================================
# 3. Señal ECG sintética
# ============================================================

def synthetic_ecg_like(fs=500, duration=3, noise=True):
    rng = np.random.default_rng(1)

    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    x = 0.05 * np.sin(2 * np.pi * 0.5 * t)

    r_peaks = np.arange(0.5, duration, 0.8)

    for r in r_peaks:
        x += 1.2 * np.exp(-((t - r) ** 2) / (2 * 0.012 ** 2))           # QRS
        x += 0.25 * np.exp(-((t - (r - 0.18)) ** 2) / (2 * 0.035 ** 2)) # Onda P
        x += 0.35 * np.exp(-((t - (r + 0.25)) ** 2) / (2 * 0.060 ** 2)) # Onda T

    if noise:
        x += 0.08 * rng.normal(size=len(t))
        x += 0.05 * np.sin(2 * np.pi * 35 * t)

    return t, x


def dwt_denoise(x, wavelet, level=4):
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")

    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(x)))

    coeffs_thr = [coeffs[0]]
    for c in coeffs[1:]:
        coeffs_thr.append(pywt.threshold(c, threshold, mode="soft"))

    y = pywt.waverec(coeffs_thr, wavelet, mode="symmetric")
    return y[:len(x)]


# ============================================================
# 4. Comparación de wavelets sobre ECG
# ============================================================

def fig_wavelets_ecg_comparacion():
    t, x = synthetic_ecg_like()

    wavelets = ["haar", "db4", "db6", "sym4"]

    plt.figure(figsize=(12, 9))

    plt.subplot(5, 1, 1)
    plt.plot(t, x, linewidth=1.3)
    plt.title("Señal ECG sintética ruidosa")
    plt.ylabel("Amplitud")

    for i, w in enumerate(wavelets, 2):
        y = dwt_denoise(x, w, level=4)

        plt.subplot(5, 1, i)
        plt.plot(t, y, linewidth=1.3)
        plt.title(f"Reconstrucción tras denoising DWT con {w}")
        plt.ylabel("Amplitud")

    plt.xlabel("Tiempo [s]")
    savefig("wavelets_ecg_comparacion.png")


# ============================================================
# 5. Descomposición multirresolución DWT
# ============================================================

def fig_dwt_multirresolucion():
    t, x = synthetic_ecg_like(duration=2)
    wavelet = "db4"
    level = 4

    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")

    componentes = []

    coeffs_aprox = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    aprox = pywt.waverec(coeffs_aprox, wavelet, mode="symmetric")[:len(x)]
    componentes.append(("Aproximación A4", aprox))

    for idx in range(1, len(coeffs)):
        coeffs_det = [np.zeros_like(c) for c in coeffs]
        coeffs_det[idx] = coeffs[idx]
        detalle = pywt.waverec(coeffs_det, wavelet, mode="symmetric")[:len(x)]

        nombre = f"Detalle D{level - idx + 1}"
        componentes.append((nombre, detalle))

    plt.figure(figsize=(12, 10))

    plt.subplot(6, 1, 1)
    plt.plot(t, x, linewidth=1.3)
    plt.title("Señal original")
    plt.ylabel("Amplitud")

    for i, (nombre, comp) in enumerate(componentes, 2):
        plt.subplot(6, 1, i)
        plt.plot(t, comp, linewidth=1.3)
        plt.title(nombre)
        plt.ylabel("Amplitud")

    plt.xlabel("Tiempo [s]")
    savefig("dwt_multirresolucion_niveles.png")


# ============================================================
# 6. Compresión wavelet de imagen
# ============================================================

def wavelet_image_compress(img, wavelet="db2", level=3, keep_ratio=0.10):
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level, mode="symmetric")
    arr, slices = pywt.coeffs_to_array(coeffs)

    abs_arr = np.abs(arr)
    threshold = np.quantile(abs_arr, 1 - keep_ratio)

    arr_thr = arr * (abs_arr >= threshold)

    coeffs_thr = pywt.array_to_coeffs(arr_thr, slices, output_format="wavedec2")
    rec = pywt.waverec2(coeffs_thr, wavelet=wavelet, mode="symmetric")

    rec = rec[:img.shape[0], :img.shape[1]]
    rec = np.clip(rec, 0, 1)

    real_ratio = np.count_nonzero(arr_thr) / arr_thr.size
    return rec, arr_thr, real_ratio


def fig_compresion_porcentajes():
    img = img_as_float(data.camera())

    ratios = [0.05, 0.10, 0.20]
    wavelet = "db2"

    plt.figure(figsize=(14, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Imagen original")
    plt.axis("off")

    for i, r in enumerate(ratios, 2):
        rec, _, real_ratio = wavelet_image_compress(
            img,
            wavelet=wavelet,
            level=3,
            keep_ratio=r
        )

        p = psnr(img, rec, data_range=1)
        s = ssim(img, rec, data_range=1)

        plt.subplot(2, 2, i)
        plt.imshow(rec, cmap="gray")
        plt.title(
            f"{int(r*100)}% coeficientes conservados\n"
            f"PSNR={p:.2f} dB, SSIM={s:.3f}"
        )
        plt.axis("off")

    savefig("compresion_wavelet_porcentajes.png")


# ============================================================
# 7. Imagen de coeficientes wavelet
# ============================================================

def fig_coeficientes_wavelet_imagen():
    img = img_as_float(data.camera())

    coeffs = pywt.wavedec2(img, wavelet="db2", level=3, mode="symmetric")
    arr, _ = pywt.coeffs_to_array(coeffs)

    arr_log = np.log1p(np.abs(arr))

    plt.figure(figsize=(8, 8))
    plt.imshow(arr_log, cmap="gray")
    plt.title("Coeficientes wavelet de la imagen")
    plt.axis("off")

    savefig("coeficientes_wavelet_imagen.png")


# ============================================================
# 8. Energía acumulada / sparse representation
# ============================================================

def fig_energia_sparse_wavelet():
    img = img_as_float(data.camera())

    coeffs = pywt.wavedec2(img, wavelet="db2", level=3, mode="symmetric")
    arr, _ = pywt.coeffs_to_array(coeffs)

    coef = np.abs(arr.ravel())
    coef_sorted = np.sort(coef)[::-1]

    energy = coef_sorted ** 2
    cumulative_energy = np.cumsum(energy) / np.sum(energy)

    percentage_coeffs = np.arange(1, len(coef_sorted) + 1) / len(coef_sorted) * 100

    plt.figure(figsize=(10, 6))
    plt.plot(percentage_coeffs, cumulative_energy * 100, linewidth=2)
    plt.axhline(90, linestyle="--", color="black", linewidth=1)
    plt.axhline(95, linestyle="--", color="black", linewidth=1)

    plt.xlabel("Porcentaje de coeficientes conservados [%]")
    plt.ylabel("Energía acumulada [%]")
    plt.title("Concentración de energía en coeficientes wavelet")
    plt.xlim(0, 30)
    plt.ylim(0, 100)

    savefig("energia_sparse_wavelet.png")


# ============================================================
# 9. STFT vs CWT sobre señal transitoria
# ============================================================

def fig_stft_vs_cwt_transitorio():
    fs = 1000
    t = np.linspace(0, 2, 2 * fs, endpoint=False)

    x = np.sin(2 * np.pi * 30 * t)
    x += np.exp(-((t - 1.0) ** 2) / (2 * 0.025 ** 2)) * np.sin(2 * np.pi * 180 * t)

    f_stft, tt, Zxx = signal.stft(
        x,
        fs=fs,
        nperseg=128,
        noverlap=100
    )

    scales = np.arange(1, 160)
    coeffs, freqs = pywt.cwt(
        x,
        scales,
        "morl",
        sampling_period=1 / fs
    )

    plt.figure(figsize=(12, 9))

    plt.subplot(3, 1, 1)
    plt.plot(t, x, linewidth=1.2)
    plt.title("Señal con evento transitorio")
    plt.ylabel("Amplitud")

    plt.subplot(3, 1, 2)
    plt.pcolormesh(tt, f_stft, np.abs(Zxx), shading="gouraud")
    plt.title("STFT: resolución fija")
    plt.ylabel("Frecuencia [Hz]")
    plt.ylim(0, 250)
    plt.colorbar(label="Magnitud")

    plt.subplot(3, 1, 3)
    plt.pcolormesh(t, freqs, np.abs(coeffs), shading="auto")
    plt.title("CWT: resolución adaptable")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia [Hz]")
    plt.ylim(0, 250)
    plt.colorbar(label="|Coeficientes|")

    savefig("stft_vs_cwt_transitorio.png")


# ============================================================
# Ejecución
# ============================================================

if __name__ == "__main__":
    fig_escalado_traslacion()
    fig_familias_wavelet()
    fig_wavelets_ecg_comparacion()
    fig_dwt_multirresolucion()
    fig_compresion_porcentajes()
    fig_coeficientes_wavelet_imagen()
    fig_energia_sparse_wavelet()
    fig_stft_vs_cwt_transitorio()

    print("\nTodas las figuras se han generado correctamente en:")
    print(OUT)
