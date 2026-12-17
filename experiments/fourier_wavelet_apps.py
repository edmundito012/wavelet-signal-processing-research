import os
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy import datasets


OUTPUT_DIR = "results/generated/applications"
IMAGE_SOURCE = "synthetic"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_or_show(filename=None, show_plots=False):
    if filename is not None:
        filepath = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        print(f"Figura guardada: {filepath}")
    if show_plots:
        plt.show()
    plt.close()


def save_metrics_csv(rows, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not rows:
        return
    fieldnames = sorted(set().union(*[row.keys() for row in rows]))
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"CSV guardado: {filepath}")


def rmse(x, y):
    return np.sqrt(np.mean((x - y) ** 2))


def app_fourier_comunicaciones(show_plots=False):
    fs = 5000
    t = np.arange(0, 1, 1 / fs)

    fm = 50
    fc = 500
    mu = 0.8

    m = np.sin(2 * np.pi * fm * t)
    s = (1 + mu * m) * np.cos(2 * np.pi * fc * t)

    freqs = np.fft.rfftfreq(len(s), d=1 / fs)
    S = np.abs(np.fft.rfft(s)) / len(s)

    plt.figure(figsize=(12, 4))
    plt.plot(freqs, S, label="Espectro AM")
    plt.axvline(fc - fm, linestyle="--", alpha=0.8, label=f"{fc - fm} Hz")
    plt.axvline(fc, linestyle="--", alpha=0.8, label=f"{fc} Hz")
    plt.axvline(fc + fm, linestyle="--", alpha=0.8, label=f"{fc + fm} Hz")
    plt.xlim(350, 650)
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud")
    plt.title("Aplicación Fourier: espectro de una señal AM")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_or_show("01_fourier_comunicaciones_am.png", show_plots=show_plots)

    save_metrics_csv([{
        "aplicacion": "Fourier_comunicaciones",
        "fm_hz": fm,
        "fc_hz": fc,
        "indice_modulacion": mu
    }], "metricas_fourier_comunicaciones.csv")


def app_fourier_audio(show_plots=False):
    fs = 8000
    t = np.arange(0, 1, 1 / fs)

    f1 = 440
    f2 = 880

    x = 0.8 * np.sin(2 * np.pi * f1 * t) + 0.4 * np.sin(2 * np.pi * f2 * t)

    freqs = np.fft.rfftfreq(len(x), d=1 / fs)
    X = np.abs(np.fft.rfft(x)) / len(x)

    plt.figure(figsize=(12, 4))
    plt.plot(freqs, X, label="Espectro")
    plt.axvline(f1, linestyle="--", alpha=0.8, label=f"{f1} Hz")
    plt.axvline(f2, linestyle="--", alpha=0.8, label=f"{f2} Hz")
    plt.xlim(0, 1500)
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud")
    plt.title("Aplicación Fourier: análisis espectral de audio")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_or_show("02_fourier_audio_fft.png", show_plots=show_plots)

    save_metrics_csv([{
        "aplicacion": "Fourier_audio",
        "frecuencia_1_hz": f1,
        "frecuencia_2_hz": f2
    }], "metricas_fourier_audio.csv")


def app_wavelet_compresion(show_plots=False):
    if IMAGE_SOURCE == "scipy":
        img = datasets.face(gray=True).astype(float)
    else:
        y, x = np.indices((256, 256))
        img = (60 + 100 * (x > 128) + 60 * ((x-75)**2 + (y-100)**2 < 45**2)
               + 20 * np.sin(y / 9)).astype(float)

    wavelet = "db2"
    level = 3
    threshold = 20

    coeffs2 = pywt.wavedec2(img, wavelet=wavelet, level=level)

    coeffs2_thr = [coeffs2[0]]
    total_detail = 0
    kept_detail = 0

    for detail_level in coeffs2[1:]:
        cH, cV, cD = detail_level

        total_detail += cH.size + cV.size + cD.size

        cH_thr = pywt.threshold(cH, threshold, mode="soft")
        cV_thr = pywt.threshold(cV, threshold, mode="soft")
        cD_thr = pywt.threshold(cD, threshold, mode="soft")

        kept_detail += np.count_nonzero(cH_thr)
        kept_detail += np.count_nonzero(cV_thr)
        kept_detail += np.count_nonzero(cD_thr)

        coeffs2_thr.append((cH_thr, cV_thr, cD_thr))

    img_rec = pywt.waverec2(coeffs2_thr, wavelet=wavelet)
    img_rec = img_rec[:img.shape[0], :img.shape[1]]

    err = rmse(img, img_rec)
    kept_ratio = kept_detail / total_detail if total_detail > 0 else 0.0

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Imagen original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img_rec, cmap="gray")
    plt.title("Reconstrucción tras DWT")
    plt.axis("off")

    plt.tight_layout()
    save_or_show("03_wavelet_compresion_reconstruccion.png", show_plots=show_plots)

    diff = np.abs(img - img_rec)
    plt.figure(figsize=(6, 5))
    plt.imshow(diff, cmap="gray")
    plt.title("Error absoluto")
    plt.axis("off")
    plt.tight_layout()
    save_or_show("04_wavelet_compresion_error.png", show_plots=show_plots)

    save_metrics_csv([{
        "aplicacion": "Wavelet_compresion_imagen",
        "wavelet": wavelet,
        "nivel": level,
        "threshold": threshold,
        "rmse": round(float(err), 6),
        "ratio_coeficientes_conservados": round(float(kept_ratio), 6)
    }], "metricas_wavelet_compresion.csv")


def app_wavelet_fallos(show_plots=False):
    fs = 2000
    t = np.arange(0, 2, 1 / fs)

    x = np.sin(2 * np.pi * 50 * t)
    fail_start = 1800
    fail_end = 1810
    x[fail_start:fail_end] += 3.0
    fail_time = fail_start / fs

    freqs = np.fft.rfftfreq(len(x), d=1 / fs)
    X = np.abs(np.fft.rfft(x)) / len(x)

    plt.figure(figsize=(12, 4))
    plt.plot(freqs, X)
    plt.xlim(0, 300)
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud")
    plt.title("FFT de señal con fallo impulsivo")
    plt.grid(True)
    plt.tight_layout()
    save_or_show("05_wavelet_fallos_fft.png", show_plots=show_plots)

    scales = np.arange(1, 128)
    coef, freqs_cwt = pywt.cwt(x, scales, "morl", sampling_period=1 / fs)

    plt.figure(figsize=(12, 5))
    plt.pcolormesh(t, freqs_cwt, np.abs(coef), shading="gouraud")
    plt.ylim(0, 300)
    plt.axvline(fail_time, linestyle="--", alpha=0.8, label=f"Fallo ~ {fail_time:.3f} s")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia [Hz]")
    plt.title("CWT de señal con fallo impulsivo")
    plt.colorbar(label="|Coeficientes|")
    plt.legend()
    plt.tight_layout()
    save_or_show("06_wavelet_fallos_cwt.png", show_plots=show_plots)

    save_metrics_csv([{
        "aplicacion": "Wavelet_deteccion_fallos",
        "frecuencia_base_hz": 50,
        "instante_fallo_s": round(float(fail_time), 6)
    }], "metricas_wavelet_fallos.csv")


def run_app(app_name, show_plots=False):
    if app_name == "comunicaciones":
        app_fourier_comunicaciones(show_plots=show_plots)
    elif app_name == "audio":
        app_fourier_audio(show_plots=show_plots)
    elif app_name == "compresion":
        app_wavelet_compresion(show_plots=show_plots)
    elif app_name == "fallos":
        app_wavelet_fallos(show_plots=show_plots)
    elif app_name == "todas":
        app_fourier_comunicaciones(show_plots=show_plots)
        app_fourier_audio(show_plots=show_plots)
        app_wavelet_compresion(show_plots=show_plots)
        app_wavelet_fallos(show_plots=show_plots)
    else:
        raise ValueError("Aplicación no reconocida.")


def main():
    global OUTPUT_DIR, IMAGE_SOURCE

    parser = argparse.ArgumentParser(description="Aplicaciones de Fourier y Wavelet para el TFG")
    parser.add_argument(
        "--app",
        type=str,
        choices=["comunicaciones", "audio", "compresion", "fallos", "todas"],
        default=None
    )
    parser.add_argument("--show", action="store_true")

    parser.add_argument("--image", choices=["synthetic", "scipy"], default="synthetic")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    IMAGE_SOURCE = args.image
    OUTPUT_DIR = args.output or f"results/generated/applications-{IMAGE_SOURCE}"
    ensure_output_dir()

    if args.app is not None:
        run_app(args.app, show_plots=args.show)
    else:
        print("\n1 - Fourier en comunicaciones")
        print("2 - Fourier en audio")
        print("3 - Wavelet en compresión de imagen")
        print("4 - Wavelet en detección de fallos")
        print("5 - Ejecutar todas\n")

        option = input("Elige una opción (1, 2, 3, 4 o 5): ").strip()

        if option == "1":
            run_app("comunicaciones", show_plots=args.show)
        elif option == "2":
            run_app("audio", show_plots=args.show)
        elif option == "3":
            run_app("compresion", show_plots=args.show)
        elif option == "4":
            run_app("fallos", show_plots=args.show)
        elif option == "5":
            run_app("todas", show_plots=args.show)
        else:
            print("Opción no válida.")

    print(f"\nResultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()