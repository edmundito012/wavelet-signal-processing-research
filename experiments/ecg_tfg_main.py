import argparse
import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
from scipy.datasets import electrocardiogram
import pywt


OUTPUT_DIR = "resultados_ecg"
SHOW_PLOTS = False
FS = 360.0
SEED = 42


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_or_show(filename):
    filepath = os.path.join(OUTPUT_DIR, filename)

    print("Guardando en:", os.path.abspath(filepath))

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f"Figura guardada: {filepath}")

    if SHOW_PLOTS:
        plt.show()

    plt.close()


def normalize(x):
    x = np.asarray(x, dtype=float)
    std = np.std(x)
    if std == 0:
        return x - np.mean(x)
    return (x - np.mean(x)) / std


def bandpass_filter(x, fs, lowcut=0.5, highcut=40.0, order=4):
    nyq = 0.5 * fs
    b, a = signal.butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return signal.filtfilt(b, a, x)


def compute_snr(reference, test):
    error = reference - test
    return 10 * np.log10(np.sum(reference ** 2) / (np.sum(error ** 2) + 1e-12))


def rmse(reference, test):
    return np.sqrt(np.mean((reference - test) ** 2))


def prd(reference, test):
    return 100 * np.sqrt(
        np.sum((reference - test) ** 2) /
        (np.sum(reference ** 2) + 1e-12)
    )


def add_white_noise(x, snr_db=8):
    signal_power = np.mean(x ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), size=len(x))
    return x + noise


def add_baseline_wander(x, fs, freq=0.33, amplitude=0.35):
    t = np.arange(len(x)) / fs
    baseline = amplitude * np.sin(2 * np.pi * freq * t)
    return x + baseline


def wavelet_denoise(x, wavelet="db4", level=4, threshold_mode="soft"):
    coeffs = pywt.wavedec(x, wavelet, level=level)

    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(x)))

    coeffs_thr = [coeffs[0]]
    for c in coeffs[1:]:
        coeffs_thr.append(pywt.threshold(c, threshold, mode=threshold_mode))

    y = pywt.waverec(coeffs_thr, wavelet)
    return y[:len(x)]


def detect_r_peaks(x, fs):
    filtered = bandpass_filter(x, fs, 5.0, 18.0, order=3)

    distance = int(0.45 * fs)
    height = np.mean(filtered) + 0.5 * np.std(filtered)
    prominence = 0.3 * np.std(filtered)

    peaks, properties = signal.find_peaks(
        filtered,
        distance=distance,
        height=height,
        prominence=prominence
    )

    return peaks, filtered, properties


def compare_peaks(reference_peaks, test_peaks, fs, tolerance_samples=20):
    matched_diffs = []
    used = np.zeros(len(test_peaks), dtype=bool)

    for rp in reference_peaks:
        if len(test_peaks) == 0:
            break

        diffs = np.abs(test_peaks - rp)
        sorted_indices = np.argsort(diffs)

        for idx in sorted_indices:
            if diffs[idx] <= tolerance_samples and not used[idx]:
                matched_diffs.append(diffs[idx])
                used[idx] = True
                break

    matched = len(matched_diffs)
    false_negatives = len(reference_peaks) - matched
    false_positives = len(test_peaks) - matched

    precision = matched / (matched + false_positives + 1e-12)
    recall = matched / (matched + false_negatives + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    if matched > 0:
        er_mean_samples = float(np.mean(matched_diffs))
        er_max_samples = float(np.max(matched_diffs))
        er_mean_ms = er_mean_samples * 1000 / fs
        er_max_ms = er_max_samples * 1000 / fs
    else:
        er_mean_samples = np.nan
        er_max_samples = np.nan
        er_mean_ms = np.nan
        er_max_ms = np.nan

    return {
        "matched": matched,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "er_mean_samples": er_mean_samples,
        "er_max_samples": er_max_samples,
        "er_mean_ms": er_mean_ms,
        "er_max_ms": er_max_ms
    }

def evaluate_method(reference_signal, processed_signal, reference_peaks, fs, method_name, cpu_time):
    test_peaks, _, _ = detect_r_peaks(processed_signal, fs)

    peak_metrics = compare_peaks(
        reference_peaks,
        test_peaks,
        fs,
        tolerance_samples=20
    )

    return {
        "metodo": method_name,
        "snr_db": round(compute_snr(reference_signal, processed_signal), 4),
        "rmse": round(rmse(reference_signal, processed_signal), 6),
        "prd_percent": round(prd(reference_signal, processed_signal), 4),
        "matched": peak_metrics["matched"],
        "false_negatives": peak_metrics["false_negatives"],
        "false_positives": peak_metrics["false_positives"],
        "precision": round(peak_metrics["precision"], 6),
        "recall": round(peak_metrics["recall"], 6),
        "f1": round(peak_metrics["f1"], 6),
        "er_mean_samples": round(peak_metrics["er_mean_samples"], 4),
        "er_max_samples": round(peak_metrics["er_max_samples"], 4),
        "er_mean_ms": round(peak_metrics["er_mean_ms"], 4),
        "er_max_ms": round(peak_metrics["er_max_ms"], 4),
        "cpu_time_s": round(cpu_time, 6)
    }

def save_metrics_csv(rows, filename="metricas_resultados.csv"):
    filepath = os.path.join(OUTPUT_DIR, filename)

    fieldnames = [
    "metodo",
    "snr_db",
    "rmse",
    "prd_percent",
    "matched",
    "false_negatives",
    "false_positives",
    "precision",
    "recall",
    "f1",
    "er_mean_samples",
    "er_max_samples",
    "er_mean_ms",
    "er_max_ms",
    "cpu_time_s"
]

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV guardado: {filepath}")


def plot_time_segment(t, x_list, labels, start_s, end_s, title, filename):
    mask = (t >= start_s) & (t <= end_s)

    plt.figure(figsize=(12, 5))
    for x, label in zip(x_list, labels):
        plt.plot(t[mask], x[mask], label=label, linewidth=1.2)

    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud normalizada")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_or_show(filename)


def plot_fft(x, fs, title, filename):
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    spectrum = np.abs(np.fft.rfft(x)) / n

    plt.figure(figsize=(12, 4))
    plt.plot(freqs, spectrum)
    plt.xlim(0, 50)
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    save_or_show(filename)


def plot_psd(x, fs, title, filename):
    f, pxx = signal.welch(x, fs=fs, nperseg=1024)

    plt.figure(figsize=(12, 4))
    plt.semilogy(f, pxx)
    plt.xlim(0, 50)
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("PSD")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    save_or_show(filename)


def plot_spectrogram(x, fs, title, filename):
    f, t_spec, sxx = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=256,
        noverlap=200,
        mode="magnitude"
    )

    plt.figure(figsize=(12, 5))
    plt.pcolormesh(t_spec, f, sxx, shading="gouraud")
    plt.ylim(0, 50)
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia [Hz]")
    plt.title(title)
    plt.colorbar(label="Magnitud")
    plt.tight_layout()
    save_or_show(filename)


def plot_cwt(x, fs, wavelet, title, filename):
    scales = np.arange(1, 128)
    coeffs, freqs = pywt.cwt(x, scales, wavelet, sampling_period=1 / fs)
    power = np.abs(coeffs)
    t = np.arange(len(x)) / fs

    plt.figure(figsize=(12, 5))
    plt.pcolormesh(t, freqs, power, shading="gouraud")
    plt.ylim(0, 50)
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Frecuencia [Hz]")
    plt.title(title)
    plt.colorbar(label="|Coeficientes|")
    plt.tight_layout()
    save_or_show(filename)


def plot_r_peaks(t, x, peaks, start_s, end_s, title, filename):
    mask = (t >= start_s) & (t <= end_s)
    peak_mask = (t[peaks] >= start_s) & (t[peaks] <= end_s)

    plt.figure(figsize=(12, 4))
    plt.plot(t[mask], x[mask], label="Señal", linewidth=1.2)
    plt.plot(t[peaks][peak_mask], x[peaks][peak_mask], "rx", label="Picos R")

    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud normalizada")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_or_show(filename)


def plot_wavelet_coefficients(x, wavelet="db4", level=4):
    coeffs = pywt.wavedec(x, wavelet, level=level)
    all_coeffs = np.concatenate([c.ravel() for c in coeffs])

    plt.figure(figsize=(10, 4))
    plt.hist(all_coeffs, bins=120)
    plt.xlabel("Valor del coeficiente")
    plt.ylabel("Frecuencia")
    plt.title(f"Distribución de coeficientes Wavelet ({wavelet}, nivel {level})")
    plt.grid(True)
    plt.tight_layout()
    save_or_show("11_histograma_coeficientes_wavelet.png")

def plot_temporal_error(rows):
    labels = []
    er_mean = []
    er_max = []

    name_map = {
        "ECG_con_ruido": "Ruido",
        "Filtrado_Butterworth": "Butterworth",
        "DWT_db4_L4_soft": "DWT db4",
        "DWT_db6_L5_soft": "DWT db6",
        "DWT_sym4_L4_soft": "DWT sym4",
        "DWT_coif5_L5_soft": "DWT coif5"
    }

    for row in rows:
        labels.append(name_map.get(row["metodo"], row["metodo"]))
        er_mean.append(row["er_mean_ms"])
        er_max.append(row["er_max_ms"])

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, er_mean, width, label="Error medio")
    plt.bar(x + width / 2, er_max, width, label="Error máximo")

    plt.xticks(x, labels, rotation=20)
    plt.ylabel("Error temporal [ms]")
    plt.title("Error temporal en la localización de los picos R")
    plt.grid(True, axis="y")
    plt.legend()
    plt.tight_layout()

    save_or_show("12_error_temporal_picos_r.png")

def synthetic_ecg(seconds=40, fs=FS):
    """Deterministic ECG-like waveform, not patient data or a clinical model."""
    t = np.arange(int(seconds * fs)) / fs
    phase = (t + 0.1) % 0.8
    return (0.12 * np.exp(-((phase - 0.15) / 0.045)**2)
            - 0.15 * np.exp(-((phase - 0.28) / 0.015)**2)
            + 1.2 * np.exp(-((phase - 0.32) / 0.018)**2)
            - 0.25 * np.exp(-((phase - 0.36) / 0.018)**2)
            + 0.3 * np.exp(-((phase - 0.53) / 0.08)**2))


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description="ECG denoising comparison")
    parser.add_argument("--dataset", choices=["synthetic", "scipy"], default="synthetic")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    OUTPUT_DIR = args.output or f"results/generated/ecg-{args.dataset}"
    ensure_output_dir()
    np.random.seed(SEED)

    print(f"Dataset: {args.dataset}")
    ecg = electrocardiogram() if args.dataset == "scipy" else synthetic_ecg()
    fs = FS
    t = np.arange(len(ecg)) / fs

    print("Preprocesando ECG de referencia...")
    ecg_clean = bandpass_filter(ecg, fs, 0.5, 40.0, order=4)
    ecg_clean = normalize(ecg_clean)

    print("Añadiendo ruido blanco y deriva de línea base...")
    ecg_noisy = add_white_noise(ecg_clean, snr_db=8)
    ecg_noisy = add_baseline_wander(ecg_noisy, fs, freq=0.33, amplitude=0.35)
    ecg_noisy = normalize(ecg_noisy)

    print("Aplicando filtrado clásico Butterworth...")
    t0 = time.perf_counter()
    ecg_filtered = bandpass_filter(ecg_noisy, fs, 0.5, 40.0, order=4)
    ecg_filtered = normalize(ecg_filtered)
    butter_time = time.perf_counter() - t0

    print("Aplicando configuraciones DWT...")
    dwt_configs = [
        ("db4_L4_soft", "db4", 4, "soft"),
        ("db6_L5_soft", "db6", 5, "soft"),
        ("sym4_L4_soft", "sym4", 4, "soft"),
        ("coif5_L5_soft", "coif5", 5, "soft")
    ]

    dwt_results = {}
    dwt_times = {}

    for name, wavelet, level, mode in dwt_configs:
        t0 = time.perf_counter()
        y = wavelet_denoise(ecg_noisy, wavelet=wavelet, level=level, threshold_mode=mode)
        y = normalize(y)
        dwt_times[name] = time.perf_counter() - t0
        dwt_results[name] = y

    best_default_name = "db4_L4_soft"
    ecg_dwt_default = dwt_results[best_default_name]

    start_s = 20
    end_s = 30
    mask = (t >= start_s) & (t <= end_s)

    print("Generando figuras principales...")

    plot_time_segment(
        t,
        [ecg_clean, ecg_noisy, ecg_filtered, ecg_dwt_default],
        ["ECG limpio", "ECG con ruido", "Butterworth", f"DWT {best_default_name}"],
        start_s,
        end_s,
        "Comparación temporal del ECG",
        "01_comparacion_temporal.png"
    )

    segment_noisy = ecg_noisy[mask]
    segment_dwt = ecg_dwt_default[mask]

    plot_fft(segment_noisy, fs, "FFT del ECG con ruido", "02_fft_ecg_ruido.png")
    plot_psd(segment_noisy, fs, "PSD Welch del ECG con ruido", "03_psd_ecg_ruido.png")
    plot_spectrogram(segment_noisy, fs, "STFT del ECG con ruido", "04_stft_ecg_ruido.png")
    plot_cwt(segment_noisy, fs, "morl", "CWT del ECG con ruido", "05_cwt_ecg_ruido.png")
    plot_cwt(segment_dwt, fs, "morl", f"CWT del ECG tras DWT {best_default_name}", "06_cwt_ecg_dwt.png")
    plot_wavelet_coefficients(segment_noisy, wavelet="db4", level=4)

    print("Detectando picos R...")
    peaks_clean, _, _ = detect_r_peaks(ecg_clean, fs)
    peaks_noisy, _, _ = detect_r_peaks(ecg_noisy, fs)
    peaks_filtered, _, _ = detect_r_peaks(ecg_filtered, fs)
    peaks_dwt_default, _, _ = detect_r_peaks(ecg_dwt_default, fs)

    plot_r_peaks(t, ecg_clean, peaks_clean, start_s, end_s, "Picos R en ECG limpio", "07_rpeaks_limpio.png")
    plot_r_peaks(t, ecg_noisy, peaks_noisy, start_s, end_s, "Picos R en ECG con ruido", "08_rpeaks_ruido.png")
    plot_r_peaks(t, ecg_filtered, peaks_filtered, start_s, end_s, "Picos R tras Butterworth", "09_rpeaks_filtrado.png")
    plot_r_peaks(t, ecg_dwt_default, peaks_dwt_default, start_s, end_s, f"Picos R tras DWT {best_default_name}", "10_rpeaks_dwt.png")

    rows = []

    rows.append(
        evaluate_method(
            ecg_clean,
            ecg_noisy,
            peaks_clean,
            fs,
            "ECG_con_ruido",
            cpu_time=0.0
        )
    )

    rows.append(
        evaluate_method(
            ecg_clean,
            ecg_filtered,
            peaks_clean,
            fs,
            "Filtrado_Butterworth",
            cpu_time=butter_time
        )
    )

    for name, y in dwt_results.items():
        rows.append(
            evaluate_method(
                ecg_clean,
                y,
                peaks_clean,
                fs,
                f"DWT_{name}",
                cpu_time=dwt_times[name]
            )
        )

    save_metrics_csv(rows)
    plot_temporal_error(rows)

    print("\n================ MÉTRICAS DE CALIDAD ECG ================\n")

    for row in rows:
        print(f"Método: {row['metodo']}")
        print(f"  SNR [dB]:          {row['snr_db']}")
        print(f"  RMSE:              {row['rmse']}")
        print(f"  PRD [%]:           {row['prd_percent']}")
        print(f"  Matched:           {row['matched']}")
        print(f"  False negatives:   {row['false_negatives']}")
        print(f"  False positives:   {row['false_positives']}")
        print(f"  Precision:         {row['precision']}")
        print(f"  Recall:            {row['recall']}")
        print(f"  F1-score:          {row['f1']}")
        print(f"  ER medio [muestras]: {row['er_mean_samples']}")
        print(f"  ER máx. [muestras]:  {row['er_max_samples']}")
        print(f"  ER medio [ms]:       {row['er_mean_ms']}")
        print(f"  ER máx. [ms]:        {row['er_max_ms']}")
        print(f"  CPU time [s]:      {row['cpu_time_s']}")
        print()

    print("Proceso completado.")
    print(f"Resultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()