import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import wfdb


# ============================================================
# CONFIGURACIÓN
# ============================================================

OUTPUT_DIR = "results/generated/physionet"
SHOW_PLOTS = False
RECORD_NAME = "100"
PN_DIR = "mitdb"


# ============================================================
# UTILIDADES
# ============================================================

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_or_show(filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f"Figura guardada: {filepath}")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def save_metadata_csv(rows, filename="metadata_registro.csv"):
    filepath = os.path.join(OUTPUT_DIR, filename)
    fieldnames = sorted(set().union(*[row.keys() for row in rows]))

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"CSV guardado: {filepath}")


# ============================================================
# PLOTS
# ============================================================

def plot_long_segment(t, ecg, fs, lead_name, seconds=10):
    n = int(seconds * fs)

    plt.figure(figsize=(12, 4))
    plt.plot(t[:n], ecg[:n], linewidth=1.0)
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")
    plt.title(f"ECG real desde MIT-BIH ({lead_name}) - tramo de {seconds} s")
    plt.grid(True)
    plt.tight_layout()
    save_or_show("01_ecg_tramo_largo.png")


def plot_short_segment(t, ecg, fs, lead_name, start_s=20, duration_s=10):
    start_idx = int(start_s * fs)
    end_idx = int((start_s + duration_s) * fs)

    plt.figure(figsize=(12, 4))
    plt.plot(t[start_idx:end_idx], ecg[start_idx:end_idx], linewidth=1.2)
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")
    plt.title(f"ECG real ({lead_name}) - detalle entre {start_s} s y {start_s + duration_s} s")
    plt.grid(True)
    plt.tight_layout()
    save_or_show("02_ecg_tramo_corto.png")


def plot_two_leads(t, signal_matrix, fs, sig_names, seconds=10):
    n = int(seconds * fs)

    plt.figure(figsize=(12, 6))

    for i in range(min(2, signal_matrix.shape[1])):
        plt.subplot(min(2, signal_matrix.shape[1]), 1, i + 1)
        plt.plot(t[:n], signal_matrix[:n, i], linewidth=1.0)
        plt.xlabel("Tiempo [s]")
        plt.ylabel("Amplitud")
        plt.title(f"Derivación {i + 1}: {sig_names[i]}")
        plt.grid(True)

    plt.tight_layout()
    save_or_show("03_ecg_dos_derivaciones.png")


def plot_annotations(t, ecg, fs, annotation_samples, lead_name, start_s=20, duration_s=10):
    start_idx = int(start_s * fs)
    end_idx = int((start_s + duration_s) * fs)

    mask_ann = (annotation_samples >= start_idx) & (annotation_samples <= end_idx)
    ann_segment = annotation_samples[mask_ann]

    plt.figure(figsize=(12, 4))
    plt.plot(t[start_idx:end_idx], ecg[start_idx:end_idx], label="ECG", linewidth=1.2)

    if len(ann_segment) > 0:
        plt.plot(
            t[ann_segment],
            ecg[ann_segment],
            "rx",
            label="Anotaciones"
        )

    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")
    plt.title(f"ECG real ({lead_name}) con anotaciones MIT-BIH")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_or_show("04_ecg_anotaciones.png")


# ============================================================
# MAIN
# ============================================================

def main():
    ensure_output_dir()

    print(f"Cargando registro {RECORD_NAME} desde PhysioNet...")
    record = wfdb.rdrecord(RECORD_NAME, pn_dir=PN_DIR)

    print("Leyendo anotaciones...")
    annotation = wfdb.rdann(RECORD_NAME, "atr", pn_dir=PN_DIR)

    signal_matrix = record.p_signal
    fs = record.fs
    sig_names = record.sig_name
    n_samples = record.sig_len
    duration_s = n_samples / fs
    t = np.arange(n_samples) / fs

    print("\n================ INFORMACIÓN DEL REGISTRO ================\n")
    print(f"Registro: {RECORD_NAME}")
    print(f"Base de datos: {PN_DIR}")
    print(f"Frecuencia de muestreo: {fs} Hz")
    print(f"Número de muestras: {n_samples}")
    print(f"Duración total: {duration_s:.2f} s")
    print(f"Número de derivaciones: {signal_matrix.shape[1]}")
    print(f"Nombres de las derivaciones: {sig_names}")
    print(f"Número de anotaciones: {len(annotation.sample)}")

    lead_index = 0
    ecg = signal_matrix[:, lead_index]
    lead_name = sig_names[lead_index] if len(sig_names) > 0 else f"Lead {lead_index}"

    print("\nGenerando figuras...")
    plot_long_segment(t, ecg, fs, lead_name, seconds=10)
    plot_short_segment(t, ecg, fs, lead_name, start_s=20, duration_s=10)

    if signal_matrix.shape[1] >= 2:
        plot_two_leads(t, signal_matrix, fs, sig_names, seconds=10)

    plot_annotations(
        t,
        ecg,
        fs,
        annotation.sample,
        lead_name,
        start_s=20,
        duration_s=10
    )

    metadata_rows = [{
        "registro": RECORD_NAME,
        "base_datos": PN_DIR,
        "frecuencia_muestreo_hz": fs,
        "numero_muestras": n_samples,
        "duracion_s": round(duration_s, 4),
        "numero_derivaciones": signal_matrix.shape[1],
        "derivaciones": ", ".join(sig_names),
        "numero_anotaciones": len(annotation.sample)
    }]

    save_metadata_csv(metadata_rows)

    print("\nProceso completado.")
    print(f"Resultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()