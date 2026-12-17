# Wavelet & Fourier Signal Processing Research

Undergraduate telecommunications engineering thesis project by **Edmundo Albarracín**, University of Alcalá (2026). Experimental Python implementations of time-frequency analysis, signal denoising, R-peak detection and transform-domain image compression.

## Research question
How do Fourier and wavelet techniques trade off time-frequency localization, reconstruction fidelity and event detection? The project compares FFT, Welch PSD, STFT, CWT and DWT, alongside a conventional Butterworth baseline.

## Architecture
```mermaid
flowchart LR
  A[Input signal or image] --> B[Preprocessing / controlled noise]
  B --> C[FFT / STFT / CWT]
  B --> D[Butterworth / DWT thresholding]
  D --> E[Reconstruction and peak detection]
  C --> F[Plots and CSV]
  E --> F
```

- `experiments/`: ECG comparison, AM/audio/fault/image experiments, optional PhysioNet record exploration.
- `figures/`: thesis figure-generation scripts; optional dependencies needed for image examples.
- `tests/`: numerical and signal-processing regression tests.
- `results/historical/`: aggregate CSV evidence from the original archive (not rerun).
- `results/verified/`: newly generated synthetic and SciPy benchmark evidence, separate from archived data.
- `docs/`: methodology, validation and publication guidance.

## Reproduce locally (Python 3.12)
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.ecg_tfg_main --dataset synthetic
python -m experiments.fourier_wavelet_apps --app todas --image synthetic
python -m experiments.check_results --dataset synthetic
```
For headless execution set `MPLBACKEND=Agg` (PowerShell: `$env:MPLBACKEND="Agg"`). The scripts write plots and CSVs under `results/generated/`. No patient data or network access is needed for the default synthetic runs. The original source uses SciPy's downloaded ECG and face datasets; explicitly opt in to external data:
```bash
python -m pip install -r requirements-optional.txt
python -m experiments.ecg_tfg_main --dataset scipy
python -m experiments.fourier_wavelet_apps --app todas --image scipy
python -m experiments.physionet_test
python figures/generar_figuras_wavelet.py
```
External downloads require network access; review dataset terms first. The PhysioNet script visualizes MIT-BIH record 100 and annotations; it is not the supervised evaluation used for the ECG comparison.

## Reported thesis results (not a clinical benchmark)

| Method | SNR (dB) | RMSE | F1 |
|---|---:|---:|---:|
| Noisy ECG (thesis table) | 7.22 | 0.435 | 0.993 |
| Butterworth | 14.54 | 0.188 | 0.993 |
| DWT db4 level 4 | 8.44 | 0.379 | 0.993 |

These values are transcribed from the submitted thesis and reproduced to displayed rounding in a new SciPy-data run. The new db4 F1 is 0.992965; its maximum peak timing error is 33.33 ms versus 52.78 ms for Butterworth. The archived CSV differs for the noisy baseline (6.5722 dB and 0.469232 RMSE); see [methodology](docs/METHODOLOGY.md). Butterworth outperforms DWT here on reconstruction; similar F1 does not imply clinical accuracy. Peak references come from the preprocessed ECG, not expert annotations. Image coefficient retention (historical db2 case: 10.47% of detail coefficients) is not file compression ratio.

## Example output (synthetic input)

![Synthetic wavelet compression comparison](results/verified/applications-synthetic/03_wavelet_compresion_reconstruccion.png)

## Validation
Eight numerical unit tests passed locally. The SciPy-data experiment and synthetic experiments were executed successfully; CI runs offline unit tests, synthetic experiments and CSV regression checks. The [manual external-data reproduction](https://github.com/edmundito012/wavelet-signal-processing-research/actions) also passed in GitHub Actions (18 December 2026), producing aggregate CSV artifacts. This is a research portfolio, not a medical device. See [validation](docs/VALIDATION.md) and [publication review](docs/PUBLICATION.md) for methodology and publication scope.

## Authorship and citation
Edmundo Albarracín, *Aplicaciones de la Transformada Wavelet en la Compresión y Procesamiento de Señales*, undergraduate thesis, Universidad de Alcalá, 2026. Data and dependencies have separate terms. Published with the author's permission as a portfolio project; no project-wide open-source license is granted. The thesis PDF and raw third-party datasets are not distributed. SciPy ECG uses MIT-BIH record 208 (PhysioNet, DOI: [10.13026/C2F305](https://doi.org/10.13026/C2F305), ODC-By 1.0); SciPy face image provenance is documented [here](https://docs.scipy.org/doc/scipy/reference/generated/scipy.datasets.face.html).
