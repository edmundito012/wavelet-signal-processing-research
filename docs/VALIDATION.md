# Validation — actual local execution

Environment: Linux, Python 3.12.16; NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, PyWavelets 1.9.0, pooch 1.8.2 for data downloads.

- 8 unittest methods passed (normalization, RMSE/PRD, SNR, DWT round trip, denoising, peak matching, detection, FFT frequency).
- Executed full ECG and four Fourier/wavelet application experiments with synthetic data; generated CSVs and plots.
- Downloaded SciPy example ECG and face image via SciPy datasets API, then ran full ECG comparison and all four applications again. New aggregate CSVs included; external sample traces/plots excluded.
- Recomputed noisy SNR 7.2206 dB / RMSE 0.435480, Butterworth 14.5387 dB / 0.187528, db4 L4 8.4356 dB / 0.378635 / F1 0.992965. These round to the thesis table values; the older CSV's noisy baseline is different.
- Image experiment reproduced detail coefficient retention 0.104742 and RMSE 8.49492, equal to historical CSV at displayed precision.
- Verified all five generated CSVs for each input mode against their stored baselines with numerical tolerances; timings excluded. This comparison checks regression reproducibility, not independent clinical validation.
- Optional PhysioNet record-100 exploration and all optional conceptual figure scripts are separate from CI; no validation claimed unless stated in this file.
- GitHub Actions initial CI passed: [run 50181395193](https://github.com/edmundito012/wavelet-signal-processing-research/actions/runs/50181395193).
- Manual external-data reproduction passed on 18 December 2026 in 57 seconds, producing the `scipy-aggregate-results` CSV artifact. See the [Actions history](https://github.com/edmundito012/wavelet-signal-processing-research/actions).

To reproduce verification:
```bash
python -m experiments.ecg_tfg_main --dataset synthetic
python -m experiments.fourier_wavelet_apps --app todas --image synthetic
python -m experiments.check_results --dataset synthetic
```
For external-data comparison, install pooch (requirements-optional.txt) then replace synthetic with scipy in all three commands. Runtime can vary; CSV values are saved exactly as generated in results/verified.
