# Experimental methodology and provenance

The supplied thesis describes Python 3.13 on Windows 11; this portable package targets Python 3.12. The original archived code is retained with changes for selectable data and local output paths. The original virtual environment is removed. Original figures are not redistributed.

## ECG
360 Hz; reference is a normalized 0.5–40 Hz Butterworth-filtered ECG. Seed 42, nominal white-noise SNR 8 dB, baseline wander 0.33 Hz / amplitude 0.35. Repeat the Butterworth baseline and soft-threshold DWT (db4 L4, db6 L5, sym4 L4, coif5 L5). Threshold from finest detail MAD / 0.6745 multiplied by sqrt(2 ln N). Compare reconstruction SNR, RMSE, PRD, peak matching precision/recall/F1 and timing error (20 samples tolerance, ~55.6 ms). Matching is greedy and one-to-one, not externally annotated. CPU times are machine dependent.

The historical CSV has six rows and lacks PRD, timing errors and CPU time now written by the supplied script. The thesis table reports noisy SNR 7.22 dB, RMSE 0.435; archived CSV reports 6.5722 and 0.469232 respectively. Butterworth and db4 values agree within rounding; do not silently conflate evidence. The source revision that produced the CSV is not established. The new run matches the thesis instead of the archived noisy-baseline CSV.

## Other experiments
AM uses carrier 500 Hz and modulation 50 Hz, audio 440/880 Hz, fault example 50 Hz with transient at 0.9 s. Image DWT db2 level 3 threshold 20 retains ~0.104742 detail coefficient fraction in historical output. This is sparsity, not an encoded bitstream ratio. Default synthetic image replaces externally downloaded raccoon example, so the results differ. Optional conceptual figures also use scikit-image sample data; do not publish their images without checking provenance.

## Offline benchmark
Synthetic ECG-like pulse train and generated geometric image are new reproducibility inputs, not replacements for the thesis measurements. No clinical claims. Full real-data runs require access to third-party datasets; do not compare synthetic numbers directly to thesis metrics. A fresh SciPy-data run reproduced the thesis table to displayed precision, including the noisy baseline. See results/verified/ecg-scipy and docs/VALIDATION.md. The SciPy ECG example is 300 seconds from MIT-BIH record 208 (MLII), distinct from the separate record-100 exploration.
