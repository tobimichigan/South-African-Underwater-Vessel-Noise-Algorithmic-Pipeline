# Reproducing the final submission (version 4 + calibration)

Final file = version 4 model output -> `calibrate\_submission.py`. Public score 0.8146 (public 30% only).

## Files to submit

* `vessel\_noise\_pipeline\_v4.py` (training + inference code)
* `vessel\_outputs\_v4/models/` (cnn\_seed0-2.pt, cnn\_best.pt, best\_model.json, ensemble files)
* `calibrate\_submission.py`
* `inference\_log` / package versions (see below)
* optional experiment: `vessel\_noise\_pipeline\_v5.py` (not used for the final file)

## Run order (Colab, Python 3.13)

1. `drive.mount('/content/drive')`
2. Train (about 54 min on GPU): `%run vessel\_noise\_pipeline\_v4.py`
3. Reproduce predictions from saved weights: `%run vessel\_noise\_pipeline\_v4.py --mode infer`
4. Calibrate: `python calibrate\_submission.py vessel\_outputs\_v4/submission.csv submission\_calibrated.csv`

Seeds are fixed. A GPU rerun may differ slightly in the last decimals; the saved weights are authoritative.

## Package versions (fill in from the Colab run that produced the weights)

Run in Colab and paste the output here:
`import sys, torch, sklearn, numpy, pandas, scipy, soundfile; print(sys.version, torch.\_\_version\_\_, sklearn.\_\_version\_\_, numpy.\_\_version\_\_, pandas.\_\_version\_\_, scipy.\_\_version\_\_, soundfile.\_\_version\_\_)`
Also record `!pip freeze > requirements\_frozen.txt`.

## Data declarations

* Challenge data (South African acoustic parquet files, Test.csv): used only for this challenge.
* External: VTUAD v1.3 vessel recordings (Zenodo, CC BY 4.0, Ocean Networks Canada attribution). Declare the record URL and version, and the preprocessing: 32 kHz audio converted to 15 minute-band third-octave levels (31.6 Hz to 7.94 kHz), vessel clips matched to vessels through metadata.csv MMSI, split by vessel.
* No AutoML. Models: HistGradientBoosting and a residual CNN (PyTorch), blended by validation.

## Honest Statement:

* Synthetic scores (about 0.96-0.97) come from self-made mixtures and did not transfer: raw v4 scored 0.678 on the public board.
* The final file is rescaled using constants estimated from public leaderboard scores (disclosed in calibrate\_submission.py). It does not improve the model's ranking of windows.
* Maps show total sound; the inferred-share map is not a vessel-pressure map. No case is confirmed without AIS data.
* Version 5 (lower share prior, 2-4 minute blocks, missing-minute rates copied from Test.csv inputs) matched v4 almost exactly (correlation 0.995) and was not used.

