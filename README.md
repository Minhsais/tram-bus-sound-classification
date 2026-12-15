# Tram vs. Bus Sound Classification

Binary audio classifier that decides whether a 5–6 second street recording contains a **tram** or a **bus**.
Course project for COMP.SGN.120 Introduction to Audio Processing at Tampere University.

**Authors:** Minh Sai and Huy Hoang Le

## Results

The final model is logistic regression (C = 10) on 69 clip-level audio features. Tram is the positive class.

| Evaluation | Files | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Validation (repeated 5-fold CV in the development set) | 33 | 0.973 ± 0.064 | – | – |
| Internal test set (own recordings) | 9 | 1.000 | 1.000 | 1.000 |
| Repeated 5-fold CV, all own recordings | 42 | 0.979 ± 0.046 | 1.000 ± 0.000 | 0.955 ± 0.096 |
| External test (Freesound) | 40 | 0.900 | 1.000 | 0.800 |

No bus was ever classified as a tram. All errors were trams predicted as buses. Accuracy drops from about 98 % on our own recordings to 90 % on recordings from other devices and recording sessions, which shows the effect of acoustic mismatch between recording setups.

![Confusion matrices](report_figs/fig4_confusion.png)

## Data

| Data set | Bus | Tram | Format | Used for |
|---|---|---|---|---|
| Own recordings, Tampere (`tram_bus/`) | 22 | 20 | stereo WAV, 48 kHz, 16-bit, 5.0–6.0 s | train, validation, test |
| Freesound (`test/`, not in this repo) | 20 | 20 | stereo / mono, 24–48 kHz, 4.5–7.5 s | external test only |

Our own clips were recorded outdoors in Tampere with a Lenovo Idea Tab Pro (2025), with vehicles passing by or idling at stops, and without speech. The external buses are Freesound sounds 662671–662690 by the user ttdaku. The external trams are the Freesound pack [Tram's sound official](https://freesound.org/people/MinhSais/packs/44821/) (CC0), recorded by Minh Sai in December 2025 with an iPhone 15 Pro at Sammonaukio, Tampere.

![Spectrograms](report_figs/fig1_spectrograms.png)

The bus has broadband low-frequency engine noise, while the tram shows rising tonal lines from its electric motor.

## Method

1. **Pre-processing:** convert to mono, resample to 22,050 Hz, remove DC offset, peak-normalise.
2. **Features:** 2048-sample Hann frames with a 512-sample hop, summarised over each clip (69 values per clip):
   - 20 MFCCs (mean and standard deviation) and delta MFCCs (mean)
   - spectral centroid, bandwidth, roll-off and flatness
   - RMS energy, zero-crossing rate, and share of energy below 250 Hz
3. **Models:** SVM (RBF), k-nearest neighbours and logistic regression, each with feature standardisation.
4. **Split:** 80 % development / 20 % test, stratified. Models are compared with 5-fold cross-validation repeated 10 times inside the development set. The final model is also tested on the external Freesound recordings.

Using one feature group at a time shows that MFCCs carry almost all the information (97.9 % CV accuracy alone):

![Model selection and feature groups](report_figs/fig3_models_features.png)

## How to run

```bash
pip install -r requirements.txt
```

Train, validate and test on the recordings (prints all results and saves figures to `figures/` and the model to `model_tram_bus.joblib`):

```bash
python project_sai_le.py --data tram_bus
```

Classify one file with the saved model:

```bash
python project_sai_le.py --predict tram_bus/tram/tram_01.wav
```

Evaluate the saved model on another folder with one sub-folder per class (`bus/`, `tram/`, files may be in nested folders):

```bash
python project_sai_le.py --test test
```

Recreate the four report figures in `report_figs/` and print the extra numbers quoted in the report (energy below 5 kHz, feature medians, Cohen's d, feature-group accuracies, external tram probabilities). Needs both the recordings and the test folder:

```bash
python project_sai_le.py --report --data tram_bus --test test
```

## Repository structure

```
project_sai_le.py       # full pipeline: features, model selection, evaluation, prediction
model_tram_bus.joblib   # trained model used by --predict and --test
requirements.txt
tram_bus/               # own recordings: bus/ (22 files), tram/ (20 files)
figures/                # figures saved by the script
report_figs/            # figures used in the report (made with --report)
```
