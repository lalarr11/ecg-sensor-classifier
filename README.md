# ECG Sensor Classifier

A machine learning project that classifies each heartbeat in an ECG as **normal** or **abnormal**, and tests whether **training with simulated noise** keeps the model reliable on noisy signals.

**Live demo:** YOUR-LINK-HERE.streamlit.app

> Not a medical device. Output is not a diagnosis and must not guide patient care.

![Dashboard screenshot](screenshot.png)

## What this is

Two 1D convolutional neural networks (BeatCNN, 9,217 parameters) with the same architecture, trained on the MIT-BIH Arrhythmia Database:

- **Clean-trained:** trained on filtered beats as they are.
- **Noise-trained:** the same network, but random static or baseline drift is added to half of each training batch.

Both were then tested on 6 patients that were never used for training or tuning, with more and more simulated noise added to the test beats.

## Results

Test set: 6 held-out patients, 13,787 beats, 1,208 abnormal (8.8%). Random guessing scores a PR-AUC of 0.088.

| Model | PR-AUC | Sensitivity | Specificity |
|---|---|---|---|
| Clean-trained | 0.558 | 0.496 | 0.958 |
| Noise-trained | 0.685 | 0.541 | 0.989 |

With added Gaussian noise (level 0.1), the clean-trained model's PR-AUC falls to 0.220, while the noise-trained model keeps 0.668. The noise-trained model scored higher at all 7 noise levels tested, for both noise types (Gaussian noise and baseline wander).

## The dashboard

- **Start here:** a scrolling explainer of what an ECG is, what noise does to it, how the models work and what the results show.
- **Analyze a recording:** try a demo recording, pick a held-out patient, or upload your own CSV/TXT ECG file. Step through beats and compare both models with the database's reference labels.
- **Model performance:** metrics, confusion matrices, noise robustness, patient-by-patient results and threshold analysis, each explained.
- **Model information:** architecture, data, preprocessing, training and evaluation details.

## Method

- **Data:** MIT-BIH Arrhythmia Database (PhysioNet), lead MLII, 360 Hz.
- **Labels:** normal = N, L, R, e, j; abnormal = A, a, J, S, V, E, F.
- **Preprocessing:** 0.5 to 40 Hz zero-phase bandpass, z-score, 200-sample window per beat (90 before, 110 after the annotated beat).
- **Split:** by patient: 32 train, 6 validation, 6 test records.
- **Training:** Adam, learning rate 1e-3, 15 epochs, batch size 256, class-weighted loss. Best epoch chosen by validation PR-AUC. The classification threshold was chosen on validation patients and frozen before testing.
- **Deployment:** both models exported to ONNX (about 37 KB each, max difference from PyTorch 5e-6) and run with ONNX Runtime. On a Colab CPU, inference took 0.073 ms per beat with ONNX Runtime versus 0.336 ms with PyTorch. These timings are from Colab, not an embedded device.

## Limitations

- The noise is simulated, so the results do not show how the models behave on real wearable-sensor noise.
- One database, one lead and 44 patients. Other leads, devices and populations are untested.
- Six test patients and one training run per model, so differences are indicative, not statistically proven.
- Even the better model misses about half of the abnormal beats on new patients.
- Scores are not calibrated probabilities, and the classes are only normal vs abnormal (no named arrhythmias).

## Run it locally

```bash
git clone https://github.com/lalarr11/ecg-sensor-classifier.git
cd ecg-sensor-classifier
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard |
| `model_baseline.onnx`, `model_noise_aug.onnx` | The two trained models (ONNX) |
| `demo_data.npz` | Held-out beats used by the demo and patient picker |
| `results.json` | Saved test results shown in the dashboard |
| `requirements.txt` | Python packages |

## Credits

Data: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45-50 (2001). Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220 (2000).

Built by Lalar Rajpurohit.
