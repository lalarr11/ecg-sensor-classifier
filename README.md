# ECG Sensor Classifier

ECG Sensor Classifier is a machine learning project exploring how an ECG sensor-based algorithm could classify individual heartbeats as normal or abnormal in real time. Built with PyTorch, the project uses a 1D CNN trained on real hospital ECG recordings to investigate whether training with simulated noise makes predictions more reliable under noisy signal conditions.

Developed, trained, and evaluated on CPU hardware rather than a GPU, exploring the feasibility of lightweight ML inference for resource-constrained ECG sensing applications.

A public dashboard lets anyone inspect the ECG signals, individual heartbeat predictions, model performance, and robustness experiments.

**[Live demo →](https://YOUR-LINK-HERE.streamlit.app)**

> Not a medical device. Output is not a diagnosis and must not guide patient care.

## What it's about

ECG classifiers are usually trained and tested on clean, well-recorded signals. Real sensors are not clean.

That creates predictable problems:

- Slow baseline drift (breathing, movement) and random static (muscle, poor contact) change the shape of a beat
- A model that never saw noise can mistake that distortion for an abnormal beat
- Clean-signal scores can hide how fragile a model is

This project measures that gap, and tests one fix: show the model noisy beats while it trains.

## The experiment

The project is built around one controlled comparison, not just "can a neural network classify ECG beats".

**The question:** does training with simulated noise make a heartbeat classifier more reliable when the test signals are noisy?

**The setup:** two models with exactly the same architecture, data, split, optimizer and number of epochs. The only difference is whether random static or baseline drift is added to half of each training batch. Both are then scored on held-out patients, with the same noise added to the test beats at 7 levels for 2 noise types.

Design choices that make the comparison trustworthy:

- **Split by patient, not by beat.** ECG recordings carry patient-specific patterns. If beats are split at random, the same person appears in training and testing, and the model can score well by recognizing that person instead of recognizing abnormal beats. Here each patient sits entirely in train (32), validation (6) or test (6), and the notebook asserts that no patient appears in two splits. Records 201 and 202 are the same person, so they are kept together.
- **Tune on validation, test once.** The classification threshold and the best training epoch are chosen on validation patients only, then frozen before the test patients are scored.
- **Use metrics that fit imbalanced data.** Only 8.8% of test beats are abnormal (1,208 of 13,787), so accuracy would look good even for a model that never flags anything. The project reports PR-AUC (random guessing scores 0.088), sensitivity and specificity instead.
- **Test under distribution shift.** Clean-signal scores can hide fragility. Adding noise to the test beats shows what happens when the signal looks different from the training data. For the clean-trained model, Gaussian noise of just 0.1 drops PR-AUC from 0.558 to 0.220, and it flags nearly every beat as abnormal (sensitivity 0.996, specificity 0.057).
- **Report the failures too.** On new patients, both models still miss about half of the abnormal beats, and errors are concentrated in a few patients (patient 209 accounts for 492 of 525 false alarms for the clean-trained model).

**What the experiment found:** the noise-trained model scored higher at all 7 noise levels, for both noise types. It also scored higher on clean test beats (PR-AUC 0.685 vs 0.558), though with one run per model that clean-signal gap should be read cautiously. See the results below.

**What it cannot show:** the noise is simulated, there are only 6 test patients and one training run per model, so the gap is indicative rather than statistically proven. See Limitations.

## What it does

1. **Prepare the data**
   - Take the MIT-BIH Arrhythmia Database (360 Hz, single lead)
   - Band-pass filter 0.5 to 40 Hz and cut a 200-sample window around every beat
   - Split by patient: 32 train, 6 validation, 6 test
2. **Train two models**
   - The same 1D CNN (9,217 parameters)
   - **Clean-trained:** clean beats only
   - **Noise-trained:** random static or baseline drift added to half of each training batch
3. **Test on new patients**
   - Score both models on 6 patients never used in training or tuning
   - Repeat with 7 levels of added noise, for 2 noise types
4. **Explore it in the dashboard**
   - Start here: what an ECG is, what noise does, how the models work
   - Analyze a recording: demo, pick a test patient, or upload your own CSV/TXT
   - Model performance and Model information: every metric and graph explained

## Results

Test set: 6 held-out patients, 13,787 beats, 1,208 abnormal (8.8%).

| Noise added to test signals | Clean-trained | Noise-trained |
|---|---|---|
| None | 0.558 | 0.685 |
| Level 0.1 | 0.220 | 0.668 |
| Level 1.0 | 0.088 | 0.280 |

*PR-AUC, higher is better. Random guessing scores 0.088.*

- The noise-trained model scored higher at all 7 noise levels, for both noise types
- On clean test beats it also caught slightly more abnormal beats (sensitivity 0.541 vs 0.496) with fewer false alarms (specificity 0.989 vs 0.958)
- Both models still miss about half of abnormal beats on new patients, so overall performance is modest

## Tech at a glance

- **Model:** PyTorch 1D CNN: 3 conv blocks (16/32/64 filters, BatchNorm, ReLU), global average pooling, dropout 0.3
- **Deployment:** exported to ONNX (about 37 KB per model), run with ONNX Runtime. On a Colab CPU: 0.073 ms per beat vs 0.336 ms in PyTorch
- **Dashboard:** Streamlit, Plotly, NumPy, SciPy, deployed on Streamlit Community Cloud
- **Data:** MIT-BIH Arrhythmia Database (PhysioNet)

## Limitations

- The noise is simulated, so this does not show how the models handle real wearable-sensor noise
- One database, one lead, 44 patients, and one training run per model: treat the gaps as indicative, not proven
- Scores are not calibrated probabilities, and the classes are only normal and abnormal

## Run it locally

```bash
git clone https://github.com/lalarr11/ecg-sensor-classifier.git
cd ecg-sensor-classifier
pip install -r requirements.txt
streamlit run app.py
```

## Credits

Data: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45-50 (2001). Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220 (2000).

@article{PhysioNet-mitdb-1.0.0,
  author = {Moody, George and Mark, Roger},
  title = {{MIT-BIH Arrhythmia Database}},
  journal = {{PhysioNet}},
  year = {2005},
  month = feb,
  note = {Version 1.0.0},
  doi = {10.13026/C2F305},
  url = {https://doi.org/10.13026/C2F305}
}

Project by Lalar Rajpurohit.
