<p align="center">
  <a href="docs/open-holter.pdf"><img src="docs/images/cover.png" alt="open-holter presentation, slide 1 of 11. Click to open the presentation." width="100%"></a>
</p>

<p align="center">
  <a href="docs/open-holter.pdf"><img alt="Open the presentation" src="https://img.shields.io/badge/%E2%96%B6%20Open%20the%20presentation-B71C1C?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1F1B24"></a>
  <a href="android/README.md"><img alt="Android 13+" src="https://img.shields.io/badge/Android-13%2B-3DDC84?logo=android&logoColor=white"></a>
  <img alt="Polar H10" src="https://img.shields.io/badge/strap-Polar%20H10-D71F2A">
  <a href="analysis/README.md"><img alt="Python analysis" src="https://img.shields.io/badge/analysis-Python-3776AB?logo=python&logoColor=white"></a>
  <a href="ai/benchmark/RESULTS.md"><img alt="Open AI models" src="https://img.shields.io/badge/AI-open%20models-B71C1C"></a>
  <img alt="Not a medical device" src="https://img.shields.io/badge/not%20a-medical%20device-F2A79B">
</p>

<p align="center">
  <b>Chest strap → phone → your own raw ECG, for weeks → short strips a cardiologist can read.</b><br>
  <a href="docs/open-holter.pdf">📽️ Presentation</a> ·
  <a href="android/README.md">📱 App</a> ·
  <a href="analysis/README.md">🔬 Analysis</a> ·
  <a href="ai/benchmark/RESULTS.md">🤖 AI benchmark</a>
</p>

---

## The idea in 30 seconds

> ### 📽️ PRESENTATION OF THE WHOLE PROJECT IN 11 SLIDES → [**Slides**](docs/open-holter.pdf)

A hospital Holter records your heart for **one day to one week**. Some
symptoms come only **every few days or weeks**, so the test is often clean and
the question stays open.

**open-holter** keeps recording for as long as you want, with hardware that
costs about €90 plus a phone:

|  | |
|---|---|
| 🫀 **Keep recording** | A Polar H10 chest strap and a dedicated Android phone record day and night, for weeks. |
| 🗂️ **Keep your data** | The raw ECG is saved as plain CSV files on **your** phone. No cloud, no account, no prescription. |
| 🩺 **Help the doctor** | Press **Mark symptom** when you feel something. The analysis finds the unusual beats and turns them into short raw strips a cardiologist can read in seconds. |

> [!WARNING]
> **Not a medical device.** This is a personal research and education project.
> It does not diagnose, treat or prevent any condition, it is not certified
> (CE / FDA), and it can miss events. Its job is to **record** and **flag**
> moments for a qualified cardiologist. If you feel unwell, seek medical help
> immediately.

## A real moment, caught by the strap

<p align="center">
  <img src="docs/images/strip.png" alt="ECG strip from the app's PDF report: regular beats, one early wide beat, and a 1726 ms gap around it measured in the app" width="100%">
</p>

<p align="center"><sub>Recorded with open-holter during daily life and marked with the symptom button. Polar H10, single lead, raw signal. Small square 0.04 s and 0.1 mV. The 1726 ms gap was measured in the app by tapping two beats.</sub></p>

## The app

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/app-record.jpg" alt="Recording screen with live ECG, heart rate and the Mark symptom button" width="230"><br><b>Record</b><br><sub>Live ECG and heart rate. One big button marks a symptom.</sub></td>
    <td align="center" width="33%"><img src="docs/images/app-markers.jpg" alt="Calendar of symptom markers in red and a training in blue (the symptom comment is blurred)" width="230"><br><b>Find it again</b><br><sub>Every marker is on a calendar, with your comment.</sub></td>
    <td align="center" width="33%"><img src="docs/images/app-measure.jpg" alt="ECG strips with three measured intervals" width="230"><br><b>Measure</b><br><sub>Tap two beats to measure the time between them.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/app-heart-rate.jpg" alt="Heart rate chart of one day" width="230"><br><b>Heart rate</b><br><sub>The whole day, or just the night.</sub></td>
    <td align="center"><img src="docs/images/app-training.jpg" alt="Heart rate during a 21 minute training" width="230"><br><b>Training</b><br><sub>Heart rate and ECG of each session, with a comment.</sub></td>
    <td align="center"><img src="docs/images/app-pdf.jpg" alt="ECG strips and the Export PDF buttons" width="230"><br><b>For the doctor</b><br><sub>Export a PDF on standard ECG paper scale.</sub></td>
  </tr>
</table>

<sub>Screenshots from a real recording. The symptom comment is blurred for privacy.</sub>

## How it works

```
 ① Polar H10 strap          ② Android phone (android/)          ③ Analysis (analysis/, ai/)        ④ Cardiologist
 1 lead, 130 Hz ECG,  BLE   records 24/7, marker button,  CSV   finds every beat, flags the  HTML  reads the raw
 motion, skin contact ────► hourly files on the phone   ──────► unusual ones, rules + AI    ─────► strips, decides
```

1. **Record.** The [Android app](android/README.md) streams the H10 to a
   dedicated phone and writes hourly files: ECG (ECGLogger layout), motion and
   the H10's heart rate and skin contact.
2. **Analyse.** The [analysis](analysis/README.md) finds every heartbeat, labels
   it (N normal, S atrial-like early, V ventricular-like, Q unreadable), groups
   beats into events (couplets, runs, pauses, fast rate, your markers), and
   gives each event a confidence based on noise, motion and skin contact.
3. **Second readers.** Open AI models (ECGFounder, heartKIT, CLEF) read the
   same recording. A **sensitivity-first** router picks, per finding, the
   system or combination that misses the fewest patients.
4. **Review.** The report shows the **raw** ECG strip of every event, so a
   cardiologist can confirm or dismiss it quickly.

The phone records and marks. The analysis and the AI run afterwards, on a
computer.

## The AI: teaching open models to read a chest strap

Two open foundation models learned from **hospital ECGs**. They were then
trained again on **public long-term and wearable ECG**, converted to look like
the strap's signal (one lead, 130 Hz, strap-like filtering, noise and
movement). A small **beat model** was trained from scratch.

### 1. Where the models started (pre-training, by their authors)

| Model | Pre-trained on | Source |
|---|---|---|
| **ECGFounder** (1-lead) | Harvard-Emory ECG Database (HEEDB): **over 10 million** hospital ECGs | Li et al., *NEJM AI* 2025;2(7):AIoa2401033 · [code and weights](https://github.com/PKUDigitalHealth/ECGFounder) (MIT) |
| **CLEF-Medium** | MIMIC-IV-ECG: diagnostic 12-lead ECGs from the MIMIC-IV hospital database, used one lead at a time | Shu et al., arXiv:2512.02180 · [Nokia Bell Labs](https://github.com/Nokia-Bell-Labs/ecg-foundation-model) |
| **Beat model** | nothing: trained from scratch | this repository, [`ai/finetune/`](ai/finetune/README.md) |

Neither foundation model had ever seen a chest strap or a 130 Hz signal.

### 2. All the training data: before + added = final

The fine-tuning rows count training patients only. Every recording was cut into
10-second pieces and converted to the strap's signal.

| Dataset | Used for | Patients | 10-second pieces | ECG hours | Beats | Reference · licence |
|---|---|---:|---:|---:|---:|---|
| **HEEDB** | ECGFounder pre-training (hospital ECGs) | 1,818,247 | 10,771,552 | 29,921 | – | Li et al., *NEJM AI* 2025 · credentialed access (BDSP) |
| **MIMIC-IV-ECG** | CLEF pre-training (hospital ECGs) | ≈160,000 | ≈800,000 | ≈2,222 | – | Gow et al., PhysioNet |
| **Icentia11k** | Fine-tuning: wearable chest patch, up to two weeks | 9,498 | 19,602,818 | 54,452 | 24,019,419 | Tan et al., PhysioNet · CC BY-SA 4.0 |
| **LTAFDB** | Fine-tuning: 24-hour Holters with atrial fibrillation | 25 | 118,827 | 330 | 158,709 | Petrutiu et al., *Europace* 2007 · ODC-By |
| **CPSC2021** | Fine-tuning: Holters with AF that comes and goes | 29 | 36,018 | 100 | – | China Physiological Signal Challenge 2021 · CC BY 4.0 |
| **PTB-XL** | Fine-tuning: short hospital ECGs, leads I and II | 15,021 | 34,832 | 97 | – | Wagner et al., *Scientific Data* 2020 · CC BY 4.0 |
| **CPSC2020** | Fine-tuning: long wearable ECGs, many extra beats | 8 | 32,046 | 89 | 50,504 | China Physiological Signal Challenge 2020 (ICBEB) |
| **CinC 2017** | Fine-tuning: short hand-held ECGs, AF and noise | 6,825* | 21,600 | 60 | – | Clifford et al., *Computing in Cardiology* 2017 · ODC-By |
| **Fine-tuning total** | the six datasets above | **31,406** | **19,846,141** | **55,128** | **24,228,632** | |
| **Overall total** | pre-training + fine-tuning | **≈2.01 million** | **≈31.4 million** | **≈87,271** | **24,228,632** | |

<sub>* CinC 2017 counts recordings, not patients. ≈ MIMIC-IV-ECG holds about
800,000 ECGs from about 160,000 patients. Every HEEDB and MIMIC-IV-ECG ECG lasts
10 s. The overall total adds both pre-training sets, although each model saw only
its own. Noise for augmentation comes from the MIT-BIH Noise Stress Test Database
(NSTDB, ODC-By).</sub>

**What each model saw in the end:**

| Model | Before (pre-training) | Added here | Final |
|---|---|---|---|
| **ECGFounder** | 10,771,552 ECGs · 29,921 h · 1,818,247 patients | 19,846,141 pieces · 55,128 h · 31,406 patients | **≈30.6 million pieces · 85,049 h · ≈1.85 million patients** |
| **CLEF-Medium** | ≈800,000 ECGs · ≈2,222 h · ≈160,000 patients | the same 19,846,141 pieces · 55,128 h | **≈20.6 million pieces · ≈57,350 h · ≈191,000 patients** |
| **Beat model** | nothing (trained from scratch) | 24,228,632 beats from Icentia11k, LTAFDB and CPSC2020 | **24,228,632 beats · 9,531 patients** |

**Kept apart for testing only, never trained on:** SHDB-AF (98 patients),
the MIT-BIH Atrial Fibrillation Database (AFDB, 23 patients), and the
Icentia11k patients 10,000–10,999.

### 3. Before and after training: all three models

Share of problems found at 5 % false alarms: 10-second pieces for ECGFounder
and CLEF-Medium, single beats for the beat model.

| Finding | ECGFounder before → after | CLEF-Medium before → after | Beat model before → after |
|---|:---:|:---:|:---:|
| VT (fast ventricular run) | 56 % → **91 %** | 80 % → **96 %** | – |
| AF (atrial fibrillation) | 90 % → **99.8 %** | 80 % → **99.7 %** | – |
| SVT (fast upper-chamber run) | 15 % → **93 %** | 63 % → **92 %** | – |
| PVC (single ventricular extra beat) | 56 % → **98 %** | 63 % → **98 %** | 5 % → **98 %** |
| PAC (single atrial extra beat) | 83 % → **93 %** | 47 % → **92 %** | 5 % → **93 %** |
| Pause | 3 % → **92 %** | 85 % → **93 %** | – |

<sub>Measured on validation patients, who also helped pick the best version, so
probably a little optimistic. CLEF "before" is the original model plus a simple
classifier. The beat model was trained from scratch and reads one beat at a time:
its "before" is a blank model, which at 5 % false alarms finds 5 %.</sub>

| | |
|---|---|
| 🧪 **Starting point** | Benchmark of the downloaded models on 344 held-out patients and 4,925 hours at 130 Hz: [ai/benchmark/RESULTS.md](ai/benchmark/RESULTS.md). |
| 📬 **Want the updated model?** | Open an issue on this repository. Weights trained on Icentia11k are shared under CC BY-SA 4.0. |

## Get started

**Record.** Android 13 or newer with Bluetooth LE, and a Polar H10.
Tested on a Google Pixel 8a. Some brands stop apps in the background, so
record for 24–48 hours on a new phone and check for gaps. There is no iPhone
version. Build and install: see [android/README.md](android/README.md).

**Analyse.**

```bash
cd analysis
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ecgpipe /path/to/recording.csv -o ../reports/my_day
```

See [analysis/README.md](analysis/README.md) for details and
[analysis/VALIDATION.md](analysis/VALIDATION.md) for accuracy, including where
it is weak.

## Repository map

| Path | What it is |
|---|---|
| `android/` | Kotlin app (Polar BLE SDK). `core/` holds file writers and recording logic (unit-tested), `app/` the service and screens. CI builds the APK. |
| `analysis/ecgpipe/` | Python analysis: loading, beat detection and labels, events, confidence, HTML report. |
| `analysis/tests/`, `analysis/tools/` | Synthetic tests (run in CI) and validation on PhysioNet databases. |
| `ai/` | Open AI second readers (ECGFounder, heartKIT, CLEF) and the cross-system benchmark with the sensitivity-first router. |
| `ai/finetune/`, `ai/FINETUNING_PLAN.md` | Fine-tuning kit: public datasets → H10-like shards, resumable Slurm training. |
| `docs/` | The project presentation ([PDF](docs/open-holter.pdf), [PowerPoint](docs/open-holter.pptx)) and the images on this page. |
| `.github/workflows/` | Automatic checks: analysis tests, AI tests and Android build. |
| `data/`, `reports/` | Local only, never committed: recordings, downloaded datasets, generated reports. |

The file formats shared by app and analysis are the contract between the two
parts; they are documented in [android/README.md](android/README.md#files-and-format).

## Privacy

Recordings and reports are health data. They are ignored by git
(`data/recordings/`, `reports/`, `*.csv`, `*.edf`). Never commit them.

## Licence

MIT for the code in this repository. Third-party components, models and
datasets keep their own licences (for example the Polar BLE SDK, model weights
and Icentia11k, CC BY-SA 4.0).
