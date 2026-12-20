<p align="center">
  <img src="docs/images/banner.png" alt="open-holter: a home-made heart monitor that records for weeks, and gives you your own ECG" width="100%">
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
  <a href="docs/open-holter.pptx">📽️ Slides</a> ·
  <a href="android/README.md">📱 App</a> ·
  <a href="analysis/README.md">🔬 Analysis</a> ·
  <a href="ai/benchmark/RESULTS.md">🤖 AI benchmark</a>
</p>

---

## The idea in 30 seconds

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
    <td align="center" width="33%"><img src="docs/images/app-markers.jpg" alt="Calendar of symptom markers and trainings (details blurred for privacy)" width="230"><br><b>Find it again</b><br><sub>Every marker is on a calendar, with your comment.</sub></td>
    <td align="center" width="33%"><img src="docs/images/app-measure.jpg" alt="ECG strips with three measured intervals" width="230"><br><b>Measure</b><br><sub>Tap two beats to measure the time between them.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/app-heart-rate.jpg" alt="Heart rate chart of one day" width="230"><br><b>Heart rate</b><br><sub>The whole day, or just the night.</sub></td>
    <td align="center"><img src="docs/images/app-training.jpg" alt="Heart rate during a 21 minute training" width="230"><br><b>Training</b><br><sub>Heart rate and ECG of each session, with a comment.</sub></td>
    <td align="center"><img src="docs/images/app-pdf.jpg" alt="ECG strips and the Export PDF buttons" width="230"><br><b>For the doctor</b><br><sub>Export a PDF on standard ECG paper scale.</sub></td>
  </tr>
</table>

<sub>Screenshots from a real recording. The symptom calendar is blurred for privacy.</sub>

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

Two open models that learned from hospital ECGs (**ECGFounder** and
**CLEF-Medium**) were trained again on **19.8 million** ten-second pieces of
public ECG, converted to look like the strap's signal. A small **beat model**
was trained from scratch on 24.2 million single beats.

Share of 10-second pieces with the problem that the model finds, at 5 % false
alarms:

| Finding | ECGFounder before → after | CLEF-Medium before → after |
|---|:---:|:---:|
| VT (fast ventricular run) | 56 % → **91 %** | 80 % → **96 %** |
| AF (atrial fibrillation) | 90 % → **99.8 %** | 80 % → **99.7 %** |
| SVT (fast upper-chamber run) | 15 % → **93 %** | 63 % → **92 %** |
| PVC (single ventricular extra beat) | 56 % → **98 %** | 63 % → **98 %** |
| PAC (single atrial extra beat) | 83 % → **93 %** | 47 % → **92 %** |
| Pause | 3 % → **92 %** | 85 % → **93 %** |

<sub>Measured on validation patients, who also helped pick the best version, so
probably a little optimistic. CLEF "before" is the original model plus a simple
classifier.</sub>

| | |
|---|---|
| ⏱️ **Training** | 385 hours on 24 CPU cores, no graphics card (9,236 core-hours on the ETH Euler cluster). The best versions took 201 hours. |
| 📚 **Data** | About 55,000 hours of public ECG: Icentia11k, LTAFDB, CPSC2021, PTB-XL, CPSC2020, CinC 2017. SHDB-AF and AFDB were kept only for testing. |
| 🧪 **Starting point** | Benchmark of the downloaded models on 344 held-out patients and 4,925 hours at 130 Hz: [ai/benchmark/RESULTS.md](ai/benchmark/RESULTS.md). |
| 📬 **Want the updated model?** | Open an issue on this repository. |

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
| `docs/` | The [project slides](docs/open-holter.pptx) and the images on this page. |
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
