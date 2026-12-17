<div align="center">

# TB Triage Assistant

**Uncertainty-aware chest X-ray screening with a calibrated two-model ensemble, out-of-distribution rejection, explainable heatmaps, and a clinician feedback loop.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![TFLite](https://img.shields.io/badge/Edge-TFLite-FF6F00)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

> [!WARNING]
> **Research and education project. Not a medical device and not a diagnostic tool.**
> Outputs are screening signals intended for review by a qualified clinician. Do not use this software to make clinical decisions.

---

## Table of contents

- [Overview](#overview)
- [Key features](#key-features)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Usage](#usage)
- [API reference](#api-reference)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Data and privacy](#data-and-privacy)
- [References and credits](#references-and-credits)
- [License](#license)

---

## Overview

Most chest X-ray classifiers return a single number and nothing else. That is a poor fit for screening, where the cost of a missed case is far higher than the cost of an extra review.

TB Triage Assistant behaves like a **triage nurse rather than a yes/no oracle**. It sorts each X-ray into one of three bands, tells you how confident the system is, shows where the models looked, and routes uncertain or unusual images to a human.

| Band | Meaning |
|---|---|
| **Low TB likelihood** | Score below the high-sensitivity cut-off |
| **Needs doctor review** | Score in the grey zone, or models disagree, or image quality is poor |
| **TB suspected** | Score above the high-specificity cut-off |

Cut-offs are not hard-coded. They are derived from the **validation set** to meet configurable sensitivity and specificity targets (default 90% each).

## Key features

| Capability | What it does |
|---|---|
| **Two-model ensemble** | DenseNet121 and EfficientNetB0, each fine-tuned in two stages (head first, then last blocks with frozen BatchNorm) |
| **Test-time augmentation** | Each model scores three views of the image (original, 8% zoom, gamma-adjusted) |
| **Probability calibration** | Per-model temperature scaling fitted on validation data |
| **Uncertainty flagging** | If models or views disagree beyond a threshold, a "Low" result is upgraded to "Needs doctor review" |
| **Out-of-distribution rejection** | PCA and Mahalanobis distance on training-set features, plus reconstruction residual, reject non-X-ray inputs |
| **Input quality gate** | Rejects oversized, tiny, corrupt, colour-photo, and very low-contrast images |
| **Explainability** | Grad-CAM heatmaps averaged across both models, overlaid on the original aspect ratio |
| **Clinician feedback loop** | Doctors confirm TB or Normal in the UI; confirmed scans are exported into the next training run |
| **Honest evaluation** | Seeded stratified split, duplicate removal, bootstrap 95% confidence intervals, ROC plot, optional external hospital test |
| **Audit trail** | SQLite history of every scan, plus a printable per-scan report page |
| **Edge deployment** | Float16 TFLite export and a standalone script for Raspberry Pi |
| **Containerised** | Dockerfile included; optional API key for the device endpoint |

## How it works

```mermaid
flowchart LR
    A[Upload] --> B[Quality gate<br/>size, format, colour, contrast]
    B --> C{OOD check<br/>Is this a chest X-ray?}
    C -- No --> X[Rejected]
    C -- Yes --> D[Preprocess<br/>pad, CLAHE]
    D --> E[DenseNet121<br/>x 3 views]
    D --> F[EfficientNetB0<br/>x 3 views]
    E --> G[Temperature<br/>calibration]
    F --> G
    G --> H[Ensemble score<br/>+ uncertainty]
    H --> I{Three-band<br/>decision}
    I --> J[Low TB likelihood]
    I --> K[Needs doctor review]
    I --> L[TB suspected]
    H --> M[Grad-CAM heatmap]
    J & K & L --> N[(SQLite history)]
    N --> O[Doctor review]
    O --> P[export_feedback]
    P --> Q[Retrain]
```

**Training and serving share one preprocessing module** (`app/preprocess.py`), and ImageNet normalisation lives inside the DenseNet graph itself. This removes the most common source of silent train/serve skew.

**No horizontal flip augmentation.** Flipping a chest X-ray moves the heart to the wrong side, producing anatomically unrealistic training examples.

## Results

> [!NOTE]
> The tables below are intentionally empty until the pipeline has been run on real data. Run `python -m app.evaluate` and paste the values from `models/test_report.json`. Do not publish numbers that were not produced by your own run.

**Internal test set** (Shenzhen, held-out 15%)

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC (ensemble) | _TBD_ | _TBD_ |
| Sensitivity at low cut-off | _TBD_ | _TBD_ |
| Specificity at high cut-off | _TBD_ | _TBD_ |
| Images flagged uncertain | _TBD_ | n/a |

**External test set** (Montgomery County, never used for training or tuning)

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC (ensemble) | _TBD_ | _TBD_ |
| Sensitivity at low cut-off | _TBD_ | _TBD_ |
| Specificity at high cut-off | _TBD_ | _TBD_ |

**Per-model AUC** (from `per_model_auc` in the report)

| Model | Internal | External |
|---|---|---|
| DenseNet121 | _TBD_ | _TBD_ |
| EfficientNetB0 | _TBD_ | _TBD_ |

A drop between internal and external performance is expected and is the point of the external test. Report it as measured.

## Quick start

### Requirements

- Python **3.11** (TensorFlow 2.15 does not support 3.12 or newer)
- About 2 GB of free disk space for data and models
- Internet access on the first training run (ImageNet weights)
- GPU optional; CPU training works but is slow

### Install

```bash
git clone https://github.com/ThePrakashV/tb-triage-assistant.git
cd tb-triage-assistant

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install --prefer-binary -r requirements.txt
```

### Run the full pipeline

```bash
python -m pytest -q tests                      # sanity tests

python -m app.download_data                    # Shenzhen set (662 images)
python -m app.download_data --external         # optional: Montgomery set
python -m app.prepare_data                     # seeded 70/15/15 split

python -m app.train --backbone densenet121
python -m app.train --backbone efficientnetb0
python -m app.calibrate                        # temperature, thresholds, OOD
python -m app.evaluate                         # writes models/test_report.json and roc.png

python -m uvicorn app.main:app --port 5000
```

Open <http://localhost:5000>.

> [!TIP]
> For a fast smoke test on CPU, use `--head-epochs 2 --fine-epochs 2`. A single backbone also works: train one model, then run `calibrate`.

If the Montgomery download is unavailable, place `MCUCXR_xxxx_0.png` and `MCUCXR_xxxx_1.png` files in `external/` manually. The project runs without it; only the external test is skipped.

## Usage

### Web interface

1. Choose a chest X-ray image and click **Analyze**.
2. Review the band, ensemble score, uncertainty, per-model scores, and Grad-CAM overlay.
3. A clinician can click **Confirm TB** or **Confirm Normal** to record ground truth.
4. Open the printable report from the result or the history table.

### Feedback and retraining

```bash
python -m app.export_feedback      # copy confirmed scans to feedback/
python -m app.prepare_data         # feedback images join the TRAIN split only
python -m app.train --backbone densenet121
python -m app.train --backbone efficientnetb0
python -m app.calibrate
python -m app.evaluate
```

Feedback images are added to training only. Validation and test sets stay fixed, so a retrained model can be compared fairly against its predecessor.

### Device upload (ESP32, Raspberry Pi camera)

```bash
curl -X POST http://localhost:5000/upload \
  -H "X-API-Key: $TB_API_KEY" \
  -F "image=@xray.png"
```

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web interface |
| `GET` | `/api/health` | Model readiness, thresholds, validation AUC |
| `POST` | `/api/analyze` | Full analysis (multipart field `image`) |
| `POST` | `/upload` | Compact response for devices; requires `X-API-Key` if `TB_API_KEY` is set |
| `GET` | `/api/history` | Most recent 30 scans |
| `POST` | `/api/scans/{id}/review` | Record clinician label: `{"label": 0 or 1, "note": ""}` |
| `GET` | `/report/{id}` | Printable HTML report |
| `GET` | `/scans/{id}/orig` and `/scans/{id}/heat` | Stored X-ray and heatmap |

**Example response from `/api/analyze`**

```json
{
  "id": 12,
  "result": "Needs doctor review",
  "tb_score": 0.48,
  "uncertainty": 0.14,
  "reasons": ["Models / TTA views ottu pogala (high uncertainty)"],
  "per_model": { "densenet121": 0.41, "efficientnetb0": 0.55 },
  "xray_url": "/scans/12/orig",
  "heatmap_url": "/scans/12/heat",
  "report_url": "/report/12"
}
```

**Error codes:** `400` invalid or tiny image, `401` bad API key, `413` file too large, `422` colour photo or non-X-ray input, `503` model not trained yet.

## Deployment

### Docker

```bash
docker build -t tb-triage .
docker run -d --name tb-triage -p 5000:5000 \
  -e TB_API_KEY=change-me \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/data:/app/data" \
  tb-triage
```

Train on the host and mount `models/`; the image does not contain datasets or weights.

### Raspberry Pi (offline)

On the development machine:

```bash
python -m app.export_tflite
```

Copy `app/`, `models/ensemble.json`, and `models/*.tflite` to the Pi, then:

```bash
pip install tflite-runtime opencv-python-headless pillow numpy
python -m app.edge_predict xray.png
```

The edge build returns score and band using identical logic, but omits Grad-CAM and the OOD check to keep it small and fast.

### Configuration

| Setting | Location | Default |
|---|---|---|
| Sensitivity and specificity targets | `app/config.py` | 0.90 / 0.90 |
| Uncertainty threshold (std of scores) | `app/config.py` | 0.12 |
| Image size, batch size, seed | `app/config.py` | 224, 16, 42 |
| Device endpoint key | `TB_API_KEY` env var | empty (no auth) |

## Project structure

```
tb-triage-assistant/
├── app/
│   ├── config.py            # paths and constants
│   ├── download_data.py     # Shenzhen and Montgomery downloaders
│   ├── prepare_data.py      # dedup + seeded stratified split
│   ├── preprocess.py        # shared preprocessing, CLAHE, TTA views
│   ├── data.py              # cached dataset loading
│   ├── model.py             # backbones and fine-tuning schedule
│   ├── train.py             # two-stage training
│   ├── ensemble.py          # TTA, combination, OOD detector
│   ├── calibrate.py         # temperature, thresholds, OOD fit
│   ├── evaluate.py          # metrics, bootstrap CIs, ROC
│   ├── metrics.py           # AUC, thresholds, calibration utilities
│   ├── inference.py         # serving predictor and Grad-CAM
│   ├── main.py              # FastAPI application
│   ├── db.py                # SQLite history and reviews
│   ├── export_feedback.py   # clinician labels to training data
│   ├── export_tflite.py     # edge model export
│   ├── edge_predict.py      # Raspberry Pi inference
│   └── static/index.html    # web interface
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Design decisions

| Decision | Reasoning |
|---|---|
| Three bands instead of a binary label | The cost of a missed TB case exceeds the cost of an extra review, so the system needs an explicit "not sure" outcome |
| Thresholds from validation, not 0.5 | Cut-offs are chosen to hit target sensitivity and specificity, then evaluated once on untouched test data |
| Temperature scaling | Neural networks are overconfident; calibration makes the displayed score closer to a real probability without changing ranking |
| Ensemble plus TTA disagreement as uncertainty | Different architectures make different mistakes; disagreement is a cheap and useful signal |
| OOD detection before prediction | A classifier will confidently label a selfie; rejecting non-X-rays is safer than trusting the output |
| Normalisation inside the model graph | Prevents training/serving preprocessing mismatch and keeps TFLite inputs simple |
| Duplicate check by MD5 | Prevents the same image appearing in both train and test, which inflates metrics |
| Bootstrap confidence intervals | Test sets here contain roughly a hundred images; point estimates alone are misleading |
| Feedback goes to train only | Keeps validation and test fixed so successive models remain comparable |

## Limitations

- Trained on two public datasets from two hospitals. Performance on other scanners, populations, and acquisition protocols is unknown and may be substantially lower.
- No patient-level metadata, so patient-level leakage cannot be fully excluded.
- No lung segmentation; the models may attend to non-pulmonary features.
- Grad-CAM shows where the models attended, not a lesion boundary, and is not a localisation result.
- Temperature calibration is fitted on a small validation set and may drift on new data.
- The OOD detector is a feature-space heuristic, not a guarantee.
- No prospective or clinical validation has been performed.
- Scans are stored unencrypted in `data/scans/`. Add access control and encryption before handling real patient data.

## Roadmap

- [ ] Lung segmentation and region-of-interest cropping
- [ ] Reliability diagram and expected calibration error in the evaluation report
- [ ] Conformal prediction for statistically grounded review thresholds
- [ ] Authentication and role-based access for clinicians
- [ ] Optional DICOM input support
- [ ] CI workflow running the test suite on every push

## Data and privacy

Datasets are **not** redistributed in this repository. Download them from the original source using the provided scripts.

Uploaded images are written to `data/scans/` and indexed in `data/history.db`. If you test with real patient images, treat that directory as sensitive data, keep it out of version control (already covered by `.gitignore`), and follow the privacy regulations that apply to you.

## References and credits

- Jaeger S, Candemir S, Antani S, et al. *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases.* Quantitative Imaging in Medicine and Surgery, 2014. Shenzhen and Montgomery County datasets, U.S. National Library of Medicine.
- Huang G, Liu Z, van der Maaten L, Weinberger K. *Densely Connected Convolutional Networks.* CVPR, 2017.
- Tan M, Le Q. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML, 2019.
- Selvaraju R, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.
- Guo C, Pleiss G, Sun Y, Weinberger K. *On Calibration of Modern Neural Networks.* ICML, 2017.

This project began as a rework of an earlier TB detection prototype by another author and has since been rewritten with a different architecture, evaluation protocol, and application layer.

## License

Released under the [MIT License](LICENSE).

---

<div align="center">

Built by [Prakash V](https://github.com/ThePrakashV)

</div>
