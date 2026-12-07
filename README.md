# DeepFake Image Detector

A forensic deepfake image classification web application built with **Flask** and **TensorFlow / Keras**, featuring multi-architecture CNN benchmarking, real-time **Grad-CAM** visual activation overlays, and serverless deployment on **Vercel**.

Live deployment: https://deepfake-image-detector-gamma.vercel.app

---

## Overview

DeepFake Image Detector evaluates uploaded facial/portrait images (`jpg`, `jpeg`, `png`, `webp`, up to `10 MB` by default) to classify them as **Real** or **Fake** alongside confidence scores, response latency, and Grad-CAM heatmaps highlighting the image regions that drove the prediction.

### Key Features

- **Multi-Architecture Deep Learning Support (`src/config.py`):** Supports 10 architectures (`efficientnetb0`, `efficientnetb4`, `mobilenetv3large`, `resnet50`, `vgg16`, `vgg19`, `densenet121`, `densenet169`, `densenet201`, and `custom_cnn`), with `efficientnetb0` configured as the default inference model (`DEEPFAKE_DEFAULT_MODEL`).
- **Grad-CAM Visual Explainability (`src/gradcam.py`):** Produces base64-encoded Grad-CAM overlays alongside the framed original image on every prediction (`predict_with_gradcam`).
- **Training & Evaluation Console:** Dedicated web pages and JSON endpoints for training (`/train-page`, `/api/train`, `/api/train-status`), model evaluation (`/evaluate-page`, `/api/evaluate`), and cross-architecture benchmarking (`/model-comparison`, `/api/model-comparison`).
- **Serverless-Aware Runtime (`src/paths.py`):** Automatically detects Vercel/Lambda serverless environments, disables GPU probing (`CUDA_VISIBLE_DEVICES=-1`), routes temporary uploads to the OS temp directory, and exposes a WSGI entrypoint at `api/index.py`.

---

## Recorded Model Evaluation Metrics

Pre-trained portable `.h5` weights and evaluation artifacts included in `models/`:

| Model | Weights File | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **`efficientnetb0`** *(default)* | `models/efficientnetb0_final.h5` | `95.2%` (`0.952`) | `0.9829` | `0.9200` | `0.9504` | `0.9947` |
| **`custom_cnn`** | `models/custom_cnn_final.h5` | `50.0%` (`0.500`) | `0.5000` | `1.0000` | `0.6667` | `0.4896` |

*(Source: `models/efficientnetb0_eval_results.json` and `models/custom_cnn_eval_results.json`. Large `.keras` checkpoints/files exceeding GitHub's 100 MB limit are excluded via `.gitignore` and `.vercelignore`; `inference.py` prefers `*_final.h5` weights when present.)*

---

## Tech Stack & Requirements

- **Python:** `3.12` (`.python-version`)
- **Dependencies (`requirements.txt`):**
  - `tensorflow-cpu>=2.18.0` (Linux) / `tensorflow>=2.16.0` (non-Linux)
  - `tf-keras>=2.18.0` (Linux) / `tf-keras>=2.16.0` (non-Linux)
  - `flask>=3.0.0`
  - `gunicorn>=21.2.0`
  - `pillow>=9.5.0`
  - `numpy>=2.0.0,<2.3.0` (Linux) / `numpy>=1.23.5,<2.0.0` (non-Linux)
  - `werkzeug>=2.3.3`
  - `scikit-learn>=1.4.0`
  - `matplotlib>=3.8.0`
  - `seaborn>=0.13.0`
  - `opencv-python-headless>=4.10.0`
  - `pandas>=2.1.0`
  - `h5py>=3.10.0`
- **Deployment:** Vercel Flask runtime (`vercel.json` with `fluid: true`, `maxDuration: 300`, `api/index.py`) or Gunicorn (`Procfile`).

---

## Project Structure

```text
.
├── api/
│   └── index.py               # Vercel serverless entrypoint exporting Flask `app`
├── models/
│   ├── efficientnetb0_final.h5
│   ├── custom_cnn_final.h5
│   ├── *_eval_results.json    # Recorded evaluation metrics
│   ├── *_confusion_matrix.png # Confusion matrices
│   ├── *_roc_curve.png        # ROC curves
│   └── *_curves.png           # Training/validation curves
├── src/
│   ├── config.py              # Model hyperparameters, paths, and benchmark table
│   ├── paths.py               # Root-relative & serverless path/env resolution
│   ├── preprocess.py          # Image preprocessing pipeline
│   ├── model_transfer.py      # Transfer learning architectures
│   ├── model_custom_cnn.py    # Custom CNN architecture
│   ├── train.py               # Two-phase training pipeline
│   ├── evaluate.py            # Test-set evaluation & plotting
│   └── gradcam.py             # Grad-CAM heatmap generation
├── static/                    # Frontend CSS/JS assets & transient upload folder
├── templates/                 # Flask Jinja2 HTML templates
├── app.py                     # Flask application & REST endpoints
├── inference.py               # Model caching, face framing, prediction & Grad-CAM
├── requirements.txt           # Python dependencies
├── Procfile                   # Gunicorn production command
├── vercel.json                # Vercel Fluid Compute & function exclusions
├── .env.example               # Example environment configuration
├── .python-version            # Python 3.12 pin
├── .vercelignore              # Files excluded from Vercel builds
└── .gitignore                 # Excludes .venv, dataset/, .env*, and *.keras files
```

---

## Environment Variables (`.env.example`)

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Local Flask server bind host |
| `PORT` | `5001` | Local Flask server port |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode |
| `SECRET_KEY` | `deepfake-detector-dev-key` | Flask session secret key |
| `APP_ENV` | `local` | Environment label (`vercel-serverless` on Vercel) |
| `DEEPFAKE_DEFAULT_MODEL` | `efficientnetb0` | Default model used for `/api/predict` |
| `DEEPFAKE_MAX_UPLOAD_MB` | `10` | Maximum allowed image upload size (MB) |
| `DEEPFAKE_MODELS_DIR` | `./models` | Override path to saved models |
| `DEEPFAKE_DATASET_DIR` | `./dataset` | Override path to `train`/`valid`/`test` dataset splits |
| `DEEPFAKE_UPLOAD_DIR` | `./static/uploads` | Upload directory (defaults to `/tmp/deepfake_uploads` in serverless) |

---

## Local Setup & Usage

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/SriramYella/deepfake-image-detector.git
cd deepfake-image-detector

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment (optional)

```bash
cp .env.example .env
```

### 3. Run the Flask server locally

```bash
python app.py
```

Or with Gunicorn (Linux/macOS):

```bash
gunicorn app:app --bind 0.0.0.0:5001 --workers 1 --threads 4 --timeout 120
```

### 4. Training & evaluation (optional)

Place your dataset under `dataset/train`, `dataset/valid`, and `dataset/test` (with `Real` and `Fake` class subdirectories), then trigger training/evaluation via the UI (`/train-page`, `/evaluate-page`) or `src/train.py` and `src/evaluate.py`.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Forensic DeepFake Detector UI |
| `POST` | `/api/predict` (or `/predict`) | Multipart image (`image`) + optional `model_name`; returns `label`, `confidence`, `raw_score`, `gradcam_b64`, `original_b64`, and `response_time_ms` |
| `GET` | `/api/health` (or `/health`) | Runtime health, loaded models, and available weights |
| `GET` | `/api/dataset-status` | Dataset split availability (`train`/`valid`/`test`) |
| `GET` | `/api/model-comparison` | Benchmark metrics and available trained weights |
| `GET` | `/api/model-files` | List available model artifacts |
| `POST` | `/api/train` | Start model training job (local environment) |
| `GET` | `/api/train-status` | Poll training job progress |
| `POST` | `/api/evaluate` | Evaluate a trained model on `dataset/test` |
| `GET` | `/history` / `POST /clear-history` | Session prediction history |

---

## Deployment on Vercel

Configured via `vercel.json`, `api/index.py`, `requirements.txt`, `.python-version` (`3.12`), and `.vercelignore`:
- `fluid: true` with `maxDuration: 300` seconds on `app.py`.
- `excludeFiles` in `vercel.json` excludes `dataset/**`, `.venv/**`, `**/__pycache__/**`, and `models/*.keras` so deployment bundles stay compact using the portable `.h5` weights.
