# Arabizi AI — Lebanese Transliteration Demo

**American University of Beirut (AUB) | CMPS 364 — Advanced Machine Learning**  
**Authors:** Saad El Hassan and Ayman Kacan

## Overview

Arabizi AI is a local web application that converts Lebanese Arabizi (Arabic written using Latin letters and digits) into Arabic script. It provides an interactive demonstration of the project's trained ATAR-BiLSTM model, which uses cross-dialect transfer learning from Jordanian ATAR data to Lebanese Arabizi. The application performs inference using saved model weights; no retraining or external AI service is required.

## Features

- Arabizi text input with a 300-character limit and character counter.
- Arabic output displayed right-to-left, with copy and clear controls.
- Example inputs, loading indicator and error messages.
- Automatic backend/model status checks every five seconds.
- Backend inference time displayed in milliseconds.
- Responsive layout and reference validation metrics.
- Real neural model predictions, rather than a hardcoded dictionary.

## Architecture

```mermaid
flowchart TD
    A[React / Vite frontend] -->|POST /api/transliterate| B[FastAPI backend]
    B --> C[Word extraction and normalization]
    C --> D[Character encoding and batching]
    D --> E[Trained ATAR-BiLSTM / PyTorch CPU]
    E --> F[Beam search and character decoding]
    F --> G[Reconstruct text]
    G -->|JSON response| A
```

The frontend runs on port 5173 and the backend on port 8000. FastAPI loads the checkpoint at startup and caches the model in memory. The inference engine extracts Latin-letter/digit/apostrophe sequences containing letters, lowercases and normalizes them (Unicode NFC), maps characters to the saved vocabulary and batches the words. The attention-based recurrent encoder-decoder generates Arabic character sequences using beam search. Predictions are inserted back into the original text, retaining intervening whitespace, punctuation and standalone numeric sequences. Each word is processed independently; batching does not provide sentence context.

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | React, Vite, JavaScript, CSS, Lucide React |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Inference | PyTorch (CPU), ATAR-BiLSTM |
| Communication | HTTP / JSON, REST-style API |
| Version control | Git and GitHub |

## Directory structure

```text
lebanese-arabizi-transliteration/
└── Demo/
    ├── README.md
    ├── frontend/
    │   ├── package.json
    │   └── src/
    │       ├── App.jsx
    │       ├── App.css
    │       └── index.css
    ├── backend/
    │   ├── main.py
    │   ├── inference.py
    │   └── requirements.txt
    └── models/
        └── bilstm/
            ├── model.pt
            └── selection.txt
```

`App.jsx` manages the interface and API requests. `main.py` defines API endpoints and startup loading. `inference.py` implements the model architecture, checkpoint loading, preprocessing, decoding and sentence reconstruction. `selection.txt` records the selected configuration and validation metrics; it is not required at runtime.

## Local setup (Windows PowerShell)

### Prerequisites

Install Git, Node.js (`^20.19.0` or `>=22.12.0`), npm, and Python 3.12. See the [project README](../README.md) for the benchmark and data.

### 1. Prepare the checkpoint

From the repository root, create the directory if needed:

```powershell
New-Item -ItemType Directory -Force Demo\models\bilstm
```

Open the [M2 Kaggle outputs](https://www.kaggle.com/code/aymankassan/m2-atar-lstm-bilstm/output), version 1, and look for `atar_lstm_v1/atar_bilstm/lebanese/final/model.pt`. If the saved file is unavailable, run the [M2 source notebook](../benchmarks/notebooks/m2-atar-lstm-bilstm.ipynb) with the frozen corpus and use the checkpoint it writes at that path. Place the checkpoint at `Demo/models/bilstm/model.pt`. The original supplied file `model.pt.zip` is itself a PyTorch serialized ZIP-format checkpoint: rename it to `model.pt` without extracting it. Use only a trusted checkpoint supplied by the project team. Model weights are kept outside Git; cloning the repository alone does not provide them.

### 2. Start the backend

From the repository root:

```powershell
cd Demo\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
Test-Path ..\models\bilstm\model.pt
python -m uvicorn main:app --reload --port 8000
```

The path check should return `True`. Wait for `Application startup complete`. The [CPU dependency manifest](backend/requirements-cpu.txt) pins the runtime used for the Python 3.12 interface check. Transformers is not required by the current inference engine.

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

### 3. Start the frontend

Open a second terminal at the repository root:

```powershell
cd Demo\frontend
npm ci
npm run dev
```

Open http://localhost:5173. Keep both terminals running. The interface should display **ATAR-BiLSTM** and **Model ready**. If Vite uses another port, update the backend CORS allowlist or restart Vite on port 5173.

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Backend welcome message |
| GET | `/api/health` | Backend and loaded model status |
| POST | `/api/transliterate` | Generate Arabic-script predictions |
| GET | `/docs` | Interactive Swagger UI |

Example health response:

```json
{"status":"online","model":"ATAR-BiLSTM","model_loaded":true}
```

Example transliteration request:

```json
{"text":"ana ba7eb lebnen"}
```

Illustrative response (timing varies by machine and input):

```json
{
  "input": "ana ba7eb lebnen",
  "output": "أنا بحب لبنان",
  "model": "ATAR-BiLSTM",
  "inference_time_ms": 100.0
}
```

Input must contain 1–300 characters. Whitespace-only requests return HTTP 400; schema validation failures return HTTP 422. The measured time covers backend transliteration, not total browser/network latency.

## Integrated model and evaluation

The deployed model is the selected ATAR-BiLSTM checkpoint. Its saved configuration and vocabularies are restored with the weights, and inference runs in evaluation mode on CPU.

| Setting / metric | Value |
| --- | ---: |
| Trainable model parameters (reported) | 1,882,413 |
| ATAR epoch | 8 |
| Lebanese epoch | 6 |
| Beam size | 4 |
| Maximum generated characters per word | 32 |
| Validation examples | 281 |
| Exact match | 44.13% (124/281) |
| Character error rate (CER) | 18.16% (231/1,272) |

Source: supplied `selection.txt`. Exact match is the proportion of predictions identical to their references; CER is the total character edit distance divided by the total number of reference characters. These are selected-model **validation** results, not final test-set scores or live measurements from the interface. The demo does not rerun evaluation when it starts.

## Testing and troubleshooting

| Check | Expected behavior |
| --- | --- |
| Open `/api/health` | Model loaded is true |
| Enter `ana ba7eb lebnen` | Arabic prediction appears |
| Enter `123!` | Standalone number and punctuation remain unchanged |
| Clear or copy | Input/output reset or output copied |
| Stop backend | Interface reports disconnected after a health check |
| Empty input | Transliterate button disabled |

The developer confirmed that the integrated interface runs successfully locally. The table above is a reproducible smoke-test checklist, not a claim that every case was independently tested on every platform.

If startup fails with `FileNotFoundError`, verify the exact checkpoint path and filename (enable file extensions in Windows Explorer). If the frontend reports disconnected, check that Uvicorn is running on port 8000 and Vite on port 5173. If imports fail, activate the backend virtual environment and install the dependencies there.

## Limitations and future work

- Word-level inference does not resolve ambiguity using surrounding sentence context.
- Predictions may contain spelling errors; Arabizi has no single standardized spelling.
- English/code-switched words are not automatically detected and may be transliterated incorrectly.
- The 300-character input limit and 32-character decoding cap are demo constraints.
- The interface currently supports one active model. Additional model adapters and a comparison interface can be added later.
- This is a local academic prototype, not a production deployment with authentication, monitoring or public hosting.

## Version control

Commit the frontend and backend source, dependency manifests and this README. Exclude `.venv/`, `node_modules/`, `__pycache__/`, `dist/` and trained model weights. Share the checkpoint separately through an approved project channel.

## Acknowledgment

Developed as part of the CMPS 364 Advanced Machine Learning project at the American University of Beirut.
