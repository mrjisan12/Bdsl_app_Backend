# BdSL Connect — FastAPI Backend

FastAPI inference and sign-lookup backend for **BdSL Connect**, powered by a trained **Video Swin Transformer (`swin3d_t`)** model covering **102 Bengali Sign Language (BdSLW102)** words.

---

## Features

### 1. Sign-to-Text Recognition (Video Swin Transformer)
- **Clip & Upload Prediction**: Accepts recorded video uploads (`POST /api/v1/predict/video`) or sampled JPEG camera frame batches (`POST /api/v1/predict/frames`).
- **Live Streaming WebSocket**: `WS /api/v1/ws/live` maintains a thread-safe rolling 32-frame buffer (`LiveFrameSession`) for continuous sign recognition.
- **Phone-Camera Preprocessing**: Preserves aspect ratio (`224×224` fit+pad) for portrait mobile frames while keeping the exact `246×246 → 224×224` crop for landscape videos (`(frames / 127.5) - 1.0`).
- **Active-Window Trimming & Quality Gating**: Trims leading/trailing idle frames, measures inter-frame motion energy (`MIN_MEAN_MOTION`, `MIN_PEAK_MOTION`), and evaluates confidence + top-1/top-2 margin (`is_confident`) so stationary/ambiguous clips are flagged cleanly instead of outputting false guesses.

### 2. Speech / Text-to-Sign Lookup (`102` Words)
- **Supported Word Directory**: `GET /api/v1/signs` returns all 102 canonical sign videos served from `/static/sign_videos/<word>.mp4`.
- **Bengali Phonetic, Synonym & Alias Matching**: `GET /api/v1/signs/search?q=...` and `POST /api/v1/signs/lookup` handle:
  - Unicode NFC + Bengali nukta normalization (`ড়`, `ঢ়`, `য়`)
  - Common inflectional suffix stripping (`-র`, `-ের`, `-য়ের`, `-কে`, `-তে`, `-টা`, `-টি`, `-গুলো`, `-গুলি`)
  - Over 400 same-meaning Bangla, Banglish, and English aliases (e.g., `korbani eid` / `kurbani eid` / `কুরবানি ঈদ` → `কোরবানি ঈদ`, `জল` → `পানি`, `আব্বা` → `বাবা`)
  - Strict out-of-directory rejection (`found: false`, `match: null`) with nearest fallback `suggestions`

---

## Project Structure

```text
Backend/
├── app/
│   ├── main.py              # FastAPI app, REST routes, WebSocket & static mounting
│   ├── predictor.py         # VideoSwinPredictionService, motion/quality gating & LRU lookup cache
│   ├── schemas.py           # Pydantic request/response models
│   ├── sign_matcher.py      # Bengali phonetic, synonym & fuzzy sign matcher
│   ├── modeling/
│   │   └── video_swin.py    # VideoSwinClassifier (torchvision swin3d_t)
│   ├── artifacts/
│   │   ├── bdslw102_raw_splits.json
│   │   └── best_model.pt    # Trained checkpoint (excluded from git; see Setup below)
│   └── static/
│       └── sign_videos/     # 102 reference .mp4 sign videos
├── tests/
│   ├── test_predictor_logic.py
│   └── test_sign_matcher.py
├── requirements.txt
└── run_backend.ps1
```

---

## Prerequisites

- Python 3.10+ (tested on Python 3.13)
- Trained model weights file `app/artifacts/best_model.pt` (`~334 MB`, excluded in `.gitignore` due to GitHub's 100 MB file limit — copy it into `app/artifacts/` before starting the server)

---

## How to Run

### Windows (PowerShell)

```powershell
cd Backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place best_model.pt inside Backend/app/artifacts/best_model.pt, then run:
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run the included helper script:

```powershell
.\Backend\run_backend.ps1
```

### Linux / macOS

```bash
cd Backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify the server is healthy:

- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Server health, device (`CPU`/`CUDA`), label & video counts |
| `GET` | `/api/v1/labels` | List all 102 class IDs and Bengali gloss labels |
| `POST` | `/api/v1/predict/video` | Predict sign from an uploaded video file |
| `POST` | `/api/v1/predict/frames` | Predict sign from uploaded camera frame images |
| `WS` | `/api/v1/ws/live` | Real-time streaming camera frame prediction |
| `GET` | `/api/v1/signs` | List all 102 supported sign video entries |
| `GET` | `/api/v1/signs/search?q=` | Search sign video by Bengali, Banglish, or English word |
| `POST` | `/api/v1/signs/lookup` | JSON body lookup (`{"text": "..."}`) |

---

## Running Tests

```powershell
cd Backend
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
