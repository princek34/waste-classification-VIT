# Waste Classifier System (ResNet50 + ViT Ensemble)

A full-stack, deployable AI web application that classifies waste images into four categories (**e-waste, metal, organic, plastic**) using a **weighted soft-voting ensemble** of **ResNet50 (CNN)** and **Vision Transformer (ViT-B/16)**.

The entire user experience—**Classify**, **Analytics Dashboard**, **Prediction History**, **Model Lab**, **Camera Scan**, **PWA Install**, **Portfolio iframe Embed**, and **Beta Tester Feedback**—is served from a **single unified Render Web Service URL** (Express 5 + built React 19 frontend) backed by MongoDB Atlas and a lean FastAPI + ONNX Runtime ML service.

## Architecture

```text
Browser / Mobile PWA / Portfolio iframe
                │
                ▼
  waste-classifier-web (Single URL — Render / Local)
  ├── React 19 + Vite PWA (Classify, Dashboard, History, Models)
  ├── Express 5 API (/api/predict, /api/stats, /api/history, /api/benchmark, /api/wake)
  └── MongoDB Atlas (predictions, ensemble breakdown, tester feedback)
                │
                ▼
  waste-classifier-ml (FastAPI + ONNX Runtime / PyTorch fallback)
  ├── ResNet50 (CNN, INT8 ONNX or FP32 PyTorch)
  ├── ViT-B/16 (Transformer, INT8 ONNX or FP32 PyTorch)
  └── Weighted Soft-Voting Ensemble (ensemble.py)
```

## Key Features

- **True Dual-Model Weighted Soft-Voting:** Both loaded models contribute proportionally to their validation Macro F1 weights (`ResNet50 = 0.9611`, `ViT-B/16 = 0.9531`), with optional temperature scaling (`RESNET_TEMP`, `VIT_TEMP`).
- **Unified Single-URL Deployment:** Root multi-stage `Dockerfile` builds `client/` and serves it directly from Express—no more missing Dashboard/History/Models tabs or cross-origin CORS issues on Render.
- **Analytics Dashboard:** Aggregated MongoDB KPIs (`$facet` pipeline with no 1,000-doc cap), accurate dual-model agreement rate (`N/A` in single-model mode), tester accuracy, class distribution, active-model average confidence, zero-filled 7-day calendar activity, and live per-class F1 radar.
- **Camera & Client-Side Compression:** Mobile rear camera capture (`capture="environment"`) + transparent PNG-to-white compositing & 512px resize before upload.
- **Human-in-the-Loop Feedback:** One-tap **Correct / Wrong** ratings saved to MongoDB (including out-of-distribution categories: `paper`, `glass`, `cardboard`, `other`).
- **Security & Reliability:** Protected `DELETE /api/history` (`ADMIN_API_KEY`), ObjectId validation, memory-safe sliding-window rate limiting, SHA-256 verification for downloaded ONNX models, EXIF orientation fix, network-first Service Worker (`sw.js`), and automated GitHub Actions CI.

## Model Results (1,473 Held-Out Test Images)

| Model | Architecture | Reference Accuracy | Macro F1 | Default Ensemble Weight |
|---|---|---|---|---|
| **ResNet50** | CNN (`torchvision` ResNet50, 224×224) | 95.99% | 0.9611 | 50.2% |
| **ViT-B/16** | Transformer (`timm` `vit_base_patch16_224`, 224×224) | 95.18% | 0.9531 | 49.8% |

> **Note:** `resnet50_best.pth` is included in this repository. To run both models simultaneously in production, export `vit_best.pth` via `ml-service/export_onnx.py` (or the GitHub Actions workflow with `vit_pth_url`) and set `VIT_MODEL_URL` on `waste-classifier-ml`.

## Project Structure

```text
waste-classification-VIT/
├── Dockerfile                  # Unified multi-stage build (React PWA + Express API)
├── render.yaml                 # Render Blueprint (waste-classifier-ml + waste-classifier-web)
├── .github/workflows/
│   ├── ci.yml                  # Automated push/PR checks (pytest, node --check, oxlint, vite build)
│   └── export-onnx.yml         # Exports ResNet50 + optional ViT INT8 ONNX & SHA-256 manifest
├── client/                     # React 19 + Vite PWA Dashboard
├── server/                     # Express 5 API + MongoDB Atlas models
└── ml-service/                 # FastAPI inference engine + weighted soft-vote ensemble
    ├── ensemble.py             # Preprocessing (EXIF/RGBA) + weighted soft-voting logic
    ├── main.py                 # API endpoints (/predict, /health, /benchmark, /config)
    ├── onnx_runner.py          # Low-memory ONNX Runtime wrapper
    ├── export_onnx.py          # ONNX export + parity verification + SHA-256 manifest
    ├── classes.json
    └── tests/test_ensemble.py  # Unit tests
```

## Local Development

### 1. ML Service (port 8000)
```bash
cd ml-service
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```
Place `vit_best.pth` alongside `resnet50_best.pth` to run full dual-model local inference.

### 2. Unified Backend + Frontend

**Dev mode (hot reload):**
```bash
cd server
npm install
cp .env.example .env   # set MONGO_URI and ML_URL=http://127.0.0.1:8000
npm start
```
```bash
cd client
npm install
npm run dev            # http://localhost:5173
```

**Production preview (single URL on port 5000):**
```bash
cd client && npm run build
cd ../server && npm start   # serves full Dashboard + API on http://localhost:5000
```

## Running Tests & Checks

```bash
cd ml-service && python -m unittest discover -s tests -v
cd server && npm test
cd client && npm run lint && npm run build
```

## API Endpoints

**Unified Server (`waste-classifier-web`):**
- `POST /api/predict` — Runs ML ensemble, saves prediction to MongoDB
- `PATCH /api/predictions/:id/feedback` — Stores beta tester feedback
- `GET /api/history` — Recent predictions (`?limit=100`)
- `DELETE /api/history` — Clears history (requires `x-admin-key` header in production)
- `GET /api/stats` — Aggregated MongoDB KPIs & 7-day calendar timeline
- `GET /api/benchmark` — Live model status, runtime, weights & reference metrics
- `GET /api/wake` — Wakes sleeping ML service and reports loaded models
- `GET /api/health` — API/DB/frontend readiness check

**ML Service (`waste-classifier-ml`):**
- `POST /predict` — Returns `ensemble` weighted soft-vote + individual model `results`
- `GET /health`, `GET /benchmark`, `GET /config`

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact Render Blueprint setup (single unified Dashboard URL + ML service + enabling dual-model ViT ONNX).

## Author

Prince Kumar — B.Tech CSE (AI/ML), Gulzar Group of Institutions, Ludhiana  
GitHub: `princek34`
