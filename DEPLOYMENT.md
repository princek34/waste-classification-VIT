# Deployment Guide — Waste Classifier (Render + Vercel PWA + Portfolio)

> **Security First:** An earlier commit included `server/.env` with MongoDB credentials. That file is now removed from tracking and ignored, **but you MUST rotate the MongoDB Atlas user password** in MongoDB Atlas (*Database Access → Edit User*) before deploying.

---

## Architecture (Free Tier Friendly)

```
React 19 PWA (Vercel Free)  ──▶  Express 5 API (Render Free)  ──▶  FastAPI + ONNX Runtime (Render Free)
                                         │
                                   MongoDB Atlas (Free)
                                 (history + tester feedback)
```

- **Why ONNX Runtime on Render?** Free Render services have **512 MB RAM**. Quantized `resnet50_best_int8.onnx` is **~24 MB** (no PyTorch needed in the container), keeping runtime memory around 120–180 MB.
- **Single or Dual Model:** `ml-service/main.py` automatically loads whichever models are present (`resnet50` only or both `resnet50` + `vit`) without crashing if `vit_best` is missing.

---

## 1. Export Quantized ONNX Model (One-Time)

Run locally or in Google Colab with `ml-service/resnet50_best.pth` (and optional `vit_best.pth`):

```bash
cd ml-service
pip install -r requirements.txt
python export_onnx.py
```

Upload `resnet50_best_int8.onnx` (and optionally `vit_best_int8.onnx`) to a **GitHub Release** on this repo or a public **Hugging Face Hub** model repo. Copy the direct URL:
- GitHub Release: `https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best_int8.onnx`
- Hugging Face: `https://huggingface.co/<user>/<repo>/resolve/main/resnet50_best_int8.onnx`

---

## 2. Deploy Backend Services on Render

1. Open [render.com](https://render.com) → **New +** → **Blueprint** → select `princek34/waste-classification-VIT`.
2. Render reads `render.yaml` and creates two free Docker web services:
   - `waste-classifier-ml` (rootDir: `ml-service`)
   - `waste-classifier-api` (rootDir: `server`)
3. Set the required environment variables:
   - On `waste-classifier-ml`:
     - `RESNET_MODEL_URL` = direct download URL of `resnet50_best_int8.onnx`
     - `VIT_MODEL_URL` = *(optional)* direct URL of `vit_best_int8.onnx`
   - On `waste-classifier-api`:
     - `MONGO_URI` = your **new rotated** MongoDB Atlas connection string
     - `ML_URL` = `https://<your-ml-service>.onrender.com`
     - `ALLOWED_ORIGINS` = `https://<your-vercel-app>.vercel.app,https://<your-portfolio>.com,http://localhost:5173`
4. Verify:
   - `https://<your-ml-service>.onrender.com/health` → shows loaded models
   - `https://<your-api-service>.onrender.com/api/health` → `{"status":"ok","dbConnected":true}`

---

## 3. Deploy Installable PWA on Vercel

1. Open [vercel.com](https://vercel.com) → **Add New Project** → import `princek34/waste-classification-VIT`.
2. Set **Root Directory** to `client`.
3. Add Environment Variable:
   - `VITE_API_BASE_URL` = `https://<your-api-service>.onrender.com/api`
4. Deploy! Add the live Vercel URL to `ALLOWED_ORIGINS` on `waste-classifier-api`.

**Installing as an App:**
- **Android (Chrome):** Tap *Install App* or menu (⋮) → *Install app*.
- **iOS (Safari):** Tap *Share* → *Add to Home Screen*.

---

## 4. Embed on Your Portfolio Website

```html
<iframe
  src="https://<your-vercel-app>.vercel.app/?embed=true"
  title="Waste Classifier AI"
  allow="camera"
  style="width:100%; max-width:860px; height:680px; border:0; border-radius:12px;"
></iframe>
```

---

## 5. Beta Testing Feedback

Every prediction card now includes **Correct / Wrong** buttons (`PATCH /api/predictions/:id/feedback`). Tester corrections are saved right inside MongoDB and show up as the **Tester accuracy** KPI on the Dashboard and in the History table.

---

## 6. Optional — Wrap as Android `.apk` (Capacitor)

```bash
cd client
npm install @capacitor/core @capacitor/cli @capacitor/android
npx cap init WasteAI com.princekumar.wasteai --web-dir dist
npm run build
npx cap add android
npx cap copy
npx cap open android
```
