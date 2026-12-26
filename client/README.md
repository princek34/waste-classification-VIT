# WasteAI Frontend (React 19 + Vite PWA)

This package contains the full interactive web UI:

- **Classify** — drag-and-drop / mobile camera capture, transparent PNG-to-white compression, weighted soft-vote ensemble verdict, side-by-side ResNet50 & ViT probability bars, recycling tips, and MongoDB beta feedback
- **Dashboard** — live MongoDB KPIs, dual-model agreement rate, tester accuracy, class distribution, active-model confidence, 7-day calendar activity, and per-class F1 radar
- **History** — filterable prediction log with ensemble/model votes and protected clear button
- **Models** — live runtime status, quantization info, Macro F1 weights, and weighted soft-vote formula

## Commands

```bash
npm install
npm run dev     # local dev server (calls http://localhost:5000/api)
npm run lint    # oxlint
npm run build   # production build (uses same-origin /api by default)
```

For full project setup and Render deployment, see the root [README.md](../README.md) and [DEPLOYMENT.md](../DEPLOYMENT.md).
