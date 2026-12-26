import "dotenv/config";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import cors from "cors";
import multer from "multer";
import mongoose from "mongoose";
import Prediction from "./models/Prediction.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.set("trust proxy", 1);

const PORT = Number(process.env.PORT || 5000);
const ML_URL = (process.env.ML_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const RATE_LIMIT_PER_MIN = Number(process.env.RATE_LIMIT_PER_MIN || 60);
const ADMIN_API_KEY = (process.env.ADMIN_API_KEY || "").trim();
const IS_PROD = process.env.NODE_ENV === "production";

const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const ALLOWED_CLASSES = new Set([...CLASSES, "paper", "glass", "cardboard", "other"]);
const DEFAULT_WEIGHTS = { resnet50: 0.9611, vit: 0.9531 };

const FALLBACK_BENCHMARK = {
  test_split_size: 1473,
  classes: CLASSES,
  ensemble_method: "weighted_soft_vote",
  ensemble_active: false,
  ml_reachable: false,
  models: {
    resnet50: {
      display_name: "ResNet50",
      architecture: "CNN (torchvision ResNet50, 224x224)",
      test_accuracy: 0.9599,
      test_macro_f1: 0.9611,
      per_class_f1: [0.9779, 0.9568, 0.9661, 0.9436],
      loaded: false,
      configured_weight: 0.9611,
      normalized_weight: 0,
    },
    vit: {
      display_name: "ViT-B/16",
      architecture: "Transformer (timm vit_base_patch16_224, 224x224)",
      test_accuracy: 0.9518,
      test_macro_f1: 0.9531,
      per_class_f1: [0.9755, 0.9415, 0.9631, 0.9321],
      loaded: false,
      configured_weight: 0.9531,
      normalized_weight: 0,
    },
  },
};

// Locate built React frontend if served from this Express service (unified Render deploy)
const FRONTEND_CANDIDATES = [
  path.join(__dirname, "public"),
  path.join(__dirname, "..", "client", "dist"),
];
const FRONTEND_DIR =
  FRONTEND_CANDIDATES.find((dir) => fs.existsSync(path.join(dir, "index.html"))) || null;

// Basic security headers (keeps framing allowed for portfolio ?embed=true iframe)
app.use((_req, res, next) => {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  next();
});

const rawOrigins = (process.env.ALLOWED_ORIGINS || "*").trim();
if (IS_PROD && rawOrigins === "*" && !FRONTEND_DIR) {
  console.warn("WARNING: ALLOWED_ORIGINS is '*' in production. Set explicit origins for security.");
}
const corsOptions =
  rawOrigins === "*"
    ? { origin: "*" }
    : {
        origin: rawOrigins
          .split(",")
          .map((o) => o.trim())
          .filter(Boolean),
      };

app.use(cors(corsOptions));
app.use(express.json({ limit: "256kb" }));

// Sliding-window rate limiter with periodic eviction to prevent unbounded memory growth
const WINDOW_MS = 60_000;
const rateBuckets = new Map();
const pruneTimer = setInterval(() => {
  const cutoff = Date.now() - WINDOW_MS;
  for (const [key, list] of rateBuckets.entries()) {
    const active = list.filter((t) => t > cutoff);
    if (active.length === 0) rateBuckets.delete(key);
    else rateBuckets.set(key, active);
  }
}, 5 * 60_000);
if (pruneTimer.unref) pruneTimer.unref();

function makeRateLimiter(maxPerMin) {
  return (req, res, next) => {
    if (maxPerMin <= 0) return next();
    const ip = req.ip || req.socket.remoteAddress || "unknown";
    const key = `${req.path}:${ip}`;
    const now = Date.now();
    const list = (rateBuckets.get(key) || []).filter((t) => now - t < WINDOW_MS);
    if (list.length >= maxPerMin) {
      return res.status(429).json({
        error: `Too many requests (${maxPerMin}/min). Please wait a moment.`,
      });
    }
    list.push(now);
    rateBuckets.set(key, list);
    next();
  };
}

const predictLimiter = makeRateLimiter(RATE_LIMIT_PER_MIN);
const readLimiter = makeRateLimiter(Math.max(RATE_LIMIT_PER_MIN * 3, 120));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (file.mimetype && file.mimetype.startsWith("image/")) {
      cb(null, true);
    } else {
      cb(new Error("Only image files (JPG, PNG, WebP) are allowed."));
    }
  },
});

const isDbReady = () => mongoose.connection.readyState === 1;

/**
 * Compute weighted soft-voting ensemble for legacy documents lacking a stored ensemble object.
 */
function computeEnsembleFromResults(results = []) {
  if (!results.length) return null;
  let totalW = 0;
  const rawW = {};
  for (const r of results) {
    const w = Number(DEFAULT_WEIGHTS[r.model] ?? r.test_macro_f1 ?? 1);
    rawW[r.model] = w > 0 ? w : 1;
    totalW += rawW[r.model];
  }
  const combined = Object.fromEntries(CLASSES.map((c) => [c, 0]));
  const weightsUsed = {};
  const contributions = {};
  for (const r of results) {
    const w = rawW[r.model] / totalW;
    weightsUsed[r.model] = Number(w.toFixed(4));
    for (const c of CLASSES) {
      combined[c] += w * Number(r.probabilities?.[c] || 0);
    }
    contributions[r.model] = {
      label: r.label,
      confidence: Number((r.confidence || 0).toFixed(6)),
      weight: Number(w.toFixed(4)),
    };
  }
  const sum = Object.values(combined).reduce((a, b) => a + b, 0) || 1;
  for (const c of CLASSES) combined[c] /= sum;

  let winner = CLASSES[0];
  for (const c of CLASSES) {
    if (combined[c] > combined[winner]) winner = c;
  }
  for (const r of results) {
    const w = rawW[r.model] / totalW;
    contributions[r.model].weighted_vote_for_winner = Number(
      (w * Number(r.probabilities?.[winner] || 0)).toFixed(4)
    );
  }
  const singleModel = results.length === 1;
  const agree = singleModel ? null : new Set(results.map((r) => r.label)).size === 1;

  return {
    model: "ensemble",
    method: singleModel ? "single_model" : "weighted_soft_vote",
    label: winner,
    confidence: combined[winner],
    probabilities: combined,
    weights_used: weightsUsed,
    contributions,
    agree,
    single_model: singleModel,
    models_used: results.map((r) => r.model),
  };
}

function normalizePredictionDoc(doc) {
  const results = Array.isArray(doc.results) ? doc.results : [];
  const singleModel =
    typeof doc.singleModel === "boolean" ? doc.singleModel : results.length <= 1;
  const ensemble = doc.ensemble || computeEnsembleFromResults(results);
  const agree = singleModel
    ? null
    : typeof doc.agree === "boolean"
      ? doc.agree
      : ensemble?.agree ?? null;
  return {
    ...doc,
    results,
    ensemble,
    singleModel,
    agree,
  };
}

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    dbConnected: isDbReady(),
    frontendServed: Boolean(FRONTEND_DIR),
    mlUrlConfigured: Boolean(process.env.ML_URL),
    adminDeleteProtected: Boolean(ADMIN_API_KEY) || IS_PROD,
  });
});

// Wakes the sleeping ML service and reports live loaded models/ensemble readiness
app.get("/api/wake", readLimiter, async (_req, res) => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 15_000);
  try {
    const mlRes = await fetch(`${ML_URL}/health`, { signal: controller.signal });
    const mlData = mlRes.ok ? await mlRes.json() : null;
    res.json({
      status: mlRes.ok ? "ok" : "ml_unavailable",
      dbConnected: isDbReady(),
      mlConnected: mlRes.ok,
      ml: mlData,
    });
  } catch {
    res.json({
      status: "ml_waking",
      dbConnected: isDbReady(),
      mlConnected: false,
      ml: null,
    });
  } finally {
    clearTimeout(timer);
  }
});

// Live benchmark & runtime metadata from ML service with graceful fallback
app.get("/api/benchmark", readLimiter, async (_req, res) => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);
  try {
    const mlRes = await fetch(`${ML_URL}/benchmark`, { signal: controller.signal });
    if (mlRes.ok) {
      const data = await mlRes.json();
      return res.json({ ...data, ml_reachable: true });
    }
  } catch {
    // Fall back to static reference metrics while ML service wakes
  } finally {
    clearTimeout(timer);
  }
  return res.json(FALLBACK_BENCHMARK);
});

app.post("/api/predict", predictLimiter, upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded." });

    const form = new FormData();
    form.append(
      "file",
      new Blob([req.file.buffer], { type: req.file.mimetype }),
      req.file.originalname || "upload.jpg"
    );

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 60_000);
    let mlRes;
    try {
      mlRes = await fetch(`${ML_URL}/predict`, {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    if (!mlRes.ok) {
      const text = await mlRes.text().catch(() => "");
      console.error("ML service returned error:", mlRes.status, text);
      return res.status(502).json({
        error: "ML service error. If running on Render Free Tier, wait ~30s and retry.",
      });
    }

    const result = await mlRes.json();
    const results = Array.isArray(result.results) ? result.results : [];
    const singleModel = Boolean(result.single_model ?? results.length <= 1);
    const ensemble = result.ensemble || computeEnsembleFromResults(results);
    const agree = singleModel
      ? null
      : typeof result.agree === "boolean"
        ? result.agree
        : ensemble?.agree ?? null;

    const payload = {
      filename: (req.file.originalname || "camera-capture.jpg").slice(0, 200),
      results,
      ensemble,
      agree,
      singleModel,
    };

    if (isDbReady()) {
      const saved = await Prediction.create(payload);
      return res.json(saved);
    }
    return res.json({ _id: null, createdAt: new Date().toISOString(), ...payload });
  } catch (err) {
    if (err.name === "AbortError") {
      return res.status(504).json({
        error: "ML service timed out while waking up. Please retry in a few seconds.",
      });
    }
    console.error(err);
    res.status(500).json({ error: err.message || "Prediction failed." });
  }
});

// Beta-testing feedback endpoint with ObjectId validation
app.patch("/api/predictions/:id/feedback", predictLimiter, async (req, res) => {
  try {
    if (!isDbReady()) {
      return res.status(503).json({ error: "Database unavailable for feedback storage." });
    }
    if (!mongoose.isValidObjectId(req.params.id)) {
      return res.status(400).json({ error: "Invalid prediction ID." });
    }
    const { isCorrect, actualLabel, comment } = req.body || {};
    if (typeof isCorrect !== "boolean") {
      return res.status(400).json({ error: "isCorrect boolean is required." });
    }
    const normalizedLabel =
      actualLabel && typeof actualLabel === "string"
        ? actualLabel.trim().toLowerCase()
        : null;
    if (normalizedLabel && !ALLOWED_CLASSES.has(normalizedLabel)) {
      return res.status(400).json({ error: `Unsupported label: ${normalizedLabel}` });
    }

    const updated = await Prediction.findByIdAndUpdate(
      req.params.id,
      {
        $set: {
          feedback: {
            isCorrect,
            actualLabel: normalizedLabel,
            comment: typeof comment === "string" ? comment.trim().slice(0, 300) : null,
            submittedAt: new Date(),
          },
        },
      },
      { new: true }
    );
    if (!updated) return res.status(404).json({ error: "Prediction not found." });
    res.json({ ok: true, feedback: updated.feedback });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not save feedback." });
  }
});

app.get("/api/history", readLimiter, async (req, res) => {
  try {
    if (!isDbReady()) return res.json([]);
    const limit = Math.min(Math.max(Number(req.query.limit) || 100, 1), 250);
    const items = await Prediction.find({ results: { $exists: true, $ne: [] } })
      .sort({ createdAt: -1 })
      .limit(limit)
      .lean();
    res.json(items.map(normalizePredictionDoc));
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not load history." });
  }
});

// Protected destructive endpoint: requires x-admin-key in production
app.delete("/api/history", predictLimiter, async (req, res) => {
  try {
    if (IS_PROD && !ADMIN_API_KEY) {
      return res.status(403).json({
        error: "Clearing history is disabled in production until ADMIN_API_KEY is configured.",
      });
    }
    if (ADMIN_API_KEY) {
      const provided = (req.headers["x-admin-key"] || "").toString().trim();
      if (provided !== ADMIN_API_KEY) {
        return res.status(401).json({ error: "Valid admin key required to clear history." });
      }
    }
    if (!isDbReady()) return res.status(503).json({ error: "Database unavailable." });
    const deleted = await Prediction.deleteMany({});
    res.json({ ok: true, deletedCount: deleted.deletedCount });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not clear history." });
  }
});

// Scalable MongoDB aggregation pipeline (no 1,000-doc JS cap, accurate dual-model agreeRate)
app.get("/api/stats", readLimiter, async (_req, res) => {
  const emptyTimeline = [];
  for (let i = 6; i >= 0; i--) {
    const d = new Date(Date.now() - i * 86_400_000);
    emptyTimeline.push({ date: d.toISOString().slice(5, 10), count: 0 });
  }
  const emptyCounts = { ewaste: 0, metal: 0, organic: 0, plastic: 0 };

  if (!isDbReady()) {
    return res.json({
      total: 0,
      dualModelCount: 0,
      singleModelCount: 0,
      agreeRate: null,
      feedbackTotal: 0,
      feedbackCorrectRate: 0,
      classCounts: emptyCounts,
      avgConf: {},
      timeline: emptyTimeline,
    });
  }

  try {
    const sevenDaysAgo = new Date();
    sevenDaysAgo.setUTCHours(0, 0, 0, 0);
    sevenDaysAgo.setUTCDate(sevenDaysAgo.getUTCDate() - 6);

    const [agg] = await Prediction.aggregate([
      { $match: { "results.0": { $exists: true } } },
      {
        $addFields: {
          resultCount: { $size: "$results" },
          isSingle: {
            $or: [{ $eq: ["$singleModel", true] }, { $lte: [{ $size: "$results" }, 1] }],
          },
          bestLegacy: {
            $reduce: {
              input: "$results",
              initialValue: { confidence: -1, label: "other" },
              in: {
                $cond: [
                  { $gt: ["$$this.confidence", "$$value.confidence"] },
                  "$$this",
                  "$$value",
                ],
              },
            },
          },
        },
      },
      {
        $addFields: {
          finalLabel: { $ifNull: ["$ensemble.label", "$bestLegacy.label"] },
          finalConf: { $ifNull: ["$ensemble.confidence", "$bestLegacy.confidence"] },
        },
      },
      {
        $facet: {
          totals: [
            {
              $group: {
                _id: null,
                total: { $sum: 1 },
                dualModelCount: { $sum: { $cond: ["$isSingle", 0, 1] } },
                singleModelCount: { $sum: { $cond: ["$isSingle", 1, 0] } },
                agreeCount: {
                  $sum: {
                    $cond: [
                      { $and: [{ $eq: ["$isSingle", false] }, { $eq: ["$agree", true] }] },
                      1,
                      0,
                    ],
                  },
                },
                feedbackTotal: {
                  $sum: {
                    $cond: [
                      { $in: ["$feedback.isCorrect", [true, false]] },
                      1,
                      0,
                    ],
                  },
                },
                feedbackCorrect: {
                  $sum: { $cond: [{ $eq: ["$feedback.isCorrect", true] }, 1, 0] },
                },
                ensembleAvgConf: { $avg: "$finalConf" },
              },
            },
          ],
          classCounts: [{ $group: { _id: "$finalLabel", count: { $sum: 1 } } }],
          modelConf: [
            { $unwind: "$results" },
            { $group: { _id: "$results.model", avgConf: { $avg: "$results.confidence" } } },
          ],
          timeline: [
            { $match: { createdAt: { $gte: sevenDaysAgo } } },
            {
              $group: {
                _id: { $dateToString: { format: "%Y-%m-%d", date: "$createdAt" } },
                count: { $sum: 1 },
              },
            },
          ],
        },
      },
    ]);

    const totals = agg?.totals?.[0] || {};
    const total = totals.total || 0;
    const dualModelCount = totals.dualModelCount || 0;
    const singleModelCount = totals.singleModelCount || 0;
    const feedbackTotal = totals.feedbackTotal || 0;

    const classCounts = { ...emptyCounts };
    for (const row of agg?.classCounts || []) {
      if (row._id) classCounts[row._id] = row.count;
    }

    const avgConf = {};
    for (const row of agg?.modelConf || []) {
      if (row._id) avgConf[row._id] = row.avgConf;
    }
    if (typeof totals.ensembleAvgConf === "number") {
      avgConf.ensemble = totals.ensembleAvgConf;
    }

    const dayMap = new Map((agg?.timeline || []).map((r) => [r._id, r.count]));
    const timeline = [];
    for (let i = 6; i >= 0; i--) {
      const d = new Date(Date.now() - i * 86_400_000);
      const iso = d.toISOString().slice(0, 10);
      timeline.push({ date: iso.slice(5), count: dayMap.get(iso) || 0 });
    }

    res.json({
      total,
      dualModelCount,
      singleModelCount,
      agreeRate: dualModelCount > 0 ? totals.agreeCount / dualModelCount : null,
      feedbackTotal,
      feedbackCorrectRate: feedbackTotal > 0 ? totals.feedbackCorrect / feedbackTotal : 0,
      classCounts,
      avgConf,
      timeline,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not load stats." });
  }
});

// Serve unified React Dashboard SPA if built assets exist
if (FRONTEND_DIR) {
  console.log(`Serving React frontend from ${FRONTEND_DIR}`);
  app.use(
    "/assets",
    express.static(path.join(FRONTEND_DIR, "assets"), {
      immutable: true,
      maxAge: "1y",
    })
  );
  app.use(
    express.static(FRONTEND_DIR, {
      setHeaders: (res, filePath) => {
        if (filePath.endsWith("sw.js") || filePath.endsWith("index.html")) {
          res.setHeader("Cache-Control", "no-cache");
        } else if (filePath.endsWith(".webmanifest")) {
          res.setHeader("Content-Type", "application/manifest+json");
        }
      },
    })
  );
  // Express 5 regex catch-all for SPA client-side routing (excludes /api/*)
  app.get(/^(?!\/api(?:\/|$)).*/, (_req, res) => {
    res.setHeader("Cache-Control", "no-cache");
    res.sendFile(path.join(FRONTEND_DIR, "index.html"));
  });
} else {
  app.get("/", (_req, res) => {
    res.json({
      service: "waste-classifier-api",
      status: "ok",
      dbConnected: isDbReady(),
      mlUrlConfigured: Boolean(process.env.ML_URL),
      frontendServed: false,
      note: "Run 'npm run build' inside client/ to serve the full dashboard from Express.",
    });
  });
}

// Handle multer upload errors cleanly
app.use((err, _req, res, _next) => {
  if (err instanceof multer.MulterError) {
    return res.status(400).json({ error: err.message });
  }
  if (err) {
    return res.status(400).json({ error: err.message });
  }
  res.status(500).json({ error: "Unexpected error." });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`WasteAI server running on port ${PORT}`);
});

if (process.env.MONGO_URI) {
  mongoose
    .connect(process.env.MONGO_URI)
    .then(() => console.log("MongoDB connected"))
    .catch((e) => console.error("MongoDB connection failed:", e.message));
} else {
  console.warn("MONGO_URI not set — running without persistent prediction history.");
}
