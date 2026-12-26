import "dotenv/config";
import express from "express";
import cors from "cors";
import multer from "multer";
import mongoose from "mongoose";
import Prediction from "./models/Prediction.js";

const app = express();
const PORT = Number(process.env.PORT || 5000);
const ML_URL = (process.env.ML_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const RATE_LIMIT_PER_MIN = Number(process.env.RATE_LIMIT_PER_MIN || 40);
const ALLOWED_CLASSES = new Set([
  "ewaste",
  "metal",
  "organic",
  "plastic",
  "paper",
  "glass",
  "cardboard",
  "other",
]);

const rawOrigins = (process.env.ALLOWED_ORIGINS || "*").trim();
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

// Simple in-memory sliding-window rate limiter
const rateBuckets = new Map();
function rateLimit(req, res, next) {
  if (RATE_LIMIT_PER_MIN <= 0) return next();
  const ip =
    (req.headers["x-forwarded-for"] || "").toString().split(",")[0].trim() ||
    req.socket.remoteAddress ||
    "unknown";
  const now = Date.now();
  const windowMs = 60_000;
  const list = (rateBuckets.get(ip) || []).filter((t) => now - t < windowMs);
  if (list.length >= RATE_LIMIT_PER_MIN) {
    return res.status(429).json({
      error: `Too many requests (${RATE_LIMIT_PER_MIN}/min). Please wait a moment.`,
    });
  }
  list.push(now);
  rateBuckets.set(ip, list);
  next();
}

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

const bestOf = (results) =>
  results.reduce((a, b) => (b.confidence > a.confidence ? b : a));

const isDbReady = () => mongoose.connection.readyState === 1;

app.get("/", (_req, res) => {
  res.json({
    service: "waste-classifier-api",
    status: "ok",
    dbConnected: isDbReady(),
    mlUrlConfigured: Boolean(process.env.ML_URL),
  });
});

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    dbConnected: isDbReady(),
  });
});

// Lets the PWA wake both the Express API and the sleeping ML service on load
app.get("/api/wake", async (_req, res) => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 15_000);
  try {
    const mlRes = await fetch(`${ML_URL}/health`, { signal: controller.signal });
    const mlData = mlRes.ok ? await mlRes.json() : null;
    res.json({
      status: mlRes.ok ? "ok" : "ml_unavailable",
      dbConnected: isDbReady(),
      ml: mlData,
    });
  } catch {
    res.json({
      status: "ml_waking",
      dbConnected: isDbReady(),
      ml: null,
    });
  } finally {
    clearTimeout(timer);
  }
});

app.post("/api/predict", rateLimit, upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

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
    const payload = {
      filename: req.file.originalname || "camera-capture.jpg",
      results: result.results || [],
      agree: typeof result.agree === "boolean" ? result.agree : true,
      singleModel: Boolean(result.single_model || (result.results || []).length === 1),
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
    res.status(500).json({ error: err.message || "Prediction failed" });
  }
});

// Beta-testing feedback endpoint wired to MongoDB Prediction document
app.patch("/api/predictions/:id/feedback", rateLimit, async (req, res) => {
  try {
    if (!isDbReady()) {
      return res.status(503).json({ error: "Database unavailable for feedback storage." });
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
    res.status(500).json({ error: "Could not save feedback" });
  }
});

app.get("/api/history", async (_req, res) => {
  try {
    if (!isDbReady()) return res.json([]);
    const items = await Prediction.find({ results: { $exists: true, $ne: [] } })
      .sort({ createdAt: -1 })
      .limit(100)
      .lean();
    res.json(items);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not load history" });
  }
});

app.delete("/api/history", async (_req, res) => {
  try {
    if (!isDbReady()) return res.status(503).json({ error: "Database unavailable" });
    await Prediction.deleteMany({});
    res.json({ ok: true });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not clear history" });
  }
});

app.get("/api/stats", async (_req, res) => {
  try {
    if (!isDbReady()) {
      return res.json({
        total: 0,
        agreeRate: 0,
        feedbackTotal: 0,
        feedbackCorrectRate: 0,
        classCounts: { ewaste: 0, metal: 0, organic: 0, plastic: 0 },
        avgConf: {},
        timeline: [],
      });
    }

    const docs = await Prediction.find({ results: { $exists: true, $ne: [] } })
      .sort({ createdAt: -1 })
      .limit(1000)
      .lean();

    const classCounts = { ewaste: 0, metal: 0, organic: 0, plastic: 0 };
    const confSum = {};
    const confN = {};
    const days = {};
    let agree = 0;
    let feedbackTotal = 0;
    let feedbackCorrect = 0;

    for (const d of docs) {
      if (!d.results?.length) continue;
      const final = bestOf(d.results);
      classCounts[final.label] = (classCounts[final.label] || 0) + 1;
      if (d.agree) agree++;
      if (d.feedback && typeof d.feedback.isCorrect === "boolean") {
        feedbackTotal++;
        if (d.feedback.isCorrect) feedbackCorrect++;
      }
      for (const m of d.results) {
        confSum[m.model] = (confSum[m.model] || 0) + m.confidence;
        confN[m.model] = (confN[m.model] || 0) + 1;
      }
      const day = new Date(d.createdAt).toISOString().slice(0, 10);
      days[day] = (days[day] || 0) + 1;
    }

    const avgConf = {};
    for (const k in confSum) avgConf[k] = confSum[k] / confN[k];

    const timeline = Object.keys(days)
      .sort()
      .slice(-7)
      .map((date) => ({ date: date.slice(5), count: days[date] }));

    res.json({
      total: docs.length,
      agreeRate: docs.length ? agree / docs.length : 0,
      feedbackTotal,
      feedbackCorrectRate: feedbackTotal ? feedbackCorrect / feedbackTotal : 0,
      classCounts,
      avgConf,
      timeline,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Could not load stats" });
  }
});

// Handle multer upload errors cleanly
app.use((err, _req, res, _next) => {
  if (err instanceof multer.MulterError) {
    return res.status(400).json({ error: err.message });
  }
  if (err) {
    return res.status(400).json({ error: err.message });
  }
  res.status(500).json({ error: "Unexpected error" });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`API running on port ${PORT}`);
});

if (process.env.MONGO_URI) {
  mongoose
    .connect(process.env.MONGO_URI)
    .then(() => console.log("MongoDB connected"))
    .catch((e) => console.error("MongoDB connection failed:", e.message));
} else {
  console.warn("MONGO_URI not set — running without persistent prediction history.");
}
