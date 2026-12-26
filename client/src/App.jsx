import { useState, useEffect, useRef, useMemo } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  PieChart, Pie, Cell, AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";
import {
  ScanLine, LayoutDashboard, History, Cpu, ImagePlus, Trash2, Recycle, Sparkles,
  CheckCircle2, AlertTriangle, Activity, Layers, Trophy, Target, Wand2, Camera,
  Download, ThumbsUp, ThumbsDown, Scale,
} from "lucide-react";
import { compressImageFile } from "./imageUtils.js";

// In production served by Express, automatically use same-origin /api (zero CORS issues)
const API = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? "/api" : "http://localhost:5000/api")
).replace(/\/+$/, "");

const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const FEEDBACK_CLASSES = ["ewaste", "metal", "organic", "plastic", "paper", "glass", "cardboard", "other"];
const COLORS = { ewaste: "#7a5c99", metal: "#2b7fb8", organic: "#4f7d3a", plastic: "#c78f14" };
const NAMES = { resnet50: "ResNet50", vit: "ViT-B/16", ensemble: "Ensemble" };
const MC = { resnet50: "#1f6b45", vit: "#8a4b2a", ensemble: "#3d6f8e" };
const TIPS = {
  ewaste: "Do not throw it in household trash. Hand it over to an authorized e-waste center or a take-back program, and remove the battery first.",
  metal: "Rinse and dry it, then place it in the dry/metal recycling bin. You can also give it to a scrap dealer.",
  organic: "Put it in the wet waste bin or compost it. Do not wrap it in a plastic bag, as that spoils the compost.",
  plastic: "Clean and dry it, then place it in the dry recycling bin. Check the recycling code (1-7) and keep heavily soiled plastic separate.",
};
const DEFAULT_BENCH = {
  test_split_size: 1473,
  ensemble_method: "weighted_soft_vote",
  ensemble_active: false,
  models: {
    resnet50: {
      display_name: "ResNet50",
      architecture: "CNN (torchvision ResNet50, 224x224)",
      test_accuracy: 0.9599,
      test_macro_f1: 0.9611,
      per_class_f1: [0.9779, 0.9568, 0.9661, 0.9436],
      loaded: false,
      normalized_weight: 0,
    },
    vit: {
      display_name: "ViT-B/16",
      architecture: "Transformer (timm vit_base_patch16_224, 224x224)",
      test_accuracy: 0.9518,
      test_macro_f1: 0.9531,
      per_class_f1: [0.9755, 0.9415, 0.9631, 0.9321],
      loaded: false,
      normalized_weight: 0,
    },
  },
};
const tipStyle = { background: "#fffdf8", border: "1px solid rgba(0,0,0,.12)", borderRadius: 6, color: "#1d1d1b" };
const pct = (v, d = 1) => `${((v || 0) * 100).toFixed(d)}%`;
const LOCAL_HISTORY_KEY = "wasteai_predictions_v1";

function loadLocalHistory() {
  try {
    const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLocalHistory(items) {
  try {
    localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(items.slice(0, 200)));
  } catch {
    // Ignore storage quota errors
  }
}

function computeStatsFromList(docs) {
  const classCounts = { ewaste: 0, metal: 0, organic: 0, plastic: 0 };
  const confSum = {};
  const confN = {};
  const dayMap = new Map();
  let dualModelCount = 0;
  let singleModelCount = 0;
  let agreeCount = 0;
  let feedbackTotal = 0;
  let feedbackCorrect = 0;

  for (const d of docs) {
    if (!d?.results?.length) continue;
    const f = finalOf(d);
    if (f?.label) classCounts[f.label] = (classCounts[f.label] || 0) + 1;
    const isSingle = Boolean(d.singleModel || d.results.length <= 1);
    if (isSingle) {
      singleModelCount++;
    } else {
      dualModelCount++;
      if (d.agree === true) agreeCount++;
    }
    if (d.feedback && typeof d.feedback.isCorrect === "boolean") {
      feedbackTotal++;
      if (d.feedback.isCorrect) feedbackCorrect++;
    }
    for (const m of d.results) {
      confSum[m.model] = (confSum[m.model] || 0) + (m.confidence || 0);
      confN[m.model] = (confN[m.model] || 0) + 1;
    }
    if (typeof f?.confidence === "number") {
      confSum.ensemble = (confSum.ensemble || 0) + f.confidence;
      confN.ensemble = (confN.ensemble || 0) + 1;
    }
    const iso = new Date(d.createdAt || Date.now()).toISOString().slice(0, 10);
    dayMap.set(iso, (dayMap.get(iso) || 0) + 1);
  }

  const avgConf = {};
  for (const k of Object.keys(confSum)) avgConf[k] = confSum[k] / confN[k];

  const timeline = [];
  for (let i = 6; i >= 0; i--) {
    const dt = new Date(Date.now() - i * 86_400_000);
    const iso = dt.toISOString().slice(0, 10);
    timeline.push({ date: iso.slice(5), count: dayMap.get(iso) || 0 });
  }

  return {
    total: docs.length,
    dualModelCount,
    singleModelCount,
    agreeRate: dualModelCount > 0 ? agreeCount / dualModelCount : null,
    feedbackTotal,
    feedbackCorrectRate: feedbackTotal > 0 ? feedbackCorrect / feedbackTotal : 0,
    classCounts,
    avgConf,
    timeline,
  };
}

function computeEnsembleClient(results = []) {
  if (!results.length) return null;
  const weights = { resnet50: 0.9611, vit: 0.9531 };
  let totalW = 0;
  for (const r of results) totalW += weights[r.model] || r.test_macro_f1 || 1;
  const probs = Object.fromEntries(CLASSES.map((c) => [c, 0]));
  const weightsUsed = {};
  for (const r of results) {
    const w = (weights[r.model] || r.test_macro_f1 || 1) / totalW;
    weightsUsed[r.model] = w;
    for (const c of CLASSES) probs[c] += w * (r.probabilities?.[c] || 0);
  }
  const winner = CLASSES.reduce((a, b) => (probs[b] > probs[a] ? b : a), CLASSES[0]);
  return {
    model: "ensemble",
    method: results.length >= 2 ? "weighted_soft_vote" : "single_model",
    label: winner,
    confidence: probs[winner],
    probabilities: probs,
    weights_used: weightsUsed,
    single_model: results.length === 1,
    agree: results.length >= 2 ? new Set(results.map((r) => r.label)).size === 1 : null,
  };
}

const finalOf = (doc) => doc?.ensemble || computeEnsembleClient(doc?.results || []);

function Count({ to, suffix = "", dec = 0 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    let s = null;
    let id;
    const f = (t) => {
      if (!s) s = t;
      const p = Math.min((t - s) / 800, 1);
      setV(to * (1 - Math.pow(1 - p, 3)));
      if (p < 1) id = requestAnimationFrame(f);
    };
    id = requestAnimationFrame(f);
    return () => cancelAnimationFrame(id);
  }, [to]);
  return <>{v.toFixed(dec)}{suffix}</>;
}

function Ring({ value, color }) {
  const [p, setP] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setP(value || 0), 80);
    return () => clearTimeout(t);
  }, [value]);
  const C = 2 * Math.PI * 62;
  return (
    <div className="ring">
      <svg width="150" height="150">
        <circle cx="75" cy="75" r="62" fill="none" stroke="rgba(0,0,0,.08)" strokeWidth="11" />
        <circle
          className="arc"
          cx="75"
          cy="75"
          r="62"
          fill="none"
          stroke={color}
          strokeWidth="11"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={C * (1 - p)}
        />
      </svg>
      <div className="num">
        <div>
          <Count to={(value || 0) * 100} suffix="%" />
          <small>CONFIDENCE</small>
        </div>
      </div>
    </div>
  );
}

const Kpi = ({ icon: I, color, label, children, hint }) => (
  <div className="card kpi">
    <div className="ic" style={{ background: `${color}22`, color }}><I size={20} /></div>
    <div className="lb">{label}</div>
    <div className="v">{children}</div>
    <div className="h">{hint}</div>
  </div>
);

export default function App() {
  const isEmbed = useMemo(() => new URLSearchParams(window.location.search).get("embed") === "true", []);
  const [tab, setTab] = useState("classify");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [data, setData] = useState(null);
  const [history, setHistory] = useState([]);
  const [stats, setStats] = useState(null);
  const [bench, setBench] = useState(DEFAULT_BENCH);
  const [mlInfo, setMlInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const [filter, setFilter] = useState("all");
  const [status, setStatus] = useState("waking"); // waking | online | degraded | offline
  const [backendMode, setBackendMode] = useState("detecting"); // detecting | express | ml-direct
  const [dbConnected, setDbConnected] = useState(true);
  const [installPrompt, setInstallPrompt] = useState(null);
  const [fbState, setFbState] = useState("idle"); // idle | correcting | sending | sent | no-db
  const [actualLabel, setActualLabel] = useState("other");
  const [fbComment, setFbComment] = useState("");
  const inp = useRef();
  const cam = useRef();

  const refreshLocal = () => {
    const items = loadLocalHistory();
    setHistory(items);
    setStats(computeStatsFromList(items));
  };

  const refreshExpress = async () => {
    try {
      const [hRes, sRes, bRes] = await Promise.all([
        fetch(`${API}/history`),
        fetch(`${API}/stats`),
        fetch(`${API}/benchmark`),
      ]);
      if (!hRes.ok || !sRes.ok) {
        setStatus("degraded");
        return false;
      }
      setHistory(await hRes.json());
      setStats(await sRes.json());
      if (bRes.ok) setBench(await bRes.json());
      return true;
    } catch {
      setStatus("offline");
      return false;
    }
  };

  const refresh = async () => {
    if (backendMode === "ml-direct") {
      refreshLocal();
      try {
        const bRes = await fetch("/benchmark");
        if (bRes.ok) setBench(await bRes.json());
      } catch {
        // Keep last loaded benchmark
      }
      return true;
    }
    return refreshExpress();
  };

  useEffect(() => {
    let active = true;
    (async () => {
      // 1) Try full Express + MongoDB backend first
      try {
        const healthRes = await fetch(`${API}/health`);
        const contentType = healthRes.headers.get("content-type") || "";
        if (healthRes.ok && contentType.includes("application/json")) {
          const healthJson = await healthRes.json();
          if (typeof healthJson.dbConnected === "boolean" && active) {
            setBackendMode("express");
            setDbConnected(healthJson.dbConnected);
            const ok = await refreshExpress();
            try {
              const wRes = await fetch(`${API}/wake`);
              if (wRes.ok && active) {
                const w = await wRes.json();
                setDbConnected(Boolean(w.dbConnected));
                setMlInfo(w.ml || null);
                if (w.mlConnected && w.ml?.models?.length > 0 && ok) {
                  setStatus("online");
                } else if (ok) {
                  setStatus("degraded");
                }
                if (w.mlConnected) {
                  const bRes = await fetch(`${API}/benchmark`);
                  if (bRes.ok && active) setBench(await bRes.json());
                }
              }
            } catch {
              if (active) setStatus("degraded");
            }
            return;
          }
        }
      } catch {
        // Fall through to check same-origin FastAPI ML service
      }

      // 2) Direct ML Service mode (works on standalone Render ML deployment with full Dashboard!)
      try {
        const mlRes = await fetch("/health");
        if (mlRes.ok) {
          const mlJson = await mlRes.json();
          if (Array.isArray(mlJson.models) && active) {
            setBackendMode("ml-direct");
            setDbConnected(false);
            setMlInfo(mlJson);
            refreshLocal();
            const bRes = await fetch("/benchmark").catch(() => null);
            if (bRes?.ok && active) setBench(await bRes.json());
            setStatus(mlJson.models.length > 0 ? "online" : "degraded");
            return;
          }
        }
      } catch {
        // Both probes failed
      }

      if (active) setStatus("offline");
    })();
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const handler = (e) => {
      e.preventDefault();
      setInstallPrompt(e);
    };
    window.addEventListener("beforeinstallprompt", handler);
    return () => window.removeEventListener("beforeinstallprompt", handler);
  }, []);

  useEffect(() => {
    return () => {
      if (preview && preview.startsWith("blob:")) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const handleInstall = async () => {
    if (!installPrompt) return;
    installPrompt.prompt();
    await installPrompt.userChoice;
    setInstallPrompt(null);
  };

  const pick = async (f) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Please select a valid image file (JPG, PNG, or WebP).");
      return;
    }
    setError("");
    setData(null);
    setFbState("idle");
    try {
      const compressed = await compressImageFile(f, 512, 0.9);
      setPreview((prev) => {
        if (prev && prev.startsWith("blob:")) URL.revokeObjectURL(prev);
        return URL.createObjectURL(compressed);
      });
      setFile(compressed);
    } catch (err) {
      setError(err.message || "Could not read image.");
    }
  };

  const classify = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    setFbState("idle");
    try {
      if (backendMode === "ml-direct") {
        const form = new FormData();
        form.append("file", file);
        const r = await fetch("/predict", { method: "POST", body: form });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || body.error || "Prediction failed");
        const doc = {
          _id: `local-${Date.now()}`,
          filename: file.name || "camera-capture.jpg",
          createdAt: new Date().toISOString(),
          results: body.results || [],
          ensemble: body.ensemble || computeEnsembleClient(body.results || []),
          agree: body.agree ?? null,
          singleModel: Boolean(body.single_model ?? (body.results || []).length <= 1),
          feedback: null,
        };
        const updated = [doc, ...loadLocalHistory()];
        saveLocalHistory(updated);
        setData(doc);
        setHistory(updated);
        setStats(computeStatsFromList(updated));
        setStatus("online");
      } else {
        const form = new FormData();
        form.append("image", file);
        const r = await fetch(`${API}/predict`, { method: "POST", body: form });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.error || "Prediction failed");
        setData(body);
        setStatus("online");
        refresh();
      }
    } catch (err) {
      setError(err.message || "Backend is waking up or unreachable. Please retry in a few seconds.");
    }
    setLoading(false);
  };

  const sendFeedback = async (isCorrect) => {
    if (!data?._id) {
      setFbState("no-db");
      return;
    }
    if (backendMode === "ml-direct" || String(data._id).startsWith("local-")) {
      const fb = {
        isCorrect,
        actualLabel: isCorrect ? finalOf(data).label : actualLabel,
        comment: fbComment.trim() || null,
        submittedAt: new Date().toISOString(),
      };
      const updated = loadLocalHistory().map((item) =>
        item._id === data._id ? { ...item, feedback: fb } : item
      );
      saveLocalHistory(updated);
      setData((prev) => (prev ? { ...prev, feedback: fb } : prev));
      setHistory(updated);
      setStats(computeStatsFromList(updated));
      setFbState("sent");
      setFbComment("");
      return;
    }
    setFbState("sending");
    try {
      const r = await fetch(`${API}/predictions/${data._id}/feedback`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          isCorrect,
          actualLabel: isCorrect ? finalOf(data).label : actualLabel,
          comment: fbComment.trim() || undefined,
        }),
      });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error || "Could not save feedback.");
      setFbState("sent");
      setFbComment("");
      refresh();
    } catch (err) {
      setFbState("idle");
      setError(err.message || "Could not save feedback right now.");
    }
  };

  const clearHistory = async () => {
    if (!window.confirm("Delete all prediction history?")) return;
    setError("");
    if (backendMode === "ml-direct") {
      saveLocalHistory([]);
      setHistory([]);
      setStats(computeStatsFromList([]));
      return;
    }
    try {
      let r = await fetch(`${API}/history`, { method: "DELETE" });
      if (r.status === 401) {
        const key = window.prompt("Enter Admin API Key to clear history:");
        if (!key) return;
        r = await fetch(`${API}/history`, {
          method: "DELETE",
          headers: { "x-admin-key": key.trim() },
        });
      }
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error || "Could not clear history.");
      refresh();
    } catch (err) {
      setError(err.message || "Could not clear history.");
    }
  };

  const final = data ? finalOf(data) : null;
  const hasBothModels = (data?.results?.length || 0) >= 2;
  const ensembleProb = (k) => (final?.probabilities?.[k] || 0) * 100;
  const modelProb = (m, k) => (data?.results?.find((x) => x.model === m)?.probabilities?.[k] || 0) * 100;

  const cmpData = hasBothModels
    ? CLASSES.map((c) => ({
        name: c,
        ResNet50: +modelProb("resnet50", c).toFixed(1),
        "ViT-B/16": +modelProb("vit", c).toFixed(1),
        Ensemble: +ensembleProb(c).toFixed(1),
      }))
    : [];

  const totalCount = stats?.total || 0;
  const pieData = CLASSES.map((c) => ({ name: c, value: stats?.classCounts?.[c] || 0 }));
  const hasPieData = pieData.some((d) => d.value > 0);
  const topClass = totalCount
    ? Object.entries(stats?.classCounts || {}).sort((a, b) => b[1] - a[1])[0]?.[0] || "-"
    : "-";

  const activeConfBars = ["ensemble", "resnet50", "vit"]
    .filter((k) => typeof stats?.avgConf?.[k] === "number")
    .map((k) => ({ name: NAMES[k] || k, key: k, value: +(stats.avgConf[k] * 100).toFixed(1) }));

  const loadedModels = mlInfo?.models || Object.entries(bench?.models || {}).filter(([, m]) => m.loaded).map(([k]) => k);
  const statusLabel = {
    online:
      backendMode === "ml-direct"
        ? loadedModels.length >= 2
          ? "Ensemble live (browser DB)"
          : "ML live (browser DB)"
        : loadedModels.length >= 2
          ? "Ensemble live"
          : "Backend online",
    waking: "Waking server...",
    degraded: mlInfo?.models?.length === 0 ? "ML model unavailable" : "API waking / partial",
    offline: "Backend offline",
  }[status];

  const nav = [
    ["classify", "Classify", ScanLine],
    ["dashboard", "Dashboard", LayoutDashboard],
    ["history", "History", History],
    ["models", "Models", Cpu],
  ];
  const head = {
    classify: ["AI Waste Scanner", "Upload or capture a photo for weighted soft-vote ensemble classification"],
    dashboard: ["Analytics Dashboard", "Live overview of predictions, agreement rate & beta tester feedback"],
    history: ["Prediction History", "Filter, compare ensemble votes and manage predictions"],
    models: ["Model Lab", "Live status, benchmark metrics and weighted ensemble formula"],
  }[tab];

  return (
    <div className="app">
      {!isEmbed && (
        <aside className="side">
          <div className="logo">
            <i><Recycle size={22} /></i>
            <div><b>WasteAI</b><span>ResNet50 + ViT Ensemble</span></div>
          </div>
          {nav.map(([k, l, I]) => (
            <button key={k} className={`nav ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>
              <I size={18} /><span>{l}</span>
            </button>
          ))}
          <div className="foot">
            <span className={`dot ${status === "offline" ? "off" : status === "online" ? "" : "wake"}`} />
            <span>{statusLabel}</span>
            {installPrompt && (
              <button className="install-btn" onClick={handleInstall}>
                <Download size={14} /> Install
              </button>
            )}
          </div>
        </aside>
      )}

      <main className={`main ${isEmbed ? "embed-main" : ""}`}>
        {!isEmbed && (
          <div className="top">
            <div><h2>{head[0]}</h2><p>{head[1]}</p></div>
            {installPrompt && (
              <button className="btn install-mobile" onClick={handleInstall}>
                <Download size={15} /> Install App
              </button>
            )}
          </div>
        )}

        {status === "waking" && (
          <div className="wake-banner">
            Waking up the AI server on Render Free Tier (first scan may take ~30s)...
          </div>
        )}
        {status === "degraded" && (
          <div className="wake-banner">
            Connected to the dashboard server, waiting for the ML inference service{!dbConnected ? " (MongoDB not connected)" : ""}.
          </div>
        )}
        {!isEmbed && status === "online" && loadedModels.length === 1 && (
          <div className="info-banner">
            Running with <strong>{NAMES[loadedModels[0]] || loadedModels[0]}</strong> only. Set <code>VIT_MODEL_URL</code> on the ML service to activate the dual-model weighted soft-vote ensemble automatically.
          </div>
        )}

        <div className="page" key={tab}>
          {(tab === "classify" || isEmbed) && (
            <>
              <div className="card">
                <input ref={inp} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files?.[0])} />
                <input ref={cam} type="file" accept="image/*" capture="environment" hidden onChange={(e) => pick(e.target.files?.[0])} />
                {!preview ? (
                  <div
                    className={`drop ${over ? "over" : ""}`}
                    onClick={() => inp.current.click()}
                    onDragOver={(e) => { e.preventDefault(); setOver(true); }}
                    onDragLeave={() => setOver(false)}
                    onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]); }}
                  >
                    <div className="ico"><ImagePlus size={32} /></div>
                    <b>Drag and drop an image, or tap to browse</b>
                    <p>JPG / PNG / WebP · auto-resized with clean white alpha compositing</p>
                    <div className="upload-actions" onClick={(e) => e.stopPropagation()}>
                      <button type="button" className="btn" onClick={() => cam.current.click()}>
                        <Camera size={16} /> Use Camera
                      </button>
                      <button type="button" className="btn ghost" onClick={() => inp.current.click()}>
                        <ImagePlus size={16} /> Choose File
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="pvwrap">
                    <div className="pv">
                      <img src={preview} alt="preview" />
                      {loading && <div className="scan" />}
                    </div>
                    <div>
                      <h3 style={{ marginBottom: 6 }}>{file.name}</h3>
                      <p className="sub">{(file.size / 1024).toFixed(0)} KB · ready to scan</p>
                      <div className="action-row">
                        <button className="btn" onClick={classify} disabled={loading}>
                          {loading ? <span className="spin" /> : <Wand2 size={16} />}
                          {loading ? "Analyzing..." : "Classify now"}
                        </button>
                        <button className="btn ghost" onClick={() => cam.current.click()} disabled={loading}>
                          <Camera size={15} /> Retake
                        </button>
                        <button
                          className="btn ghost"
                          onClick={() => { setPreview(null); setFile(null); setData(null); setFbState("idle"); setError(""); }}
                        >
                          Clear
                        </button>
                      </div>
                    </div>
                  </div>
                )}
                {error && <p className="err">{error}</p>}
              </div>

              {data && final && (
                <>
                  <div className="card verdict">
                    <Ring value={final.confidence} color={COLORS[final.label] || "#1f6b45"} />
                    <div style={{ flex: 1, minWidth: 240 }}>
                      <div className="sub" style={{ margin: 0 }}>
                        {hasBothModels ? "WEIGHTED ENSEMBLE VERDICT" : "FINAL VERDICT"}
                      </div>
                      <div className="vl" style={{ color: COLORS[final.label] || "#1f6b45" }}>{final.label}</div>
                      <span className={`badge ${hasBothModels ? (final.agree ? "ok" : "warn") : "ok"}`}>
                        {hasBothModels ? (
                          <>
                            {final.agree ? <CheckCircle2 size={14} /> : <Scale size={14} />}
                            {final.agree ? "Both models agree (combined vote)" : "Models split — weighted soft-vote decided"}
                          </>
                        ) : (
                          <>
                            <CheckCircle2 size={14} />
                            {NAMES[data.results[0]?.model] || data.results[0]?.model} ({data.results[0]?.runtime || "cpu"})
                          </>
                        )}
                      </span>
                      {final.confidence < 0.65 && (
                        <span className="badge warn">
                          <AlertTriangle size={14} /> Low confidence — inspect manually
                        </span>
                      )}

                      {hasBothModels && (
                        <div className="contrib-row">
                          {data.results.map((r) => (
                            <div key={r.model} className="contrib-pill">
                              {NAMES[r.model] || r.model}: {((final.weights_used?.[r.model] || 0) * 100).toFixed(1)}% weight → {r.label} ({pct(r.confidence)})
                            </div>
                          ))}
                        </div>
                      )}

                      <div className="tip"><b>What to do: </b>{TIPS[final.label]}</div>

                      <div className="feedback-box">
                        {fbState === "sent" ? (
                          <span className="fb-done">
                            <CheckCircle2 size={14} /> Thanks! Feedback saved{backendMode === "ml-direct" ? " in browser history." : " to MongoDB."}
                          </span>
                        ) : fbState === "no-db" ? (
                          <span className="fb-warn"><AlertTriangle size={14} /> Feedback could not be saved because MongoDB is not connected.</span>
                        ) : (
                          <>
                            <div className="fb-row">
                              <span>Was this prediction right?</span>
                              <button type="button" className="fb-btn ok" disabled={fbState === "sending"} onClick={() => sendFeedback(true)}>
                                <ThumbsUp size={13} /> Correct
                              </button>
                              <button type="button" className="fb-btn bad" disabled={fbState === "sending"} onClick={() => setFbState("correcting")}>
                                <ThumbsDown size={13} /> Wrong
                              </button>
                            </div>
                            {fbState === "correcting" && (
                              <div className="fb-form">
                                <select value={actualLabel} onChange={(e) => setActualLabel(e.target.value)}>
                                  {FEEDBACK_CLASSES.map((c) => <option key={c} value={c}>Actual: {c}</option>)}
                                </select>
                                <input
                                  type="text"
                                  placeholder="Optional note..."
                                  value={fbComment}
                                  onChange={(e) => setFbComment(e.target.value)}
                                  maxLength={200}
                                />
                                <button type="button" className="btn sm" onClick={() => sendFeedback(false)}>Submit</button>
                              </div>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="grid">
                    {data.results.map((m) => (
                      <div className="card" key={m.model}>
                        <h3>
                          {NAMES[m.model] || m.model}
                          <span className="pill">
                            {m.quantized ? "INT8 ONNX" : m.runtime || "cpu"} · Ref acc {(m.test_accuracy * 100).toFixed(2)}%
                          </span>
                        </h3>
                        <p className="sub">
                          Macro F1 {m.test_macro_f1}
                          {typeof m.latency_ms === "number" ? ` · ${m.latency_ms} ms` : ""}
                          {final.weights_used?.[m.model] ? ` · Weight ${(final.weights_used[m.model] * 100).toFixed(1)}%` : ""}
                        </p>
                        <div className="ml" style={{ color: COLORS[m.label] }}>{m.label} · {pct(m.confidence)}</div>
                        {CLASSES.map((c) => (
                          <div className="bar" key={c}>
                            <div className="t"><span>{c}</span><span>{pct(m.probabilities?.[c])}</span></div>
                            <div className="track">
                              <div className="fill" style={{ width: `${(m.probabilities?.[c] || 0) * 100}%`, background: COLORS[c] }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    ))}
                  </div>

                  {hasBothModels && !isEmbed && (
                    <div className="card" style={{ marginTop: 16 }}>
                      <h3>Model &amp; Ensemble Comparison</h3>
                      <p className="sub">Class-wise probability contribution from ResNet50, ViT-B/16, and the weighted ensemble (%)</p>
                      <div style={{ height: 270 }}>
                        <ResponsiveContainer>
                          <BarChart data={cmpData}>
                            <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                            <XAxis dataKey="name" stroke="#5f5b51" />
                            <YAxis stroke="#5f5b51" unit="%" />
                            <Tooltip contentStyle={tipStyle} />
                            <Legend />
                            <Bar dataKey="ResNet50" fill={MC.resnet50} radius={[3, 3, 0, 0]} />
                            <Bar dataKey="ViT-B/16" fill={MC.vit} radius={[3, 3, 0, 0]} />
                            <Bar dataKey="Ensemble" fill={MC.ensemble} radius={[3, 3, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}
                </>
              )}
            </>
          )}

          {!isEmbed && tab === "dashboard" && (
            <>
              <div className="kpis">
                <Kpi
                  icon={Activity}
                  color="#1f6b45"
                  label="Total predictions"
                  hint={backendMode === "ml-direct" ? "saved in browser storage" : "aggregated in MongoDB"}
                >
                  <Count to={totalCount} />
                </Kpi>
                <Kpi
                  icon={Target}
                  color="#3d6f8e"
                  label="Models agree"
                  hint={`${stats?.dualModelCount || 0} dual-model scans`}
                >
                  {typeof stats?.agreeRate === "number" ? (
                    <Count to={stats.agreeRate * 100} suffix="%" />
                  ) : "N/A"}
                </Kpi>
                <Kpi icon={CheckCircle2} color="#4f7d3a" label="Tester accuracy" hint={`${stats?.feedbackTotal || 0} rated`}>
                  {stats?.feedbackTotal ? <Count to={stats.feedbackCorrectRate * 100} suffix="%" /> : "-"}
                </Kpi>
                <Kpi icon={Layers} color={COLORS[topClass] || "#7a5c99"} label="Top class" hint="most detected">
                  <span style={{ textTransform: "capitalize" }}>{topClass}</span>
                </Kpi>
              </div>

              <div className="grid">
                <div className="card">
                  <h3>Class distribution</h3>
                  <p className="sub">Based on the final ensemble verdict</p>
                  {hasPieData ? (
                    <div style={{ height: 270 }}>
                      <ResponsiveContainer>
                        <PieChart>
                          <Pie data={pieData} dataKey="value" innerRadius={65} outerRadius={100} paddingAngle={4} stroke="none">
                            {CLASSES.map((c) => <Cell key={c} fill={COLORS[c]} />)}
                          </Pie>
                          <Tooltip contentStyle={tipStyle} />
                          <Legend />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty">No predictions yet. Scan an image from the Classify tab.</div>
                  )}
                </div>

                <div className="card">
                  <h3>Average confidence</h3>
                  <p className="sub">Active models &amp; combined ensemble score</p>
                  {activeConfBars.length > 0 ? (
                    <div style={{ height: 270 }}>
                      <ResponsiveContainer>
                        <BarChart data={activeConfBars}>
                          <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                          <XAxis dataKey="name" stroke="#5f5b51" />
                          <YAxis stroke="#5f5b51" domain={[0, 100]} unit="%" />
                          <Tooltip contentStyle={tipStyle} />
                          <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                            {activeConfBars.map((b) => <Cell key={b.key} fill={MC[b.key] || "#1f6b45"} />)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty">Confidence stats appear after your first scan.</div>
                  )}
                </div>

                <div className="card">
                  <h3>Activity, last 7 days</h3>
                  <p className="sub">Calendar-day prediction count (UTC)</p>
                  <div style={{ height: 270 }}>
                    <ResponsiveContainer>
                      <AreaChart data={stats?.timeline || []}>
                        <defs>
                          <linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#1f6b45" stopOpacity={0.45} />
                            <stop offset="100%" stopColor="#1f6b45" stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                        <XAxis dataKey="date" stroke="#5f5b51" />
                        <YAxis stroke="#5f5b51" allowDecimals={false} />
                        <Tooltip contentStyle={tipStyle} />
                        <Area type="monotone" dataKey="count" stroke="#1f6b45" strokeWidth={2.5} fill="url(#g)" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <h3>Per-class F1 radar</h3>
                  <p className="sub">Reference validation on {bench?.test_split_size || 1473} test images</p>
                  <div style={{ height: 270 }}>
                    <ResponsiveContainer>
                      <RadarChart
                        data={CLASSES.map((c, i) => ({
                          c,
                          ResNet50: bench?.models?.resnet50?.per_class_f1?.[i] || 0,
                          "ViT-B/16": bench?.models?.vit?.per_class_f1?.[i] || 0,
                        }))}
                      >
                        <PolarGrid stroke="rgba(0,0,0,.15)" />
                        <PolarAngleAxis dataKey="c" stroke="#5f5b51" />
                        <Radar dataKey="ResNet50" stroke={MC.resnet50} fill={MC.resnet50} fillOpacity={0.3} />
                        <Radar dataKey="ViT-B/16" stroke={MC.vit} fill={MC.vit} fillOpacity={0.25} />
                        <Legend />
                        <Tooltip contentStyle={tipStyle} />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          )}

          {!isEmbed && tab === "history" && (
            <div className="card">
              <div className="filters">
                {["all", ...CLASSES].map((f) => (
                  <button key={f} className={`f ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>{f}</button>
                ))}
                <span style={{ flex: 1 }} />
                <button className="btn ghost" onClick={clearHistory}><Trash2 size={15} />Clear</button>
              </div>
              {error && <p className="err">{error}</p>}
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>File</th>
                      <th>Ensemble Final</th>
                      <th>Confidence</th>
                      <th>ResNet50</th>
                      <th>ViT-B/16</th>
                      <th>Agreement</th>
                      <th>Feedback</th>
                      <th>Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history
                      .filter((h) => filter === "all" || finalOf(h)?.label === filter)
                      .map((h, i) => {
                        const f = finalOf(h);
                        const r = h.results?.find((m) => m.model === "resnet50");
                        const v = h.results?.find((m) => m.model === "vit");
                        const agreementLabel = h.singleModel || h.results?.length < 2
                          ? "Single"
                          : h.agree ? "Agree" : "Split";
                        return (
                          <tr key={h._id || i}>
                            <td>{h.filename}</td>
                            <td><span className="chip" style={{ background: COLORS[f?.label] || "#1f6b45" }}>{f?.label || "-"}</span></td>
                            <td>{f ? pct(f.confidence, 0) : "-"}</td>
                            <td>{r ? `${r.label} ${pct(r.confidence, 0)}` : "-"}</td>
                            <td>{v ? `${v.label} ${pct(v.confidence, 0)}` : "-"}</td>
                            <td>
                              <span className={`badge ${agreementLabel === "Split" ? "warn" : "ok"}`} style={{ margin: 0 }}>
                                {agreementLabel}
                              </span>
                            </td>
                            <td>{h.feedback ? (h.feedback.isCorrect ? "Correct" : `Wrong (${h.feedback.actualLabel || "?"})`) : "-"}</td>
                            <td style={{ color: "#5f5b51" }}>{new Date(h.createdAt).toLocaleString()}</td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
                {history.length === 0 && (
                  <div className="empty">No predictions yet. Upload an image from the Classify tab.</div>
                )}
              </div>
            </div>
          )}

          {!isEmbed && tab === "models" && (
            <div className="grid">
              {Object.entries(bench?.models || {}).map(([k, m]) => (
                <div className="card" key={k}>
                  <h3>
                    {m.display_name || NAMES[k] || k}
                    <span className="pill">
                      {m.loaded ? `Live · ${m.runtime}${m.quantized ? " INT8" : ""}` : "Not loaded"}
                    </span>
                  </h3>
                  <p className="sub">
                    {m.architecture}
                    {m.model_size_mb ? ` · ${m.model_size_mb} MB` : ""}
                  </p>
                  <div className="mrow">
                    <i style={{ background: `${MC[k] || "#1f6b45"}22`, color: MC[k] || "#1f6b45" }}><Trophy size={18} /></i>
                    <div>
                      <b><Count to={(m.test_accuracy || 0) * 100} dec={2} suffix="%" /></b>
                      <span>Reference FP32 test accuracy ({bench?.test_split_size || 1473} images)</span>
                    </div>
                  </div>
                  <div className="mrow">
                    <i style={{ background: `${MC[k] || "#1f6b45"}22`, color: MC[k] || "#1f6b45" }}><Sparkles size={18} /></i>
                    <div>
                      <b>{m.test_macro_f1}</b>
                      <span>Macro F1 · Ensemble weight: {m.loaded ? `${(m.normalized_weight * 100).toFixed(1)}%` : "0% (offline)"}</span>
                    </div>
                  </div>
                  {CLASSES.map((c, i) => (
                    <div className="bar" key={c}>
                      <div className="t"><span>{c} F1</span><span>{m.per_class_f1?.[i] ?? "-"}</span></div>
                      <div className="track">
                        <div className="fill" style={{ width: `${(m.per_class_f1?.[i] || 0) * 100}%`, background: COLORS[c] }} />
                      </div>
                    </div>
                  ))}
                </div>
              ))}

              <div className="card" style={{ gridColumn: "1 / -1" }}>
                <h3>How is the final verdict decided?</h3>
                <p className="sub">
                  Instead of winner-take-all raw confidence, both loaded models contribute directly through <strong>weighted soft-voting</strong> proportional to their validation Macro F1 scores:
                </p>
                <div className="formula-box">
                  P_ensemble(c) = (w_resnet50 * P_resnet50(c) + w_vit * P_vit(c)) / (w_resnet50 + w_vit)
                </div>
                <p className="sub" style={{ marginTop: 12, marginBottom: 0 }}>
                  Default weights: <code>ResNet50 = 0.9611 (50.2%)</code> and <code>ViT-B/16 = 0.9531 (49.8%)</code>. Optional temperature scaling (<code>RESNET_TEMP</code>, <code>VIT_TEMP</code>) is supported on the ML service for probability calibration.
                </p>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
