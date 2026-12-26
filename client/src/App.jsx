import { useState, useEffect, useRef, useMemo } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  PieChart, Pie, Cell, AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";
import {
  ScanLine, LayoutDashboard, History, Cpu, ImagePlus, Trash2, Recycle, Sparkles,
  CheckCircle2, AlertTriangle, Activity, Layers, Target, Wand2, Camera,
  Download, ThumbsUp, ThumbsDown, Scale, Search, ShieldCheck, ArrowRight, X,
  Zap,
} from "lucide-react";
import { compressImageFile } from "./imageUtils.js";
import CameraModal from "./CameraModal.jsx";

const API = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? "/api" : "http://localhost:5000/api")
).replace(/\/+$/, "");

const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const FEEDBACK_CLASSES = ["ewaste", "metal", "organic", "plastic", "paper", "glass", "cardboard", "other"];

const COLORS = { ewaste: "#dc2626", metal: "#0b7fab", organic: "#16a34a", plastic: "#2563eb" };
const BIN_LABELS = {
  ewaste: "E-waste · Red bin",
  metal: "Metal · Blue bin",
  organic: "Organic · Green bin",
  plastic: "Recyclable · Blue bin",
};
const BIN_SHORT = {
  ewaste: "Red / E-waste",
  metal: "Blue / Metal",
  organic: "Green / Wet",
  plastic: "Blue / Dry",
};
const EXAMPLES = {
  ewaste: "Batteries, cables, chargers, phones",
  metal: "Aluminum cans, tins, foil, scrap",
  organic: "Fruit peels, food scraps, garden waste",
  plastic: "Bottles, containers, packaging, jugs",
};
const TIPS = {
  ewaste: "Do not put in household trash. Remove loose batteries and drop off at an authorized e-waste collection point or take-back program.",
  metal: "Rinse and dry cleanly, then place in the dry/metal recycling bin or hand over to a local scrap recycler.",
  organic: "Put in the wet waste bin or compost directly. Keep plastic bags out so the organic matter decomposes cleanly.",
  plastic: "Put it in the blue recycling bin. Rinse and crush it first, and keep heavily soiled plastics separate.",
};
const NAMES = { resnet50: "ResNet50", vit: "ViT-B/16", ensemble: "Ensemble" };
const MC = { resnet50: "#14633a", vit: "#2563eb", ensemble: "#0d3b26" };

const DEFAULT_RECENT_PREVIEW = [
  { name: "Banana peel", label: "organic" },
  { name: "Old battery", label: "ewaste" },
  { name: "Aluminum soda can", label: "metal" },
];

const DEFAULT_BENCH = {
  test_split_size: 1473,
  ensemble_method: "weighted_soft_vote",
  ensemble_active: false,
  models: {
    resnet50: {
      display_name: "ResNet50",
      architecture: "CNN · torchvision ResNet50 (224×224)",
      test_accuracy: 0.9599,
      test_macro_f1: 0.9611,
      per_class_f1: [0.9779, 0.9568, 0.9661, 0.9436],
      loaded: false,
      normalized_weight: 0,
    },
    vit: {
      display_name: "ViT-B/16",
      architecture: "Transformer · vit_base_patch16_224 (224×224)",
      test_accuracy: 0.9518,
      test_macro_f1: 0.9531,
      per_class_f1: [0.9755, 0.9415, 0.9631, 0.9321],
      loaded: false,
      normalized_weight: 0,
    },
  },
};

const LOCAL_HISTORY_KEY = "wasteai_predictions_v1";
const pct = (v, d = 1) => `${((v || 0) * 100).toFixed(d)}%`;
const tooltipStyle = {
  background: "#ffffff",
  border: "1px solid rgba(13,59,38,0.12)",
  borderRadius: 12,
  color: "#0f2419",
  boxShadow: "0 12px 26px -10px rgba(0,0,0,0.16)",
  fontSize: 12.5,
};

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
    if (isSingle) singleModelCount++;
    else {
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

function GaugeRing({ value, color }) {
  const [p, setP] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setP(value || 0), 80);
    return () => clearTimeout(t);
  }, [value]);
  const r = 62;
  const C = 2 * Math.PI * r;
  return (
    <div className="ring">
      <svg width="156" height="156" viewBox="0 0 156 156">
        <circle cx="78" cy="78" r={r} fill="none" stroke="var(--surface-alt)" strokeWidth="12" />
        <circle
          className="arc"
          cx="78"
          cy="78"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={C * (1 - p)}
        />
      </svg>
      <div className="ring-center">
        <div>
          <span className="ring-num"><Count to={(value || 0) * 100} suffix="%" /></span>
          <span className="ring-sub">CONFIDENCE</span>
        </div>
      </div>
    </div>
  );
}

const KpiCard = ({ icon: I, color, label, children, hint }) => (
  <div className="card kpi-card">
    <div className="kpi-top">
      <span className="kpi-label">{label}</span>
      <span className="kpi-icon" style={{ background: `${color}18`, color }}><I size={18} /></span>
    </div>
    <div className="kpi-val">{children}</div>
    <div className="kpi-hint">{hint}</div>
  </div>
);

export default function App() {
  const isEmbed = useMemo(() => new URLSearchParams(window.location.search).get("embed") === "true", []);
  const [tab, setTab] = useState("home"); // home | dashboard | history | models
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
  const [cameraOpen, setCameraOpen] = useState(false);
  const [selectedCat, setSelectedCat] = useState(null);
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("waking");
  const [backendMode, setBackendMode] = useState("detecting");
  const [dbConnected, setDbConnected] = useState(true);
  const [installPrompt, setInstallPrompt] = useState(null);
  const [fbState, setFbState] = useState("idle");
  const [actualLabel, setActualLabel] = useState("other");
  const [fbComment, setFbComment] = useState("");
  const inp = useRef();

  const goToSection = (sectionId) => {
    if (tab !== "home") {
      setTab("home");
      setTimeout(() => {
        document.getElementById(sectionId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    } else {
      document.getElementById(sectionId)?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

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
        // Keep cached benchmark
      }
      return true;
    }
    return refreshExpress();
  };

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const healthRes = await fetch(`${API}/health`);
        const ct = healthRes.headers.get("content-type") || "";
        if (healthRes.ok && ct.includes("application/json")) {
          const hj = await healthRes.json();
          if (typeof hj.dbConnected === "boolean" && active) {
            setBackendMode("express");
            setDbConnected(hj.dbConnected);
            const ok = await refreshExpress();
            try {
              const wRes = await fetch(`${API}/wake`);
              if (wRes.ok && active) {
                const w = await wRes.json();
                setDbConnected(Boolean(w.dbConnected));
                setMlInfo(w.ml || null);
                setStatus(w.mlConnected && w.ml?.models?.length > 0 && ok ? "online" : "degraded");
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
        // Fall through to direct ML check
      }

      try {
        const mlRes = await fetch("/health");
        if (mlRes.ok) {
          const mj = await mlRes.json();
          if (Array.isArray(mj.models) && active) {
            setBackendMode("ml-direct");
            setDbConnected(false);
            setMlInfo(mj);
            refreshLocal();
            const bRes = await fetch("/benchmark").catch(() => null);
            if (bRes?.ok && active) setBench(await bRes.json());
            setStatus(mj.models.length > 0 ? "online" : "degraded");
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

  const pick = async (f, autoScroll = false) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Please select a valid image file (JPG, PNG, or WebP).");
      return;
    }
    setError("");
    setData(null);
    setFbState("idle");
    try {
      const compressed = await compressImageFile(f, 640, 0.95);
      // Display the crisp original image in the preview frame (zero compression artifacts)
      setPreview((prev) => {
        if (prev && prev.startsWith("blob:")) URL.revokeObjectURL(prev);
        return URL.createObjectURL(f);
      });
      setFile(compressed);
      if (autoScroll) {
        goToSection("scanner");
      }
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
      setError(err.message || "Server is waking up or unreachable. Please retry in a few seconds.");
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
  const modelProb = (m, k) => (data?.results?.find((x) => x.model === m)?.probabilities?.[k] || 0) * 100;
  const ensembleProb = (k) => (final?.probabilities?.[k] || 0) * 100;

  const cmpData = hasBothModels
    ? CLASSES.map((c) => ({
        name: c,
        ResNet50: +modelProb("resnet50", c).toFixed(1),
        "ViT-B/16": +modelProb("vit", c).toFixed(1),
        Ensemble: +ensembleProb(c).toFixed(1),
      }))
    : [];

  // Live hero preview card uses latest scan when available, crisp sample otherwise
  const heroPreview = final
    ? {
        item: data.filename || "Uploaded photo",
        label: final.label,
        confidence: final.confidence,
        tip: TIPS[final.label],
      }
    : {
        item: "Plastic water bottle",
        label: "plastic",
        confidence: 0.92,
        tip: "Put it in the blue bin. Rinse and crush it first.",
      };

  const heroRecent =
    history.length > 0
      ? history.slice(0, 3).map((h) => ({
          name: h.filename || "Scanned item",
          label: finalOf(h)?.label || "plastic",
        }))
      : DEFAULT_RECENT_PREVIEW;

  const totalCount = stats?.total || 0;
  const pieData = CLASSES.map((c) => ({ name: c, value: stats?.classCounts?.[c] || 0 }));
  const hasPieData = pieData.some((d) => d.value > 0);
  const topClass = totalCount
    ? Object.entries(stats?.classCounts || {}).sort((a, b) => b[1] - a[1])[0]?.[0] || "-"
    : "-";
  const activeConfBars = ["ensemble", "resnet50", "vit"]
    .filter((k) => typeof stats?.avgConf?.[k] === "number")
    .map((k) => ({ name: NAMES[k] || k, key: k, value: +(stats.avgConf[k] * 100).toFixed(1) }));
  const loadedModels =
    mlInfo?.models ||
    Object.entries(bench?.models || {}).filter(([, m]) => m.loaded).map(([k]) => k);

  const classCountsMap = useMemo(() => {
    const counts = { all: history.length, ewaste: 0, metal: 0, organic: 0, plastic: 0 };
    for (const h of history) {
      const lbl = finalOf(h)?.label;
      if (lbl && lbl in counts) counts[lbl]++;
    }
    return counts;
  }, [history]);

  const filteredHistory = useMemo(() => {
    const q = search.trim().toLowerCase();
    return history.filter((h) => {
      const lbl = finalOf(h)?.label;
      if (filter !== "all" && lbl !== filter) return false;
      if (q && !(h.filename || "").toLowerCase().includes(q) && !(lbl || "").toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [history, filter, search]);

  const statusText = {
    online: loadedModels.length >= 2 ? "Ensemble Live" : "Live",
    waking: "Waking…",
    degraded: mlInfo?.models?.length === 0 ? "No Model" : "Partial",
    offline: "Offline",
  }[status];

  const dockNav = [
    ["home", "Home", ScanLine],
    ["dashboard", "Dashboard", LayoutDashboard],
    ["history", "History", History],
    ["models", "Models", Cpu],
  ];

  const scannerBlock = (
    <>
      <div className="card elevated">
        <input ref={inp} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files?.[0])} />

        {!preview ? (
          <div
            className={`dropzone ${over ? "over" : ""}`}
            onClick={() => inp.current.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]); }}
          >
            <div className="drop-icon"><Camera size={30} /></div>
            <h3>Snap a photo or upload waste image</h3>
            <p>Opens your real device camera with permission, or drag &amp; drop JPG, PNG, WebP</p>
            <div className="drop-actions" onClick={(e) => e.stopPropagation()}>
              <button type="button" className="eco-btn mint" onClick={() => setCameraOpen(true)}>
                <Camera size={17} /> Open Camera
              </button>
              <button type="button" className="eco-btn forest" onClick={() => inp.current.click()}>
                <ImagePlus size={17} /> Choose File
              </button>
            </div>
            <div className="drop-note"><ShieldCheck size={14} /> Processed safely · Transparent backgrounds cleaned automatically</div>
          </div>
        ) : (
          <div className="preview-stage">
            <div className="preview-frame">
              <img src={preview} alt="Selected waste item" />
              {loading && (
                <>
                  <div className="reticle">
                    <span className="tl" /><span className="tr" /><span className="bl" /><span className="br" />
                  </div>
                  <div className="scan-overlay"><div className="scan-beam" /></div>
                </>
              )}
            </div>
            <div>
              <div className="sec-eyebrow" style={{ marginBottom: 2 }}>Ready to sort</div>
              <h3 className="file-title">{file?.name}</h3>
              <div className="badge-row">
                <span className="badge neutral mono">{((file?.size || 0) / 1024).toFixed(0)} KB</span>
                <span className="badge neutral">224×224 normalized</span>
              </div>
              <div className="action-row">
                <button className="eco-btn mint" onClick={classify} disabled={loading}>
                  {loading ? <span className="spin" /> : <Wand2 size={17} />}
                  {loading ? "Classifying…" : "Classify Waste"}
                </button>
                <button className="eco-btn outline" onClick={() => setCameraOpen(true)} disabled={loading}>
                  <Camera size={16} /> Retake with Camera
                </button>
                <button
                  className="eco-btn danger-outline"
                  onClick={() => { setPreview(null); setFile(null); setData(null); setFbState("idle"); setError(""); }}
                >
                  <X size={16} /> Clear
                </button>
              </div>
            </div>
          </div>
        )}

        {error && (
          <div className="error-box">
            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}
      </div>

      {data && final && (
        <>
          <div className="card elevated verdict-card">
            <GaugeRing value={final.confidence} color={COLORS[final.label] || "#16a34a"} />
            <div className="verdict-body">
              <div className="sec-eyebrow" style={{ marginBottom: 0 }}>
                {hasBothModels ? "Weighted Ensemble Verdict" : "AI Classification Verdict"}
              </div>
              <div className="verdict-title" style={{ color: COLORS[final.label] || "var(--forest)" }}>
                {final.label}
              </div>
              <div className="badge-row">
                <span className={`badge ${hasBothModels ? (final.agree ? "ok" : "warn") : "ok"}`}>
                  {hasBothModels ? (
                    <>
                      {final.agree ? <CheckCircle2 size={13} /> : <Scale size={13} />}
                      {final.agree ? "Both models agree" : "Models split · weighted soft-vote"}
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={13} />
                      {NAMES[data.results[0]?.model] || data.results[0]?.model} · {data.results[0]?.quantized ? "INT8 ONNX" : "FP32 Exact"}
                    </>
                  )}
                </span>
                <span className="badge neutral">{BIN_LABELS[final.label] || final.label}</span>
                {typeof data.results?.[0]?.latency_ms === "number" && (
                  <span className="badge neutral mono">{data.results.reduce((s, r) => s + (r.latency_ms || 0), 0).toFixed(0)} ms</span>
                )}
                {final.confidence < 0.65 && (
                  <span className="badge warn"><AlertTriangle size={13} /> Low confidence — inspect manually</span>
                )}
              </div>

              {hasBothModels && (
                <>
                  <div className="contrib-bar">
                    {data.results.map((r) => (
                      <div
                        key={r.model}
                        className="contrib-seg"
                        style={{
                          width: `${(final.weights_used?.[r.model] || 0) * 100}%`,
                          background: MC[r.model] || "#14633a",
                        }}
                      />
                    ))}
                  </div>
                  <div className="contrib-list">
                    {data.results.map((r) => (
                      <span key={r.model} className="contrib-chip mono">
                        <span className="cat-dot" style={{ background: MC[r.model] || "#14633a" }} />
                        {NAMES[r.model] || r.model} {((final.weights_used?.[r.model] || 0) * 100).toFixed(1)}% → {r.label} ({pct(r.confidence)})
                      </span>
                    ))}
                  </div>
                </>
              )}

              <div className="directive-box" style={{ borderLeftColor: COLORS[final.label] || "var(--forest)" }}>
                <Recycle size={18} style={{ flexShrink: 0, marginTop: 2, color: COLORS[final.label] || "var(--forest)" }} />
                <div><b>Where it goes: </b>{TIPS[final.label]}</div>
              </div>

              <div className="feedback-bar">
                {fbState === "sent" ? (
                  <span className="fb-done">
                    <CheckCircle2 size={15} /> Feedback saved{backendMode === "ml-direct" ? " in browser history." : " to MongoDB."}
                  </span>
                ) : fbState === "no-db" ? (
                  <span className="fb-warn">
                    <AlertTriangle size={15} /> Feedback skipped — database is currently offline.
                  </span>
                ) : (
                  <>
                    <div className="fb-row">
                      <span>Was this prediction accurate?</span>
                      <button type="button" className="fb-btn ok" disabled={fbState === "sending"} onClick={() => sendFeedback(true)}>
                        <ThumbsUp size={13} /> Accurate
                      </button>
                      <button type="button" className="fb-btn bad" disabled={fbState === "sending"} onClick={() => setFbState("correcting")}>
                        <ThumbsDown size={13} /> Incorrect
                      </button>
                    </div>
                    {fbState === "correcting" && (
                      <div className="fb-form">
                        <select value={actualLabel} onChange={(e) => setActualLabel(e.target.value)}>
                          {FEEDBACK_CLASSES.map((c) => <option key={c} value={c}>Actual: {c}</option>)}
                        </select>
                        <input
                          type="text"
                          placeholder="Optional note…"
                          value={fbComment}
                          onChange={(e) => setFbComment(e.target.value)}
                          maxLength={200}
                        />
                        <button type="button" className="eco-btn forest sm" onClick={() => sendFeedback(false)}>Save</button>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          </div>

          <div className={data.results.length >= 2 ? "grid-2" : ""} style={data.results.length === 1 ? { marginTop: 18 } : undefined}>
            {data.results.map((m) => (
              <div className="card" key={m.model}>
                <div className="card-head">
                  <div>
                    <h3>{NAMES[m.model] || m.model}</h3>
                    <p className="card-sub">
                      Macro F1 {m.test_macro_f1}
                      {typeof m.latency_ms === "number" ? ` · ${m.latency_ms} ms` : ""}
                      {typeof final.weights_used?.[m.model] === "number" ? ` · ${(final.weights_used[m.model] * 100).toFixed(1)}% weight` : ""}
                    </p>
                  </div>
                  <span className="badge neutral">{m.quantized ? "INT8 ONNX" : "FP32 Exact"}</span>
                </div>
                <div className="model-pred-line">
                  <span className="model-pred-label" style={{ color: COLORS[m.label] }}>{m.label}</span>
                  <span className="model-pred-conf" style={{ color: COLORS[m.label] }}>{pct(m.confidence)}</span>
                </div>
                {CLASSES.map((c) => {
                  const isWin = c === m.label;
                  return (
                    <div className="prob-row" key={c}>
                      <div className="prob-top">
                        <span className={`prob-name ${isWin ? "win" : ""}`}>
                          <span className="cat-dot" style={{ background: COLORS[c] }} />
                          {c}
                        </span>
                        <span className="mono" style={{ fontWeight: isWin ? 700 : 500 }}>{pct(m.probabilities?.[c])}</span>
                      </div>
                      <div className="prob-track">
                        <div className="prob-fill" style={{ width: `${(m.probabilities?.[c] || 0) * 100}%`, background: COLORS[c] }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>

          {hasBothModels && !isEmbed && (
            <div className="card" style={{ marginTop: 18 }}>
              <div className="card-head">
                <div>
                  <h3>Model &amp; Ensemble Comparison</h3>
                  <p className="card-sub">Class-wise probability contribution from ResNet50, ViT-B/16, and weighted soft-vote (%)</p>
                </div>
              </div>
              <div style={{ height: 280 }}>
                <ResponsiveContainer>
                  <BarChart data={cmpData}>
                    <CartesianGrid stroke="rgba(13,59,38,0.08)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" stroke="#65786d" tickLine={false} axisLine={false} />
                    <YAxis stroke="#65786d" unit="%" tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend />
                    <Bar dataKey="ResNet50" fill={MC.resnet50} radius={[6, 6, 0, 0]} />
                    <Bar dataKey="ViT-B/16" fill={MC.vit} radius={[6, 6, 0, 0]} />
                    <Bar dataKey="Ensemble" fill={MC.ensemble} radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}
    </>
  );

  return (
    <div className="app">
      {!isEmbed && (
        <header className="site-header">
          <div className="header-inner">
            <button type="button" className="brand" onClick={() => setTab("home")}>
              <span className="brand-sq"><Recycle size={18} /></span>
              <b>WasteAI</b>
            </button>

            <nav className="header-nav" aria-label="Main navigation">
              <button type="button" className="h-link" onClick={() => goToSection("categories")}>Categories</button>
              <button type="button" className="h-link" onClick={() => goToSection("how-it-works")}>How it works</button>
              <button type="button" className={`h-link ${tab === "dashboard" ? "on" : ""}`} onClick={() => setTab("dashboard")}>Dashboard</button>
              <button type="button" className={`h-link ${tab === "history" ? "on" : ""}`} onClick={() => setTab("history")}>History</button>
              <button type="button" className={`h-link ${tab === "models" ? "on" : ""}`} onClick={() => setTab("models")}>Models</button>
            </nav>

            <div className="header-actions">
              <span className="live-pill" title={backendMode === "ml-direct" ? "Direct ML mode (browser history)" : "API backend connected"}>
                <span className={`status-dot ${status === "offline" ? "off" : status === "online" ? "" : "wake"}`} />
                <span className="live-pill-text">{statusText}</span>
              </span>
              {installPrompt && (
                <button type="button" className="eco-btn dark-outline sm" onClick={handleInstall}>
                  <Download size={14} /> Install
                </button>
              )}
              <button type="button" className="eco-btn mint sm" onClick={() => goToSection("scanner")}>
                Try it
              </button>
            </div>
          </div>
        </header>
      )}

      {/* EMBEDDED MODE (?embed=true) */}
      {isEmbed && (
        <main className="section embed-main">
          {scannerBlock}
        </main>
      )}

      {/* HOME: EcoSort-Inspired Deep Forest Hero + Live Scanner + Categories + How It Works */}
      {!isEmbed && tab === "home" && (
        <>
          <section className="hero">
            <div className="hero-inner">
              <div>
                <h1 className="hero-title">Know where waste goes before it hits the bin.</h1>
                <p className="hero-sub">
                  Snap or upload any item and get an instant AI sort: e-waste, metal, organic, or plastic. Powered by a ResNet50 &amp; ViT-B/16 weighted ensemble for homes, schools, and campuses.
                </p>
                <div className="hero-ctas">
                  <button type="button" className="eco-btn mint" onClick={() => setCameraOpen(true)}>
                    <Camera size={18} /> Classify an item
                  </button>
                  <button type="button" className="eco-btn forest-soft" onClick={() => goToSection("categories")}>
                    See categories
                  </button>
                </div>
              </div>

              <div className="showcase-card" aria-label="Live classification preview">
                <div className="showcase-eyebrow">Classify an item</div>
                <div className="showcase-search">{heroPreview.item}</div>

                <div className="showcase-result">
                  <div className="sr-title">
                    <span className="sr-dot" style={{ background: COLORS[heroPreview.label] || "#2563eb" }} />
                    <span>{heroPreview.label === "plastic" ? "Recyclable" : heroPreview.label}</span>
                  </div>
                  <p className="sr-tip">{heroPreview.tip}</p>
                  <div className="sr-conf-label">
                    <span>Confidence {Math.round(heroPreview.confidence * 100)}%</span>
                    <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>{heroPreview.label}</span>
                  </div>
                  <div className="sr-track">
                    <div
                      className="sr-fill"
                      style={{
                        width: `${Math.min(100, Math.round(heroPreview.confidence * 100))}%`,
                        background: COLORS[heroPreview.label] || "#2563eb",
                      }}
                    />
                  </div>
                </div>

                <div className="showcase-eyebrow" style={{ marginBottom: 4 }}>Recent</div>
                <div className="showcase-recent-list">
                  {heroRecent.map((item, idx) => (
                    <div className="recent-row" key={idx}>
                      <span className="recent-item">{item.name}</span>
                      <span className="recent-tag" style={{ color: COLORS[item.label] || "#16a34a" }}>
                        {BIN_LABELS[item.label] || item.label}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </section>

          <section id="scanner" className="section">
            <div className="section-head">
              <div>
                <div className="sec-eyebrow">Live AI Scanner</div>
                <h2>Open camera or upload a photo</h2>
                <p>Use your live webcam/phone camera with permission, or drop an image to classify instantly.</p>
              </div>
              <span className="badge ok">
                <Zap size={13} />
                {loadedModels.length >= 2 ? "ResNet50 + ViT Ensemble" : loadedModels[0] ? `${NAMES[loadedModels[0]] || loadedModels[0]} Live` : "ONNX Engine"}
              </span>
            </div>

            {status === "waking" && (
              <div className="notice warn">
                <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                <span>Waking up the AI server on Render Free Tier — first scan may take ~30 seconds.</span>
              </div>
            )}
            {status === "degraded" && (
              <div className="notice warn">
                <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                <span>Partial connection — waiting for ML model{!dbConnected && backendMode === "express" ? " and MongoDB" : ""}.</span>
              </div>
            )}
            {status === "online" && loadedModels.length === 1 && (
              <div className="notice info">
                <Sparkles size={15} style={{ flexShrink: 0, color: "var(--forest)" }} />
                <span>
                  Running <strong>{NAMES[loadedModels[0]] || loadedModels[0]}</strong> with horizontal-flip TTA (prefers exact FP32 ONNX). Set <code>VIT_MODEL_URL</code> on the ML service to activate dual-model weighted soft-voting automatically.
                </span>
              </div>
            )}

            {scannerBlock}
          </section>

          <section id="categories" className="section-alt">
            <div className="section">
              <div className="section-head">
                <div>
                  <div className="sec-eyebrow">Supported Categories</div>
                  <h2>Four waste streams, clear bin rules</h2>
                  <p>Know immediately which bin each item belongs to and how to prepare it before disposal.</p>
                </div>
              </div>

              <div className="grid-4">
                {CLASSES.map((c) => (
                  <button
                    type="button"
                    className={`cat-card ${selectedCat === c ? "selected" : ""}`}
                    key={c}
                    onClick={() => {
                      setSelectedCat(c);
                      setTimeout(() => goToSection("scanner"), 140);
                    }}
                  >
                    <div className="cat-photo-wrap">
                      <img
                        src={`./categories/${c}.jpg`}
                        alt={`${c} waste examples`}
                        className="cat-photo"
                        loading="lazy"
                      />
                      <span className="cat-photo-bin" style={{ background: COLORS[c] }}>
                        {BIN_SHORT[c]}
                      </span>
                    </div>
                    <div className="cat-body">
                      <div className="cat-body-head">
                        <div className="cat-swatch" style={{ background: COLORS[c] }}>
                          <Recycle size={17} />
                        </div>
                        <h3>{c}</h3>
                      </div>
                      <div className="ex">{EXAMPLES[c]}</div>
                      <p>{TIPS[c]}</p>
                      <span className="cat-cta">
                        Scan {c} <ArrowRight size={13} />
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </section>

          <section id="how-it-works" className="section">
            <div className="section-head">
              <div>
                <div className="sec-eyebrow">How It Works</div>
                <h2>From photo to sorted bin in seconds</h2>
              </div>
              <button type="button" className="eco-btn forest sm" onClick={() => setTab("models")}>
                View Model Lab <ArrowRight size={15} />
              </button>
            </div>

            <div className="grid-3">
              <div className="step-card">
                <div className="step-num">01</div>
                <h3>Capture or Upload</h3>
                <p>Open the live in-browser camera with permission or upload any JPG/PNG/WebP image. Frames are resized &amp; EXIF-corrected automatically.</p>
              </div>
              <div className="step-card">
                <div className="step-num">02</div>
                <h3>Weighted Ensemble Inference</h3>
                <p>ResNet50 (CNN, 50.2%) and ViT-B/16 (Transformer, 49.8%) evaluate class probabilities and combine via weighted soft-voting.</p>
              </div>
              <div className="step-card">
                <div className="step-num">03</div>
                <h3>Actionable Guidance &amp; Analytics</h3>
                <p>Get the predicted waste stream, confidence score, recycling instruction, and save tester feedback to track real-world accuracy.</p>
              </div>
            </div>
          </section>
        </>
      )}

      {/* DASHBOARD VIEW */}
      {!isEmbed && tab === "dashboard" && (
        <>
          <div className="page-banner">
            <div className="page-banner-inner">
              <div>
                <div className="banner-eyebrow">Live Telemetry</div>
                <h1>Analytics Dashboard</h1>
                <p>Real-time class distribution, ensemble agreement, confidence averages, and human tester accuracy.</p>
              </div>
              <div className="banner-chips">
                <span className="dark-chip"><ShieldCheck size={13} />{backendMode === "ml-direct" ? "Browser History" : "MongoDB Sync"}</span>
                <button type="button" className="eco-btn mint sm" onClick={() => goToSection("scanner")}>
                  <Camera size={14} /> New Scan
                </button>
              </div>
            </div>
          </div>

          <main className="section compact">
            <div className="grid-4">
              <KpiCard icon={Activity} color="#16a34a" label="Total Scans" hint={backendMode === "ml-direct" ? "Saved in browser" : "Aggregated in MongoDB"}>
                <Count to={totalCount} />
              </KpiCard>
              <KpiCard icon={Target} color="#2563eb" label="Ensemble Agreement" hint={`${stats?.dualModelCount || 0} dual-model scans`}>
                {typeof stats?.agreeRate === "number" ? <Count to={stats.agreeRate * 100} suffix="%" /> : "N/A"}
              </KpiCard>
              <KpiCard icon={CheckCircle2} color="#14633a" label="Tester Accuracy" hint={`${stats?.feedbackTotal || 0} feedback ratings`}>
                {stats?.feedbackTotal ? <Count to={stats.feedbackCorrectRate * 100} suffix="%" /> : "—"}
              </KpiCard>
              <KpiCard icon={Layers} color={COLORS[topClass] || "#2563eb"} label="Top Category" hint="Most detected class">
                <span style={{ textTransform: "capitalize" }}>{topClass}</span>
              </KpiCard>
            </div>

            <div className="grid-2">
              <div className="card">
                <div className="card-head">
                  <div>
                    <h3>Class Distribution</h3>
                    <p className="card-sub">Share of final ensemble verdicts across waste streams</p>
                  </div>
                </div>
                {hasPieData ? (
                  <div style={{ height: 270 }}>
                    <ResponsiveContainer>
                      <PieChart>
                        <Pie data={pieData} dataKey="value" innerRadius={64} outerRadius={100} paddingAngle={4} stroke="none">
                          {CLASSES.map((c) => <Cell key={c} fill={COLORS[c]} />)}
                        </Pie>
                        <Tooltip contentStyle={tooltipStyle} />
                        <Legend />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="empty-state">
                    <div className="empty-icon"><Layers size={22} /></div>
                    <b>No scans recorded yet</b>
                    <p>Classify an item to populate your analytics charts.</p>
                    <button type="button" className="eco-btn mint sm" onClick={() => goToSection("scanner")}>Open Scanner</button>
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-head">
                  <div>
                    <h3>Average Confidence</h3>
                    <p className="card-sub">Mean softmax confidence per active model</p>
                  </div>
                </div>
                {activeConfBars.length > 0 ? (
                  <div style={{ height: 270 }}>
                    <ResponsiveContainer>
                      <BarChart data={activeConfBars}>
                        <CartesianGrid stroke="rgba(13,59,38,0.08)" strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="name" stroke="#65786d" tickLine={false} axisLine={false} />
                        <YAxis stroke="#65786d" domain={[0, 100]} unit="%" tickLine={false} axisLine={false} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Bar dataKey="value" radius={[8, 8, 0, 0]} maxBarSize={68}>
                          {activeConfBars.map((b) => <Cell key={b.key} fill={MC[b.key] || "#14633a"} />)}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="empty-state">
                    <div className="empty-icon"><Activity size={22} /></div>
                    <b>Awaiting scan data</b>
                    <p>Confidence stats appear after your first classification.</p>
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-head">
                  <div>
                    <h3>7-Day Activity</h3>
                    <p className="card-sub">Daily scan volume (UTC calendar days)</p>
                  </div>
                </div>
                <div style={{ height: 270 }}>
                  <ResponsiveContainer>
                    <AreaChart data={stats?.timeline || []}>
                      <defs>
                        <linearGradient id="ecoArea" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#16a34a" stopOpacity={0.35} />
                          <stop offset="100%" stopColor="#16a34a" stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="rgba(13,59,38,0.08)" strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="date" stroke="#65786d" tickLine={false} axisLine={false} />
                      <YAxis stroke="#65786d" allowDecimals={false} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Area type="monotone" dataKey="count" stroke="#16a34a" strokeWidth={2.5} fill="url(#ecoArea)" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <div>
                    <h3>Per-Class F1 Radar</h3>
                    <p className="card-sub">Reference evaluation on {bench?.test_split_size || 1473} test images</p>
                  </div>
                </div>
                <div style={{ height: 270 }}>
                  <ResponsiveContainer>
                    <RadarChart
                      data={CLASSES.map((c, i) => ({
                        c,
                        ResNet50: bench?.models?.resnet50?.per_class_f1?.[i] || 0,
                        "ViT-B/16": bench?.models?.vit?.per_class_f1?.[i] || 0,
                      }))}
                    >
                      <PolarGrid stroke="rgba(13,59,38,0.12)" />
                      <PolarAngleAxis dataKey="c" stroke="#65786d" />
                      <Radar dataKey="ResNet50" stroke={MC.resnet50} fill={MC.resnet50} fillOpacity={0.28} />
                      <Radar dataKey="ViT-B/16" stroke={MC.vit} fill={MC.vit} fillOpacity={0.22} />
                      <Legend />
                      <Tooltip contentStyle={tooltipStyle} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </main>
        </>
      )}

      {/* HISTORY VIEW */}
      {!isEmbed && tab === "history" && (
        <>
          <div className="page-banner">
            <div className="page-banner-inner">
              <div>
                <div className="banner-eyebrow">Scan Archive</div>
                <h1>Prediction History</h1>
                <p>Search, filter, and audit every waste scan with ensemble votes and feedback ratings.</p>
              </div>
            </div>
          </div>

          <main className="section compact">
            <div className="card elevated">
              <div className="table-toolbar">
                <div className="filter-pills">
                  {["all", ...CLASSES].map((f) => (
                    <button key={f} className={`filter-pill ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>
                      <span>{f}</span>
                      <span className="pill-count">{classCountsMap[f] ?? 0}</span>
                    </button>
                  ))}
                </div>
                <div className="toolbar-right">
                  <div className="search-wrap">
                    <Search size={14} />
                    <input
                      type="text"
                      className="search-input"
                      placeholder="Search filename…"
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                    />
                  </div>
                  <button type="button" className="eco-btn danger-outline sm" onClick={clearHistory}>
                    <Trash2 size={14} /> Clear
                  </button>
                </div>
              </div>

              {error && (
                <div className="error-box" style={{ marginTop: 0, marginBottom: 14 }}>
                  <AlertTriangle size={15} /><span>{error}</span>
                </div>
              )}

              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Image</th>
                      <th>Verdict</th>
                      <th>Confidence</th>
                      <th>ResNet50</th>
                      <th>ViT-B/16</th>
                      <th>Agreement</th>
                      <th>Feedback</th>
                      <th>Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredHistory.map((h, i) => {
                      const f = finalOf(h);
                      const r = h.results?.find((m) => m.model === "resnet50");
                      const v = h.results?.find((m) => m.model === "vit");
                      const agr = h.singleModel || (h.results?.length || 0) < 2 ? "Single" : h.agree ? "Agree" : "Split";
                      return (
                        <tr key={h._id || i}>
                          <td style={{ fontWeight: 600 }}>{h.filename}</td>
                          <td><span className="class-chip" style={{ background: COLORS[f?.label] || "var(--forest)" }}>{f?.label || "—"}</span></td>
                          <td>
                            <div className="mini-conf mono">
                              <span>{f ? pct(f.confidence, 0) : "—"}</span>
                              <span className="mini-bar"><i style={{ width: `${(f?.confidence || 0) * 100}%`, background: COLORS[f?.label] || "var(--forest)" }} /></span>
                            </div>
                          </td>
                          <td className="mono">{r ? `${r.label} ${pct(r.confidence, 0)}` : "—"}</td>
                          <td className="mono">{v ? `${v.label} ${pct(v.confidence, 0)}` : "—"}</td>
                          <td><span className={`badge ${agr === "Split" ? "warn" : agr === "Agree" ? "ok" : "neutral"}`}>{agr}</span></td>
                          <td>
                            {h.feedback ? (
                              <span className={`badge ${h.feedback.isCorrect ? "ok" : "warn"}`}>
                                {h.feedback.isCorrect ? "✓ Correct" : `✕ ${h.feedback.actualLabel || "?"}`}
                              </span>
                            ) : "—"}
                          </td>
                          <td style={{ color: "var(--text-muted)", fontSize: 12.5 }}>{new Date(h.createdAt).toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {filteredHistory.length === 0 && (
                  <div className="empty-state">
                    <div className="empty-icon"><History size={22} /></div>
                    <b>{history.length === 0 ? "No scans recorded yet" : "No matching scans"}</b>
                    <p>{history.length === 0 ? "Capture or upload a photo to build your history." : "Try another search or category filter."}</p>
                    {history.length === 0 && (
                      <button type="button" className="eco-btn mint sm" onClick={() => goToSection("scanner")}>Open Scanner</button>
                    )}
                  </div>
                )}
              </div>
            </div>
          </main>
        </>
      )}

      {/* MODELS VIEW */}
      {!isEmbed && tab === "models" && (
        <>
          <div className="page-banner">
            <div className="page-banner-inner">
              <div>
                <div className="banner-eyebrow">Architecture Lab</div>
                <h1>Models &amp; Ensemble</h1>
                <p>Live ONNX runtime status, validation F1 scores, and weighted soft-voting architecture.</p>
              </div>
            </div>
          </div>

          <main className="section compact">
            <div className="grid-2" style={{ marginTop: 0 }}>
              {Object.entries(bench?.models || {}).map(([k, m]) => (
                <div className="card elevated" key={k}>
                  <div className="card-head">
                    <div>
                      <h3>{m.display_name || NAMES[k] || k}</h3>
                      <p className="card-sub">
                        {m.architecture}
                        {m.model_size_mb ? ` · ${m.model_size_mb} MB` : ""}
                      </p>
                    </div>
                    <span className={`badge ${m.loaded ? "ok" : "neutral"}`}>
                      {m.loaded ? `Live · ${m.quantized ? "INT8 ONNX" : "FP32 Exact"}` : "Standby"}
                    </span>
                  </div>

                  <div className="stat-pair">
                    <div className="stat-tile">
                      <span>Test Accuracy</span>
                      <b><Count to={(m.test_accuracy || 0) * 100} dec={2} suffix="%" /></b>
                    </div>
                    <div className="stat-tile">
                      <span>Macro F1</span>
                      <b>{m.test_macro_f1}</b>
                    </div>
                  </div>

                  <div className="prob-row" style={{ marginBottom: 16 }}>
                    <div className="prob-top">
                      <span className="prob-name win">Ensemble Weight</span>
                      <span className="mono" style={{ fontWeight: 700 }}>{m.loaded ? `${(m.normalized_weight * 100).toFixed(1)}%` : "0.0%"}</span>
                    </div>
                    <div className="prob-track">
                      <div className="prob-fill" style={{ width: `${m.loaded ? m.normalized_weight * 100 : 0}%`, background: MC[k] || "var(--forest)" }} />
                    </div>
                  </div>

                  {CLASSES.map((c, i) => (
                    <div className="prob-row" key={c}>
                      <div className="prob-top">
                        <span className="prob-name"><span className="cat-dot" style={{ background: COLORS[c] }} />{c} F1</span>
                        <span className="mono">{m.per_class_f1?.[i] ?? "—"}</span>
                      </div>
                      <div className="prob-track">
                        <div className="prob-fill" style={{ width: `${(m.per_class_f1?.[i] || 0) * 100}%`, background: COLORS[c] }} />
                      </div>
                    </div>
                  ))}
                </div>
              ))}
            </div>

            <div className="card" style={{ marginTop: 18 }}>
              <div className="card-head">
                <div>
                  <h3>Weighted Soft-Voting Pipeline</h3>
                  <p className="card-sub">Both models combine full class probabilities into one calibrated verdict.</p>
                </div>
              </div>
              <div className="pipeline">
                <div className="pipe-node"><b>1. Preprocess</b><span>EXIF fix · White alpha · 224×224</span></div>
                <ArrowRight size={18} className="pipe-arrow" />
                <div className="pipe-node"><b>2. Dual Inference</b><span>ResNet50 (50.2%) + ViT (49.8%)</span></div>
                <ArrowRight size={18} className="pipe-arrow" />
                <div className="pipe-node highlight"><b>3. Soft-Vote</b><span>Weighted probability average</span></div>
                <ArrowRight size={18} className="pipe-arrow" />
                <div className="pipe-node"><b>4. Bin Verdict</b><span>Confidence + disposal guide</span></div>
              </div>
              <div className="formula-box">
                P_ensemble(c) = (w_resnet50 · P_resnet50(c) + w_vit · P_vit(c)) / (w_resnet50 + w_vit)
              </div>
            </div>
          </main>
        </>
      )}

      {!isEmbed && (
        <footer className="site-footer">
          <div className="footer-inner">
            <span>WasteAI · ResNet50 &amp; ViT-B/16 Smart Waste Classifier</span>
            <span>Built by Prince Kumar · B.Tech CSE (AI/ML)</span>
          </div>
        </footer>
      )}

      {!isEmbed && (
        <nav className="mobile-dock" aria-label="Mobile navigation">
          {dockNav.map(([k, l, I]) => (
            <button key={k} className={`dock-btn ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>
              <I size={19} />
              <span>{l}</span>
            </button>
          ))}
        </nav>
      )}

      {/* REAL LIVE CAMERA MODAL (getUserMedia with permission!) */}
      {cameraOpen && (
        <CameraModal
          onCapture={(capturedFile) => {
            setCameraOpen(false);
            pick(capturedFile, true);
          }}
          onClose={() => setCameraOpen(false)}
          onFallbackFile={() => inp.current?.click()}
        />
      )}
    </div>
  );
}
