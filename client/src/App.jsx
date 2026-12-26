import { useState, useEffect, useRef, useMemo } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  PieChart, Pie, Cell, AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";
import {
  ScanLine, LayoutDashboard, History, Cpu, ImagePlus, Trash2, Recycle, Sparkles,
  CheckCircle2, AlertTriangle, Activity, Layers, Target, Wand2, Camera,
  Download, ThumbsUp, ThumbsDown, Scale, Sun, Moon, Search, ShieldCheck,
  ArrowRight, Leaf, X,
} from "lucide-react";
import { compressImageFile } from "./imageUtils.js";

const API = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? "/api" : "http://localhost:5000/api")
).replace(/\/+$/, "");

const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const FEEDBACK_CLASSES = ["ewaste", "metal", "organic", "plastic", "paper", "glass", "cardboard", "other"];
const COLORS = { ewaste: "#6d4aff", metal: "#0b7fab", organic: "#1f7a4c", plastic: "#c97a08" };
const EXAMPLES = {
  ewaste: "Batteries, cables, phones",
  metal: "Cans, tins, foil scrap",
  organic: "Food, peels, yard waste",
  plastic: "Bottles, wraps, jugs",
};
const NAMES = { resnet50: "ResNet50", vit: "ViT-B/16", ensemble: "Ensemble" };
const MC = { resnet50: "#178a5d", vit: "#6d4aff", ensemble: "#0b7fab" };
const TIPS = {
  ewaste: "Do not discard in household trash. Remove loose batteries and take the item to an authorized e-waste collection center or manufacturer take-back program.",
  metal: "Rinse and dry the item to prevent contamination, then place it in the dry/metal recycling bin or pass it to a local scrap recycler.",
  organic: "Place in the wet waste bin or compost directly. Avoid sealing it inside plastic bags, which prevents proper decomposition.",
  plastic: "Empty, rinse, and dry before recycling. Check the resin code (1–7) and keep heavily soiled or greasy films out of recycling.",
};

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
const THEME_KEY = "wasteai_theme_v1";
const pct = (v, d = 1) => `${((v || 0) * 100).toFixed(d)}%`;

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
  const r = 64;
  const C = 2 * Math.PI * r;
  return (
    <div className="ring">
      <svg width="162" height="162" viewBox="0 0 162 162">
        <circle cx="81" cy="81" r={r} fill="none" stroke="var(--surface-subtle)" strokeWidth="12" />
        <circle
          className="arc"
          cx="81"
          cy="81"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={C * (1 - p)}
          style={{ filter: `drop-shadow(0 0 8px ${color}55)` }}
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
      <span className="kpi-icon" style={{ background: `${color}1a`, color }}>
        <I size={18} />
      </span>
    </div>
    <div className="kpi-val">{children}</div>
    <div className="kpi-hint">{hint}</div>
  </div>
);

export default function App() {
  const isEmbed = useMemo(() => new URLSearchParams(window.location.search).get("embed") === "true", []);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem(THEME_KEY) || "light";
    } catch {
      return "light";
    }
  });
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
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("waking");
  const [backendMode, setBackendMode] = useState("detecting");
  const [dbConnected, setDbConnected] = useState(true);
  const [installPrompt, setInstallPrompt] = useState(null);
  const [fbState, setFbState] = useState("idle");
  const [actualLabel, setActualLabel] = useState("other");
  const [fbComment, setFbComment] = useState("");
  const inp = useRef();
  const cam = useRef();

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => setTheme((t) => (t === "light" ? "dark" : "light"));

  const tooltipStyle = useMemo(
    () => ({
      background: theme === "dark" ? "#141d1a" : "#ffffff",
      border: theme === "dark" ? "1px solid rgba(226,240,233,0.16)" : "1px solid rgba(15,28,22,0.12)",
      borderRadius: 10,
      color: theme === "dark" ? "#eef4f1" : "#0f1b16",
      boxShadow: "0 10px 26px -10px rgba(0,0,0,0.22)",
      fontSize: 12.5,
    }),
    [theme]
  );
  const axisColor = theme === "dark" ? "#8fa298" : "#6b7a72";
  const gridStroke = theme === "dark" ? "rgba(226,240,233,0.08)" : "rgba(15,27,22,0.07)";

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
        // Fall through to same-origin ML check
      }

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
        ? loadedModels.length >= 2 ? "Ensemble Live" : "Model Live"
        : loadedModels.length >= 2 ? "Ensemble Live" : "System Live",
    waking: "Waking up…",
    degraded: mlInfo?.models?.length === 0 ? "No Model" : "Partial",
    offline: "Offline",
  }[status];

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

  const nav = [
    ["classify", "Classify", ScanLine],
    ["dashboard", "Dashboard", LayoutDashboard],
    ["history", "History", History],
    ["models", "Models", Cpu],
  ];

  const heroMeta = {
    classify: {
      eyebrow: "Vision Intelligence",
      title: "AI Waste Scanner",
      sub: "Snap or upload any waste item for instant classification, confidence breakdown, and recycling guidance.",
    },
    dashboard: {
      eyebrow: "Live Telemetry",
      title: "Analytics Dashboard",
      sub: "Real-time prediction distribution, ensemble agreement, confidence trends, and human tester accuracy.",
    },
    history: {
      eyebrow: "Scan Archive",
      title: "Prediction History",
      sub: "Search, filter, and audit every classification alongside individual model votes and tester feedback.",
    },
    models: {
      eyebrow: "Architecture Lab",
      title: "Models & Ensemble",
      sub: "Inspect live ONNX runtime status, benchmark F1 metrics, and the weighted soft-voting pipeline.",
    },
  }[tab];

  return (
    <div className="app">
      {!isEmbed && (
        <header className="topbar">
          <div className="brand" role="button" tabIndex={0} onClick={() => setTab("classify")} onKeyDown={(e) => e.key === "Enter" && setTab("classify")} style={{ cursor: "pointer" }}>
            <div className="brand-mark"><Recycle size={20} /></div>
            <div className="brand-text">
              <b>WasteAI</b>
              <span>Smart Waste Vision</span>
            </div>
          </div>

          <nav className="nav-pills" aria-label="Main navigation">
            {nav.map(([k, l, I]) => (
              <button key={k} className={`nav-btn ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>
                <I size={16} />
                <span>{l}</span>
              </button>
            ))}
          </nav>

          <div className="topbar-right">
            <div className="status-pill" title={backendMode === "ml-direct" ? "Direct ML mode — history saved in browser" : "Connected to API backend"}>
              <span className={`status-dot ${status === "offline" ? "off" : status === "online" ? "" : "wake"}`} />
              <span className="status-pill-text">{statusLabel}</span>
            </div>
            <button className="icon-btn" onClick={toggleTheme} aria-label="Toggle color theme" title="Toggle light/dark mode">
              {theme === "light" ? <Moon size={16} /> : <Sun size={16} />}
            </button>
            {installPrompt && (
              <button className="install-chip" onClick={handleInstall}>
                <Download size={14} />
                <span>Install</span>
              </button>
            )}
          </div>
        </header>
      )}

      <main className={`main ${isEmbed ? "embed-main" : ""}`}>
        {!isEmbed && (
          <section className="hero-head">
            <div>
              <div className="eyebrow"><Leaf size={13} />{heroMeta.eyebrow}</div>
              <h1>{heroMeta.title}</h1>
              <p>{heroMeta.sub}</p>
            </div>
            <div className="meta-chips">
              <span className="meta-chip"><Cpu size={13} />{loadedModels.length >= 2 ? "ResNet50 + ViT" : loadedModels[0] ? NAMES[loadedModels[0]] || loadedModels[0] : "ONNX Engine"}</span>
              <span className="meta-chip"><ShieldCheck size={13} />{backendMode === "ml-direct" ? "Browser History" : "MongoDB Sync"}</span>
            </div>
          </section>
        )}

        {status === "waking" && (
          <div className="banner warn">
            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
            <span>Waking up the AI inference server on Render Free Tier — first scan may take ~30 seconds.</span>
          </div>
        )}
        {status === "degraded" && (
          <div className="banner warn">
            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
            <span>Connected with partial readiness — waiting for ML model{!dbConnected && backendMode === "express" ? " and MongoDB connection" : ""}.</span>
          </div>
        )}
        {!isEmbed && status === "online" && loadedModels.length === 1 && tab === "classify" && (
          <div className="banner info">
            <Sparkles size={15} style={{ flexShrink: 0, color: "var(--brand)" }} />
            <span>
              Currently serving <strong>{NAMES[loadedModels[0]] || loadedModels[0]}</strong> (INT8 ONNX). Configure <code>VIT_MODEL_URL</code> on the ML service to enable live dual-model weighted soft-voting automatically.
            </span>
          </div>
        )}

        <div className="page" key={tab}>
          {(tab === "classify" || isEmbed) && (
            <>
              <div className="card elevated">
                <input ref={inp} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files?.[0])} />
                <input ref={cam} type="file" accept="image/*" capture="environment" hidden onChange={(e) => pick(e.target.files?.[0])} />

                {!preview ? (
                  <>
                    <div
                      className={`dropzone ${over ? "over" : ""}`}
                      onClick={() => inp.current.click()}
                      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
                      onDragLeave={() => setOver(false)}
                      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]); }}
                    >
                      <div className="drop-icon"><ImagePlus size={32} /></div>
                      <h2>Drop a waste photo to classify</h2>
                      <p>Supports JPG, PNG, and WebP · instant on-device optimization</p>
                      <div className="drop-actions" onClick={(e) => e.stopPropagation()}>
                        <button type="button" className="btn" onClick={() => cam.current.click()}>
                          <Camera size={17} /> Use Camera
                        </button>
                        <button type="button" className="btn secondary" onClick={() => inp.current.click()}>
                          <ImagePlus size={17} /> Choose File
                        </button>
                      </div>
                      <div className="drop-foot"><ShieldCheck size={13} /> Transparent backgrounds auto-cleaned · fast mobile scan</div>
                    </div>

                    {!isEmbed && (
                      <div className="cat-strip">
                        {CLASSES.map((c) => (
                          <div className="cat-item" key={c}>
                            <span className="cat-dot" style={{ background: COLORS[c] }} />
                            <div>
                              <b>{c}</b>
                              <span>{EXAMPLES[c]}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="preview-stage">
                    <div className="preview-frame">
                      <img src={preview} alt="Selected waste item" />
                      <div className="reticle">
                        <span className="tl" /><span className="tr" /><span className="bl" /><span className="br" />
                      </div>
                      {loading && (
                        <div className="scan-overlay">
                          <div className="scan-beam" />
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="verdict-eyebrow" style={{ marginBottom: 4 }}>Ready for analysis</div>
                      <h3 className="file-meta-title">{file?.name}</h3>
                      <div className="file-meta-pills">
                        <span className="badge neutral mono">{((file?.size || 0) / 1024).toFixed(0)} KB</span>
                        <span className="badge neutral">224×224 normalized</span>
                      </div>
                      <div className="action-row">
                        <button className="btn" onClick={classify} disabled={loading}>
                          {loading ? <span className="spin" /> : <Wand2 size={17} />}
                          {loading ? "Analyzing…" : "Classify Waste"}
                        </button>
                        <button className="btn secondary" onClick={() => cam.current.click()} disabled={loading}>
                          <Camera size={16} /> Retake
                        </button>
                        <button
                          className="btn danger-ghost"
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
                  <div
                    className="card elevated verdict-card"
                    style={{ "--accent-soft": `${COLORS[final.label] || "#1f7a4c"}1c` }}
                  >
                    <GaugeRing value={final.confidence} color={COLORS[final.label] || "#1f7a4c"} />
                    <div className="verdict-body">
                      <div className="verdict-eyebrow">
                        {hasBothModels ? "Weighted Ensemble Verdict" : "Classification Verdict"}
                      </div>
                      <div className="verdict-title" style={{ color: COLORS[final.label] || "var(--brand)" }}>
                        {final.label}
                      </div>

                      <div className="badge-row">
                        <span className={`badge ${hasBothModels ? (final.agree ? "ok" : "warn") : "ok"}`}>
                          {hasBothModels ? (
                            <>
                              {final.agree ? <CheckCircle2 size={13} /> : <Scale size={13} />}
                              {final.agree ? "Both models agree" : "Models split · soft-vote decided"}
                            </>
                          ) : (
                            <>
                              <CheckCircle2 size={13} />
                              {NAMES[data.results[0]?.model] || data.results[0]?.model} · {data.results[0]?.quantized ? "INT8 ONNX" : data.results[0]?.runtime || "cpu"}
                            </>
                          )}
                        </span>
                        {typeof data.results?.[0]?.latency_ms === "number" && (
                          <span className="badge neutral mono">{data.results.reduce((s, r) => s + (r.latency_ms || 0), 0).toFixed(0)} ms</span>
                        )}
                        {final.confidence < 0.65 && (
                          <span className="badge warn"><AlertTriangle size={13} /> Low confidence — verify manually</span>
                        )}
                      </div>

                      {hasBothModels && (
                        <div className="contrib-wrap">
                          <div className="contrib-bar">
                            {data.results.map((r) => (
                              <div
                                key={r.model}
                                className="contrib-seg"
                                style={{
                                  width: `${(final.weights_used?.[r.model] || 0) * 100}%`,
                                  background: MC[r.model] || "#178a5d",
                                }}
                              />
                            ))}
                          </div>
                          <div className="contrib-list">
                            {data.results.map((r) => (
                              <span key={r.model} className="contrib-chip mono">
                                <span className="cat-dot" style={{ background: MC[r.model] || "#178a5d" }} />
                                {NAMES[r.model] || r.model} {((final.weights_used?.[r.model] || 0) * 100).toFixed(1)}% → {r.label} ({pct(r.confidence)})
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      <div className="directive-box" style={{ borderLeftColor: COLORS[final.label] || "var(--brand)" }}>
                        <Recycle size={18} style={{ flexShrink: 0, marginTop: 2, color: COLORS[final.label] || "var(--brand)" }} />
                        <div><b>Disposal directive: </b>{TIPS[final.label]}</div>
                      </div>

                      <div className="feedback-bar">
                        {fbState === "sent" ? (
                          <span className="fb-done">
                            <CheckCircle2 size={15} /> Feedback recorded{backendMode === "ml-direct" ? " in browser history." : " in MongoDB."}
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
                                <button type="button" className="btn sm" onClick={() => sendFeedback(false)}>Save</button>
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
                          <span className="badge neutral">{m.quantized ? "INT8 ONNX" : m.runtime || "cpu"}</span>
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
                                <span className="mono" style={{ fontWeight: isWin ? 700 : 500, color: isWin ? "var(--text)" : "var(--text-muted)" }}>
                                  {pct(m.probabilities?.[c])}
                                </span>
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
                          <h3>Class-Wise Ensemble Comparison</h3>
                          <p className="card-sub">Probability output from ResNet50, ViT-B/16, and the weighted ensemble (%)</p>
                        </div>
                      </div>
                      <div style={{ height: 280 }}>
                        <ResponsiveContainer>
                          <BarChart data={cmpData}>
                            <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" vertical={false} />
                            <XAxis dataKey="name" stroke={axisColor} tickLine={false} axisLine={false} />
                            <YAxis stroke={axisColor} unit="%" tickLine={false} axisLine={false} />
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
          )}

          {!isEmbed && tab === "dashboard" && (
            <>
              <div className="kpi-grid">
                <KpiCard icon={Activity} color="#178a5d" label="Total Scans" hint={backendMode === "ml-direct" ? "Stored in browser" : "Aggregated in MongoDB"}>
                  <Count to={totalCount} />
                </KpiCard>
                <KpiCard icon={Target} color="#0b7fab" label="Ensemble Agreement" hint={`${stats?.dualModelCount || 0} dual-model scans`}>
                  {typeof stats?.agreeRate === "number" ? <Count to={stats.agreeRate * 100} suffix="%" /> : "N/A"}
                </KpiCard>
                <KpiCard icon={CheckCircle2} color="#1f7a4c" label="Tester Accuracy" hint={`${stats?.feedbackTotal || 0} feedback ratings`}>
                  {stats?.feedbackTotal ? <Count to={stats.feedbackCorrectRate * 100} suffix="%" /> : "—"}
                </KpiCard>
                <KpiCard icon={Layers} color={COLORS[topClass] || "#6d4aff"} label="Top Category" hint="Most frequently detected">
                  <span style={{ textTransform: "capitalize", display: "inline-flex", alignItems: "center", gap: 8 }}>
                    {topClass !== "-" && <span className="cat-dot" style={{ background: COLORS[topClass], width: 12, height: 12 }} />}
                    {topClass}
                  </span>
                </KpiCard>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-head">
                    <div>
                      <h3>Class Distribution</h3>
                      <p className="card-sub">Final ensemble verdict share across categories</p>
                    </div>
                  </div>
                  {hasPieData ? (
                    <div style={{ height: 270 }}>
                      <ResponsiveContainer>
                        <PieChart>
                          <Pie data={pieData} dataKey="value" innerRadius={66} outerRadius={102} paddingAngle={4} stroke="none">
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
                      <b>No classifications yet</b>
                      <p>Scan your first item to populate the distribution chart.</p>
                      <button className="btn sm" onClick={() => setTab("classify")}>Open Scanner</button>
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
                          <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" vertical={false} />
                          <XAxis dataKey="name" stroke={axisColor} tickLine={false} axisLine={false} />
                          <YAxis stroke={axisColor} domain={[0, 100]} unit="%" tickLine={false} axisLine={false} />
                          <Tooltip contentStyle={tooltipStyle} />
                          <Bar dataKey="value" radius={[8, 8, 0, 0]} maxBarSize={68}>
                            {activeConfBars.map((b) => <Cell key={b.key} fill={MC[b.key] || "#178a5d"} />)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="empty-state">
                      <div className="empty-icon"><Activity size={22} /></div>
                      <b>Awaiting scan data</b>
                      <p>Confidence metrics appear automatically after your first scan.</p>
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
                          <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#178a5d" stopOpacity={0.38} />
                            <stop offset="100%" stopColor="#178a5d" stopOpacity={0.02} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="date" stroke={axisColor} tickLine={false} axisLine={false} />
                        <YAxis stroke={axisColor} allowDecimals={false} tickLine={false} axisLine={false} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Area type="monotone" dataKey="count" stroke="#178a5d" strokeWidth={2.5} fill="url(#areaGrad)" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-head">
                    <div>
                      <h3>Per-Class F1 Radar</h3>
                      <p className="card-sub">Reference benchmark across {bench?.test_split_size || 1473} held-out test images</p>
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
                        <PolarGrid stroke={gridStroke} />
                        <PolarAngleAxis dataKey="c" stroke={axisColor} />
                        <Radar dataKey="ResNet50" stroke={MC.resnet50} fill={MC.resnet50} fillOpacity={0.28} />
                        <Radar dataKey="ViT-B/16" stroke={MC.vit} fill={MC.vit} fillOpacity={0.22} />
                        <Legend />
                        <Tooltip contentStyle={tooltipStyle} />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          )}

          {!isEmbed && tab === "history" && (
            <div className="card elevated">
              <div className="table-toolbar">
                <div className="filter-pills">
                  {["all", ...CLASSES].map((f) => (
                    <button key={f} className={`filter-pill ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>
                      {f !== "all" && <span className="cat-dot" style={{ background: filter === f ? "#fff" : COLORS[f], width: 7, height: 7 }} />}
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
                  <button className="btn danger-ghost sm" onClick={clearHistory}>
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
                      <th>Timestamp</th>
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
                          <td style={{ fontWeight: 600, maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis" }}>{h.filename}</td>
                          <td>
                            <span className="class-chip" style={{ background: COLORS[f?.label] || "var(--brand)" }}>
                              {f?.label || "—"}
                            </span>
                          </td>
                          <td>
                            <div className="mini-conf mono">
                              <span>{f ? pct(f.confidence, 0) : "—"}</span>
                              <span className="mini-bar">
                                <i style={{ width: `${(f?.confidence || 0) * 100}%`, background: COLORS[f?.label] || "var(--brand)" }} />
                              </span>
                            </div>
                          </td>
                          <td className="mono">{r ? `${r.label} ${pct(r.confidence, 0)}` : "—"}</td>
                          <td className="mono">{v ? `${v.label} ${pct(v.confidence, 0)}` : "—"}</td>
                          <td>
                            <span className={`badge ${agr === "Split" ? "warn" : agr === "Agree" ? "ok" : "neutral"}`}>
                              {agr}
                            </span>
                          </td>
                          <td>
                            {h.feedback ? (
                              <span className={`badge ${h.feedback.isCorrect ? "ok" : "warn"}`}>
                                {h.feedback.isCorrect ? "✓ Correct" : `✕ ${h.feedback.actualLabel || "?"}`}
                              </span>
                            ) : (
                              <span style={{ color: "var(--text-muted)" }}>—</span>
                            )}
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
                    <b>{history.length === 0 ? "No predictions recorded yet" : "No matching results"}</b>
                    <p>{history.length === 0 ? "Classify an image to start building your scan history." : "Try clearing your search or category filter."}</p>
                    {history.length === 0 && (
                      <button className="btn sm" onClick={() => setTab("classify")}>Scan an Image</button>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {!isEmbed && tab === "models" && (
            <>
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
                        <span className={`status-dot ${m.loaded ? "" : "off"}`} style={{ width: 6, height: 6, boxShadow: "none" }} />
                        {m.loaded ? `Live · ${m.quantized ? "INT8 ONNX" : m.runtime}` : "Standby"}
                      </span>
                    </div>

                    <div className="stat-pair">
                      <div className="stat-tile">
                        <span>Test Accuracy</span>
                        <b><Count to={(m.test_accuracy || 0) * 100} dec={2} suffix="%" /></b>
                      </div>
                      <div className="stat-tile">
                        <span>Macro F1 · Weight</span>
                        <b>{m.test_macro_f1}</b>
                      </div>
                    </div>

                    <div className="prob-row" style={{ marginBottom: 16 }}>
                      <div className="prob-top">
                        <span className="prob-name win">Ensemble Contribution Weight</span>
                        <span className="mono" style={{ fontWeight: 700 }}>{m.loaded ? `${(m.normalized_weight * 100).toFixed(1)}%` : "0.0%"}</span>
                      </div>
                      <div className="prob-track">
                        <div className="prob-fill" style={{ width: `${m.loaded ? m.normalized_weight * 100 : 0}%`, background: MC[k] || "var(--brand)" }} />
                      </div>
                    </div>

                    {CLASSES.map((c, i) => (
                      <div className="prob-row" key={c}>
                        <div className="prob-top">
                          <span className="prob-name">
                            <span className="cat-dot" style={{ background: COLORS[c] }} />
                            {c} F1
                          </span>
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
                    <p className="card-sub">Both active models contribute their full 4-class probability distributions into a single calibrated verdict.</p>
                  </div>
                  <span className="badge ok"><Sparkles size={13} /> Soft-Vote Ensemble</span>
                </div>

                <div className="pipeline">
                  <div className="pipe-node">
                    <b>1. Preprocessed Image</b>
                    <span>EXIF fix · White alpha · 224×224</span>
                  </div>
                  <ArrowRight size={18} className="pipe-arrow" />
                  <div className="pipe-node">
                    <b>2. Parallel Inference</b>
                    <span>ResNet50 (50.2%) + ViT (49.8%)</span>
                  </div>
                  <ArrowRight size={18} className="pipe-arrow" />
                  <div className="pipe-node highlight">
                    <b>3. Weighted Soft-Vote</b>
                    <span>Combine class probabilities</span>
                  </div>
                  <ArrowRight size={18} className="pipe-arrow" />
                  <div className="pipe-node">
                    <b>4. Final Verdict</b>
                    <span>Confidence + Recycling Action</span>
                  </div>
                </div>

                <div className="formula-box">
                  P_ensemble(c) = (w_resnet50 · P_resnet50(c) + w_vit · P_vit(c)) / (w_resnet50 + w_vit)
                </div>
              </div>
            </>
          )}
        </div>
      </main>

      {!isEmbed && (
        <footer className="app-footer">
          <span>WasteAI · ResNet50 &amp; ViT-B/16 Weighted Soft-Vote Ensemble</span>
          <span>Built by Prince Kumar · B.Tech CSE (AI/ML)</span>
        </footer>
      )}

      {!isEmbed && (
        <nav className="mobile-dock" aria-label="Mobile navigation">
          {nav.map(([k, l, I]) => (
            <button key={k} className={`dock-btn ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>
              <I size={19} />
              <span>{l}</span>
            </button>
          ))}
        </nav>
      )}
    </div>
  );
}
