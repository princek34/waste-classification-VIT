import { useMemo, useState } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  PieChart, Pie, Cell, AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";
import {
  Activity, Target, CheckCircle2, Layers, Camera, RefreshCw, Download,
  ShieldCheck, ArrowRight, AlertTriangle, ThumbsUp, ThumbsDown, Sparkles, Clock,
} from "lucide-react";

const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const COLORS = { ewaste: "#dc2626", metal: "#0b7fab", organic: "#16a34a", plastic: "#2563eb" };
const BIN_SHORT = { ewaste: "Red bin", metal: "Blue bin", organic: "Green bin", plastic: "Blue bin" };
const NAMES = { resnet50: "ResNet50", vit: "ViT-B/16", ensemble: "Ensemble" };
const MC = { resnet50: "#14633a", vit: "#2563eb", ensemble: "#0d3b26" };
const pct = (v, d = 1) => `${((v || 0) * 100).toFixed(d)}%`;

function CustomTooltip({ active, payload, label, suffix = "" }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="dash-tooltip">
      {label && <div className="dash-tt-label">{label}</div>}
      {payload.map((entry, idx) => (
        <div key={idx} className="dash-tt-row">
          <span className="dash-tt-dot" style={{ background: entry.color || entry.fill || "#8ee6a8" }} />
          <span className="dash-tt-name">{entry.name}</span>
          <b className="mono">{entry.value}{suffix}</b>
        </div>
      ))}
    </div>
  );
}

function downloadCsv(rows, finalOf) {
  const header = ["Timestamp", "Filename", "Verdict", "Confidence", "Agreement", "ResNet50", "ViT", "Feedback", "ActualLabel"];
  const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const lines = [header.join(",")];
  for (const h of rows) {
    const f = finalOf(h);
    const r = h.results?.find((m) => m.model === "resnet50");
    const v = h.results?.find((m) => m.model === "vit");
    const agr = h.singleModel || (h.results?.length || 0) < 2 ? "Single" : h.agree ? "Agree" : "Split";
    const fb = h.feedback ? (h.feedback.isCorrect ? "Correct" : "Wrong") : "";
    lines.push(
      [
        h.createdAt ? new Date(h.createdAt).toISOString() : "",
        h.filename || "",
        f?.label || "",
        typeof f?.confidence === "number" ? (f.confidence * 100).toFixed(1) + "%" : "",
        agr,
        r ? `${r.label} (${(r.confidence * 100).toFixed(1)}%)` : "",
        v ? `${v.label} (${(v.confidence * 100).toFixed(1)}%)` : "",
        fb,
        h.feedback?.actualLabel || "",
      ]
        .map(esc)
        .join(",")
    );
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `wasteai-analytics-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function formatRelative(ts) {
  const diffSec = Math.max(0, Math.round((Date.now() - new Date(ts).getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return new Date(ts).toLocaleDateString();
}

export default function DashboardView({
  history = [],
  stats,
  bench,
  backendMode,
  finalOf,
  onRefresh,
  onNewScan,
  onOpenHistory,
  onOpenModels,
}) {
  const [range, setRange] = useState("all"); // all | 7d | 24h
  const [refreshing, setRefreshing] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const handleRefresh = async () => {
    setRefreshing(true);
    setNowMs(Date.now());
    try {
      await onRefresh?.();
    } finally {
      setTimeout(() => setRefreshing(false), 350);
    }
  };

  // Filter history client-side for responsive 24h/7d windows; fall back to server stats for all-time totals
  const windowedDocs = useMemo(() => {
    if (range === "all") return history;
    const cutoff = nowMs - (range === "24h" ? 86_400_000 : 7 * 86_400_000);
    return history.filter((h) => new Date(h.createdAt).getTime() >= cutoff);
  }, [history, range, nowMs]);

  const metrics = useMemo(() => {
    const classCounts = { ewaste: 0, metal: 0, organic: 0, plastic: 0 };
    const confSum = {};
    const confN = {};
    const oodCounts = {};
    let dualModelCount = 0;
    let singleModelCount = 0;
    let agreeCount = 0;
    let feedbackTotal = 0;
    let feedbackCorrect = 0;
    let lowConfCount = 0;

    for (const d of windowedDocs) {
      if (!d?.results?.length) continue;
      const f = finalOf(d);
      if (f?.label) classCounts[f.label] = (classCounts[f.label] || 0) + 1;
      if (typeof f?.confidence === "number" && f.confidence < 0.65) lowConfCount++;
      const isSingle = Boolean(d.singleModel || d.results.length <= 1);
      if (isSingle) singleModelCount++;
      else {
        dualModelCount++;
        if (d.agree === true) agreeCount++;
      }
      if (d.feedback && typeof d.feedback.isCorrect === "boolean") {
        feedbackTotal++;
        if (d.feedback.isCorrect) feedbackCorrect++;
        else if (d.feedback.actualLabel) {
          oodCounts[d.feedback.actualLabel] = (oodCounts[d.feedback.actualLabel] || 0) + 1;
        }
      }
      for (const m of d.results) {
        confSum[m.model] = (confSum[m.model] || 0) + (m.confidence || 0);
        confN[m.model] = (confN[m.model] || 0) + 1;
      }
      if (typeof f?.confidence === "number") {
        confSum.ensemble = (confSum.ensemble || 0) + f.confidence;
        confN.ensemble = (confN.ensemble || 0) + 1;
      }
    }

    const useServerAll = range === "all" && stats && stats.total > history.length;
    const finalCounts = useServerAll ? { ...classCounts, ...stats.classCounts } : classCounts;
    const total = useServerAll ? stats.total : windowedDocs.length;
    const finalDual = useServerAll ? stats.dualModelCount || 0 : dualModelCount;
    const finalSingle = useServerAll ? stats.singleModelCount || 0 : singleModelCount;
    const finalAgreeRate = useServerAll
      ? stats.agreeRate
      : dualModelCount > 0 ? agreeCount / dualModelCount : null;
    const finalFbTotal = useServerAll ? stats.feedbackTotal || 0 : feedbackTotal;
    const finalFbCorrect = useServerAll
      ? Math.round((stats.feedbackCorrectRate || 0) * finalFbTotal)
      : feedbackCorrect;
    const finalFbRate = finalFbTotal > 0 ? finalFbCorrect / finalFbTotal : 0;

    const avgConf = {};
    if (useServerAll && stats.avgConf) {
      Object.assign(avgConf, stats.avgConf);
    } else {
      for (const k of Object.keys(confSum)) avgConf[k] = confSum[k] / confN[k];
    }

    const sortedClasses = CLASSES.map((c) => ({
      name: c,
      value: finalCounts[c] || 0,
      share: total > 0 ? (finalCounts[c] || 0) / total : 0,
    })).sort((a, b) => b.value - a.value);

    const topClass = total > 0 ? sortedClasses[0] : null;
    const topCorrections = Object.entries(oodCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);

    return {
      total,
      classCounts: finalCounts,
      sortedClasses,
      topClass,
      dualModelCount: finalDual,
      singleModelCount: finalSingle,
      agreeRate: finalAgreeRate,
      feedbackTotal: finalFbTotal,
      feedbackCorrect: finalFbCorrect,
      feedbackWrong: Math.max(0, finalFbTotal - finalFbCorrect),
      feedbackRate: finalFbRate,
      lowConfCount,
      avgConf,
      topCorrections,
    };
  }, [windowedDocs, range, stats, history.length, finalOf]);

  const timelineData = useMemo(() => {
    if (range === "24h") {
      const buckets = [];
      for (let i = 5; i >= 0; i--) {
        const start = nowMs - (i + 1) * 4 * 3_600_000;
        const end = nowMs - i * 4 * 3_600_000;
        const label = new Date(end).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        const count = windowedDocs.filter((d) => {
          const t = new Date(d.createdAt).getTime();
          return t >= start && t <= end;
        }).length;
        buckets.push({ date: label, count });
      }
      return buckets;
    }
    if (range === "all" && stats?.timeline?.length) return stats.timeline;
    const dayMap = new Map();
    for (const d of windowedDocs) {
      const iso = new Date(d.createdAt).toISOString().slice(0, 10);
      dayMap.set(iso, (dayMap.get(iso) || 0) + 1);
    }
    const out = [];
    for (let i = 6; i >= 0; i--) {
      const iso = new Date(nowMs - i * 86_400_000).toISOString().slice(0, 10);
      out.push({ date: iso.slice(5), count: dayMap.get(iso) || 0 });
    }
    return out;
  }, [range, windowedDocs, stats, nowMs]);

  const peakBucket = useMemo(() => {
    return timelineData.reduce((best, cur) => (cur.count > best.count ? cur : best), { date: "—", count: 0 });
  }, [timelineData]);

  const confBars = ["ensemble", "resnet50", "vit"]
    .filter((k) => typeof metrics.avgConf?.[k] === "number")
    .map((k) => ({ name: NAMES[k] || k, key: k, value: +(metrics.avgConf[k] * 100).toFixed(1) }));

  const radarData = CLASSES.map((c, i) => ({
    c: c.toUpperCase(),
    ResNet50: bench?.models?.resnet50?.per_class_f1?.[i] || 0,
    "ViT-B/16": bench?.models?.vit?.per_class_f1?.[i] || 0,
  }));

  const recentFive = windowedDocs.slice(0, 5);
  const totalInPie = metrics.sortedClasses.reduce((s, c) => s + c.value, 0);

  return (
    <>
      <div className="page-banner">
        <div className="page-banner-inner">
          <div>
            <div className="banner-eyebrow">Live Telemetry Studio</div>
            <h1>Analytics Dashboard</h1>
            <p>Track scan volume, class balance, confidence calibration, agreement rate, and real tester accuracy.</p>
          </div>
          <div className="banner-actions">
            <span className="dark-chip">
              <ShieldCheck size={13} />
              {backendMode === "ml-direct" ? "Browser Storage" : "MongoDB Atlas"}
            </span>
            <button type="button" className="eco-btn dark-outline sm" onClick={handleRefresh} disabled={refreshing}>
              <RefreshCw size={14} className={refreshing ? "spin-icon" : ""} /> Refresh
            </button>
            <button
              type="button"
              className="eco-btn dark-outline sm"
              disabled={history.length === 0}
              onClick={() => downloadCsv(history, finalOf)}
            >
              <Download size={14} /> CSV
            </button>
            <button type="button" className="eco-btn mint sm" onClick={onNewScan}>
              <Camera size={14} /> New Scan
            </button>
          </div>
        </div>
      </div>

      <main className="section compact">
        {/* Controls Toolbar */}
        <div className="dash-toolbar">
          <div className="range-group" role="tablist" aria-label="Time window">
            {[
              ["all", "All Time"],
              ["7d", "Last 7 Days"],
              ["24h", "Last 24 Hours"],
            ].map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={range === k}
                className={`filter-pill ${range === k ? "on" : ""}`}
                onClick={() => setRange(k)}
              >
                <Clock size={12} /> {lbl}
              </button>
            ))}
          </div>
          <div className="dash-summary-chips">
            <span className="badge neutral mono">{metrics.dualModelCount} dual-model</span>
            <span className="badge neutral mono">{metrics.singleModelCount} single-model</span>
            {metrics.lowConfCount > 0 && (
              <span className="badge warn mono">
                <AlertTriangle size={12} /> {metrics.lowConfCount} low-conf (&lt;65%)
              </span>
            )}
          </div>
        </div>

        {/* 4 Chunky 2D KPI Cards */}
        <div className="dash-kpis">
          <div className="dkpi" style={{ "--kpi-accent": "#16a34a" }}>
            <div className="dkpi-top">
              <span className="dkpi-label">Total Scans</span>
              <span className="dkpi-icon" style={{ background: "#e7f6ec", color: "#14633a" }}>
                <Activity size={18} />
              </span>
            </div>
            <div className="dkpi-val mono">{metrics.total}</div>
            <div className="dkpi-foot">
              <span className="dkpi-pill ok">{range === "all" ? "All-time" : range === "7d" ? "7d window" : "24h window"}</span>
              <span>{metrics.total === 1 ? "prediction" : "predictions"}</span>
            </div>
          </div>

          <div className="dkpi" style={{ "--kpi-accent": "#2563eb" }}>
            <div className="dkpi-top">
              <span className="dkpi-label">Model Agreement</span>
              <span className="dkpi-icon" style={{ background: "#e6f1fe", color: "#1d4ed8" }}>
                <Target size={18} />
              </span>
            </div>
            <div className="dkpi-val mono">
              {typeof metrics.agreeRate === "number" ? `${(metrics.agreeRate * 100).toFixed(0)}%` : "N/A"}
            </div>
            <div className="dkpi-foot">
              <span className="dkpi-pill neutral">{metrics.dualModelCount} dual</span>
              <span>{metrics.dualModelCount === 0 ? "Enable ViT to compare" : "ResNet50 = ViT"}</span>
            </div>
          </div>

          <div className="dkpi" style={{ "--kpi-accent": "#0d3b26" }}>
            <div className="dkpi-top">
              <span className="dkpi-label">Tester Accuracy</span>
              <span className="dkpi-icon" style={{ background: "#e7f6ec", color: "#0d3b26" }}>
                <CheckCircle2 size={18} />
              </span>
            </div>
            <div className="dkpi-val mono">
              {metrics.feedbackTotal > 0 ? `${(metrics.feedbackRate * 100).toFixed(0)}%` : "—"}
            </div>
            <div className="dkpi-foot">
              {metrics.feedbackTotal > 0 ? (
                <div className="dkpi-mini-split">
                  <div className="dkpi-split-bar">
                    <i style={{ width: `${metrics.feedbackRate * 100}%`, background: "#16a34a" }} />
                    <i style={{ width: `${(1 - metrics.feedbackRate) * 100}%`, background: "#dc2626" }} />
                  </div>
                  <span className="mono">{metrics.feedbackCorrect}/{metrics.feedbackTotal}</span>
                </div>
              ) : (
                <span>Rate scans to track accuracy</span>
              )}
            </div>
          </div>

          <div className="dkpi" style={{ "--kpi-accent": metrics.topClass ? COLORS[metrics.topClass.name] : "#65786d" }}>
            <div className="dkpi-top">
              <span className="dkpi-label">Top Waste Stream</span>
              {metrics.topClass ? (
                <img
                  src={`./categories/${metrics.topClass.name}.jpg`}
                  alt={metrics.topClass.name}
                  className="dkpi-thumb"
                />
              ) : (
                <span className="dkpi-icon" style={{ background: "#f0f3ee", color: "#65786d" }}>
                  <Layers size={18} />
                </span>
              )}
            </div>
            <div className="dkpi-val" style={{ textTransform: "capitalize" }}>
              {metrics.topClass ? metrics.topClass.name : "—"}
            </div>
            <div className="dkpi-foot">
              {metrics.topClass ? (
                <>
                  <span className="dkpi-pill" style={{ background: `${COLORS[metrics.topClass.name]}1c`, color: COLORS[metrics.topClass.name] }}>
                    {pct(metrics.topClass.share, 0)} share
                  </span>
                  <span>{BIN_SHORT[metrics.topClass.name]}</span>
                </>
              ) : (
                <span>No detections yet</span>
              )}
            </div>
          </div>
        </div>

        {/* Row 1: Asymmetric Bento 7/5 — Scan Volume + Class Distribution */}
        <div className="bento-row r-7-5">
          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>{range === "24h" ? "Scan Activity (Last 24 Hours)" : "Scan Activity (7-Day Trend)"}</h3>
                <p>Daily prediction volume across UTC calendar days</p>
              </div>
              <span className="badge ok mono">
                <Sparkles size={12} /> Peak: {peakBucket.date} ({peakBucket.count})
              </span>
            </div>
            <div className="chart-box">
              <ResponsiveContainer>
                <AreaChart data={timelineData} margin={{ top: 10, right: 8, left: -16, bottom: 0 }}>
                  <defs>
                    <linearGradient id="dashAreaGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#16a34a" stopOpacity={0.38} />
                      <stop offset="100%" stopColor="#8ee6a8" stopOpacity={0.04} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="rgba(13,59,38,0.08)" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="date" stroke="#65786d" fontSize={12} tickLine={false} axisLine={false} />
                  <YAxis stroke="#65786d" fontSize={12} allowDecimals={false} tickLine={false} axisLine={false} />
                  <Tooltip content={<CustomTooltip />} />
                  <Area
                    type="monotone"
                    dataKey="count"
                    name="Scans"
                    stroke="#0d3b26"
                    strokeWidth={3}
                    fill="url(#dashAreaGrad)"
                    activeDot={{ r: 6, fill: "#8ee6a8", stroke: "#092618", strokeWidth: 2 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>Class Distribution</h3>
                <p>Breakdown of final ensemble verdicts</p>
              </div>
              <span className="badge neutral mono">{totalInPie} items</span>
            </div>
            {totalInPie > 0 ? (
              <div className="donut-layout">
                <div className="donut-wrap">
                  <ResponsiveContainer width="100%" height={190}>
                    <PieChart>
                      <Pie
                        data={metrics.sortedClasses.filter((c) => c.value > 0)}
                        dataKey="value"
                        nameKey="name"
                        innerRadius={56}
                        outerRadius={82}
                        paddingAngle={4}
                        stroke="#092618"
                        strokeWidth={2}
                      >
                        {metrics.sortedClasses
                          .filter((c) => c.value > 0)
                          .map((c) => <Cell key={c.name} fill={COLORS[c.name]} />)}
                      </Pie>
                      <Tooltip content={<CustomTooltip />} />
                    </PieChart>
                  </ResponsiveContainer>
                  <div className="donut-center">
                    <b className="mono">{totalInPie}</b>
                    <span>TOTAL</span>
                  </div>
                </div>
                <div className="cat-mix-list">
                  {metrics.sortedClasses.map((c) => (
                    <div key={c.name} className="cat-mix-row">
                      <div className="cat-mix-head">
                        <span className="cat-mix-name">
                          <i className="cat-dot" style={{ background: COLORS[c.name] }} />
                          {c.name}
                        </span>
                        <span className="mono">
                          <b>{c.value}</b> <small>({pct(c.share, 0)})</small>
                        </span>
                      </div>
                      <div className="cat-mix-track">
                        <div className="cat-mix-fill" style={{ width: `${c.share * 100}%`, background: COLORS[c.name] }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="empty-state compact-empty">
                <div className="empty-icon"><Layers size={22} /></div>
                <b>No scans in this range</b>
                <p>Capture or upload a waste photo to see class distribution.</p>
                <button type="button" className="eco-btn mint sm" onClick={onNewScan}>Open Scanner</button>
              </div>
            )}
          </div>
        </div>

        {/* Row 2: Confidence & Benchmark Radar */}
        <div className="bento-row r-6-6">
          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>Average Confidence</h3>
                <p>Mean softmax score per active model</p>
              </div>
              {confBars[0] && <span className="badge ok mono">{confBars[0].name}: {confBars[0].value}%</span>}
            </div>
            {confBars.length > 0 ? (
              <div className="chart-box">
                <ResponsiveContainer>
                  <BarChart data={confBars} margin={{ top: 10, right: 8, left: -16, bottom: 0 }}>
                    <CartesianGrid stroke="rgba(13,59,38,0.08)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" stroke="#65786d" fontSize={12} tickLine={false} axisLine={false} />
                    <YAxis stroke="#65786d" fontSize={12} domain={[0, 100]} unit="%" tickLine={false} axisLine={false} />
                    <Tooltip content={<CustomTooltip suffix="%" />} />
                    <Bar dataKey="value" name="Avg Confidence" radius={[10, 10, 0, 0]} maxBarSize={72} stroke="#092618" strokeWidth={2}>
                      {confBars.map((b) => <Cell key={b.key} fill={MC[b.key] || "#14633a"} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="empty-state compact-empty">
                <div className="empty-icon"><Activity size={22} /></div>
                <b>Awaiting scan data</b>
                <p>Model confidence bars appear after your first prediction.</p>
              </div>
            )}
          </div>

          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>Reference F1 Radar</h3>
                <p>Validation across {bench?.test_split_size || 1473} held-out test images</p>
              </div>
              <button type="button" className="eco-btn outline sm" onClick={onOpenModels}>
                Model Lab <ArrowRight size={13} />
              </button>
            </div>
            <div className="chart-box">
              <ResponsiveContainer>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="rgba(13,59,38,0.14)" />
                  <PolarAngleAxis dataKey="c" stroke="#3b4f44" fontSize={12} fontWeight={700} />
                  <Radar name="ResNet50" dataKey="ResNet50" stroke={MC.resnet50} strokeWidth={2.5} fill={MC.resnet50} fillOpacity={0.28} />
                  <Radar name="ViT-B/16" dataKey="ViT-B/16" stroke={MC.vit} strokeWidth={2.5} fill={MC.vit} fillOpacity={0.22} />
                  <Legend />
                  <Tooltip content={<CustomTooltip />} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Row 3: Feedback Audit & Recent Activity Feed */}
        <div className="bento-row r-5-7">
          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>Human Feedback Audit</h3>
                <p>Real-world tester corrections</p>
              </div>
              <span className="badge neutral mono">{metrics.feedbackTotal} rated</span>
            </div>

            {metrics.feedbackTotal > 0 ? (
              <>
                <div className="fb-audit-split">
                  <div className="fb-audit-stat ok">
                    <ThumbsUp size={16} />
                    <div>
                      <b className="mono">{metrics.feedbackCorrect}</b>
                      <span>Correct ({(metrics.feedbackRate * 100).toFixed(0)}%)</span>
                    </div>
                  </div>
                  <div className="fb-audit-stat bad">
                    <ThumbsDown size={16} />
                    <div>
                      <b className="mono">{metrics.feedbackWrong}</b>
                      <span>Flagged ({((1 - metrics.feedbackRate) * 100).toFixed(0)}%)</span>
                    </div>
                  </div>
                </div>

                <div className="fb-meter">
                  <div style={{ width: `${metrics.feedbackRate * 100}%`, background: "#16a34a" }} />
                  <div style={{ width: `${(1 - metrics.feedbackRate) * 100}%`, background: "#dc2626" }} />
                </div>

                {metrics.topCorrections.length > 0 && (
                  <div className="ood-list">
                    <div className="ood-title">Top corrected labels</div>
                    <div className="ood-chips">
                      {metrics.topCorrections.map(([lbl, cnt]) => (
                        <span key={lbl} className="badge warn mono">{lbl}: {cnt}</span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="empty-state compact-empty">
                <div className="empty-icon"><ThumbsUp size={22} /></div>
                <b>No feedback ratings yet</b>
                <p>After scanning an item, tap Accurate or Incorrect to track real-world performance.</p>
              </div>
            )}
          </div>

          <div className="dcard">
            <div className="dcard-head">
              <div>
                <h3>Recent Activity</h3>
                <p>Latest classifications in the selected window</p>
              </div>
              <button type="button" className="eco-btn outline sm" onClick={onOpenHistory}>
                Full History <ArrowRight size={13} />
              </button>
            </div>

            {recentFive.length > 0 ? (
              <div className="activity-list">
                {recentFive.map((h, idx) => {
                  const f = finalOf(h);
                  const lbl = f?.label || "plastic";
                  const agr = h.singleModel || (h.results?.length || 0) < 2 ? "Single" : h.agree ? "Agree" : "Split";
                  return (
                    <div className="act-row" key={h._id || idx}>
                      <img src={`./categories/${lbl}.jpg`} alt={lbl} className="act-thumb" />
                      <div className="act-main">
                        <b>{h.filename || "Captured image"}</b>
                        <span>{formatRelative(h.createdAt)} · {BIN_SHORT[lbl] || lbl}</span>
                      </div>
                      <span className="class-chip" style={{ background: COLORS[lbl] || "var(--forest)" }}>
                        {lbl}
                      </span>
                      <span className="act-conf mono">{f ? pct(f.confidence, 0) : "—"}</span>
                      <span className={`badge ${agr === "Split" ? "warn" : agr === "Agree" ? "ok" : "neutral"}`}>
                        {agr}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-state compact-empty">
                <div className="empty-icon"><Camera size={22} /></div>
                <b>No recent scans</b>
                <p>Take a photo with the live camera to see real-time entries here.</p>
                <button type="button" className="eco-btn mint sm" onClick={onNewScan}>Scan First Item</button>
              </div>
            )}
          </div>
        </div>
      </main>
    </>
  );
}
