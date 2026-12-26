import { useState, useEffect, useRef, useMemo } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  PieChart, Pie, Cell, AreaChart, Area, RadarChart, Radar, PolarGrid, PolarAngleAxis,
} from "recharts";
import {
  ScanLine, LayoutDashboard, History, Cpu, ImagePlus, Trash2, Recycle, Sparkles,
  CheckCircle2, AlertTriangle, Activity, Layers, Trophy, Target, Wand2, Camera,
  Download, ThumbsUp, ThumbsDown,
} from "lucide-react";
import { compressImageFile } from "./imageUtils.js";

const API = (import.meta.env.VITE_API_BASE_URL || "http://localhost:5000/api").replace(/\/+$/, "");
const CLASSES = ["ewaste", "metal", "organic", "plastic"];
const FEEDBACK_CLASSES = ["ewaste", "metal", "organic", "plastic", "paper", "glass", "cardboard", "other"];
const COLORS = { ewaste: "#7a5c99", metal: "#38bdf8", organic: "#4f7d3a", plastic: "#fbbf24" };
const NAMES = { resnet50: "ResNet50", vit: "ViT" };
const MC = { resnet50: "#1f6b45", vit: "#8a4b2a" };
const TIPS = {
  ewaste: "Do not throw it in household trash. Hand it over to an authorized e-waste center or a take-back program, and remove the battery first.",
  metal: "Rinse and dry it, then place it in the dry/metal recycling bin. You can also give it to a scrap dealer.",
  organic: "Put it in the wet waste bin or compost it. Do not wrap it in a plastic bag, as that spoils the compost.",
  plastic: "Clean and dry it, then place it in the dry recycling bin. Check the recycling code (1-7) and keep heavily soiled plastic separate.",
};
const BENCH = {
  resnet50: { acc: 95.99, f1: 0.9611, pc: [0.9779, 0.9568, 0.9661, 0.9436] },
  vit: { acc: 95.18, f1: 0.9531, pc: [0.9755, 0.9415, 0.9631, 0.9321] },
};
const tip = { background: "#fffdf8", border: "1px solid rgba(0,0,0,.12)", borderRadius: 8, color: "#1d1d1b" };
const bestOf = (r) => r.reduce((a, b) => (b.confidence > a.confidence ? b : a));
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";

function Count({ to, suffix = "", dec = 0 }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    let s = null, id;
    const f = (t) => {
      if (!s) s = t;
      const p = Math.min((t - s) / 900, 1);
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
  useEffect(() => { const t = setTimeout(() => setP(value), 80); return () => clearTimeout(t); }, [value]);
  const C = 2 * Math.PI * 62;
  return (
    <div className="ring">
      <svg width="150" height="150">
        <circle cx="75" cy="75" r="62" fill="none" stroke="rgba(0,0,0,.08)" strokeWidth="11" />
        <circle className="arc" cx="75" cy="75" r="62" fill="none" stroke={color} strokeWidth="11" strokeLinecap="round"
          strokeDasharray={C} strokeDashoffset={C * (1 - p)} style={{ filter: `drop-shadow(0 0 8px ${color})` }} />
      </svg>
      <div className="num"><div><Count to={value * 100} suffix="%" /><small>CONFIDENCE</small></div></div>
    </div>
  );
}

const Kpi = ({ icon: I, color, label, children, hint }) => (
  <div className="card kpi">
    <div className="ic" style={{ background: color + "22", color }}><I size={22} /></div>
    <div className="lb">{label}</div><div className="v">{children}</div><div className="h">{hint}</div>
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
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const [filter, setFilter] = useState("all");
  const [status, setStatus] = useState("waking"); // waking | online | offline
  const [installPrompt, setInstallPrompt] = useState(null);
  const [fbState, setFbState] = useState("idle"); // idle | correcting | sending | sent
  const [actualLabel, setActualLabel] = useState("other");
  const [fbComment, setFbComment] = useState("");
  const inp = useRef();
  const cam = useRef();

  const refresh = async () => {
    try {
      const [h, s] = await Promise.all([fetch(`${API}/history`), fetch(`${API}/stats`)]);
      if (h.ok) setHistory(await h.json());
      if (s.ok) setStats(await s.json());
      setStatus("online");
    } catch {
      setStatus("offline");
    }
  };

  useEffect(() => {
    // Wake sleeping Render API + ML service cleanly on load
    fetch(`${API}/wake`).catch(() => {});
    refresh();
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
    if (!f || !f.type.startsWith("image/")) return;
    setError("");
    setData(null);
    setFbState("idle");
    try {
      const compressed = await compressImageFile(f, 512, 0.85);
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
      const form = new FormData();
      form.append("image", file);
      const r = await fetch(`${API}/predict`, { method: "POST", body: form });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error || "Prediction failed");
      setData(body);
      setStatus("online");
      refresh();
    } catch (err) {
      setError(err.message || "Backend is waking up or unreachable. Please retry in a few seconds.");
    }
    setLoading(false);
  };

  const sendFeedback = async (isCorrect) => {
    if (!data?._id) {
      setFbState("sent");
      return;
    }
    setFbState("sending");
    try {
      const r = await fetch(`${API}/predictions/${data._id}/feedback`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          isCorrect,
          actualLabel: isCorrect ? bestOf(data.results).label : actualLabel,
          comment: fbComment.trim() || undefined,
        }),
      });
      if (!r.ok) throw new Error();
      setFbState("sent");
      setFbComment("");
      refresh();
    } catch {
      setFbState("idle");
      setError("Could not save feedback right now.");
    }
  };

  const clearHistory = async () => {
    if (!window.confirm("Delete all history?")) return;
    await fetch(`${API}/history`, { method: "DELETE" });
    refresh();
  };

  const final = data?.results?.length ? bestOf(data.results) : null;
  const hasBothModels = (data?.results?.length || 0) >= 2;
  const find = (m, k) => (data?.results?.find((x) => x.model === m)?.probabilities?.[k] || 0) * 100;
  const cmp = hasBothModels
    ? CLASSES.map((c) => ({ name: c, ResNet50: +find("resnet50", c).toFixed(1), ViT: +find("vit", c).toFixed(1) }))
    : [];
  const topClass = stats?.total
    ? Object.entries(stats.classCounts).sort((a, b) => b[1] - a[1])[0][0]
    : "-";

  const nav = [
    ["classify", "Classify", ScanLine],
    ["dashboard", "Dashboard", LayoutDashboard],
    ["history", "History", History],
    ["models", "Models", Cpu],
  ];
  const head = {
    classify: ["AI Waste Scanner", "Upload or capture a photo to classify waste instantly"],
    dashboard: ["Analytics Dashboard", "Live overview of predictions & beta tester feedback"],
    history: ["Prediction History", "Filter, compare and manage predictions"],
    models: ["Model Lab", "Benchmark and details of ResNet50 vs ViT"],
  }[tab];

  return (
    <>
      <div className="app">
        {!isEmbed && (
          <aside className="side">
            <div className="logo">
              <i><Recycle size={22} /></i>
              <div><b>WasteAI</b><span>Smart waste classifier</span></div>
            </div>
            {nav.map(([k, l, I]) => (
              <button key={k} className={`nav ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>
                <I size={19} />{l}
              </button>
            ))}
            <div className="foot">
              <span className={`dot ${status === "offline" ? "off" : status === "waking" ? "wake" : ""}`} />
              {status === "online" ? "Backend online" : status === "waking" ? "Waking server..." : "Backend offline"}
              {installPrompt && (
                <button className="install-btn" onClick={handleInstall}>
                  <Download size={14} /> Install App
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
                  <Download size={16} /> Install App
                </button>
              )}
            </div>
          )}

          {status === "waking" && (
            <div className="wake-banner">
              Waking up the AI server on Render Free Tier (first scan may take ~30s)...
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
                      <div className="ico"><ImagePlus size={34} /></div>
                      <b>Drag and drop an image, or tap to browse</b>
                      <p>JPG / PNG / WebP · auto-resized in browser for fast mobile scanning</p>
                      <div className="upload-actions" onClick={(e) => e.stopPropagation()}>
                        <button type="button" className="btn" onClick={() => cam.current.click()}>
                          <Camera size={17} /> Use Camera
                        </button>
                        <button type="button" className="btn ghost" onClick={() => inp.current.click()}>
                          <ImagePlus size={17} /> Choose File
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="pvwrap">
                      <div className="pv"><img src={preview} alt="preview" />{loading && <div className="scan" />}</div>
                      <div>
                        <h3 style={{ marginBottom: 6 }}>{file.name}</h3>
                        <p className="sub">{(file.size / 1024).toFixed(0)} KB · ready to scan</p>
                        <div className="action-row">
                          <button className="btn" onClick={classify} disabled={loading}>
                            {loading ? <span className="spin" /> : <Wand2 size={18} />}
                            {loading ? "Analyzing..." : "Classify now"}
                          </button>
                          <button className="btn ghost" onClick={() => cam.current.click()} disabled={loading}>
                            <Camera size={16} /> Retake
                          </button>
                          <button className="btn ghost" onClick={() => { setPreview(null); setFile(null); setData(null); setFbState("idle"); }}>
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
                    <div className="card verdict rise">
                      <Ring value={final.confidence} color={COLORS[final.label]} />
                      <div style={{ flex: 1, minWidth: 250 }}>
                        <div className="sub" style={{ margin: 0 }}>FINAL VERDICT</div>
                        <div className="vl" style={{ color: COLORS[final.label] }}>{final.label}</div>
                        <span className={`badge ${hasBothModels ? (data.agree ? "ok" : "warn") : "ok"}`}>
                          {hasBothModels ? (
                            <>
                              {data.agree ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                              {data.agree ? "Both models agree" : `${NAMES[final.model]} has higher confidence`}
                            </>
                          ) : (
                            <>
                              <CheckCircle2 size={14} />
                              {NAMES[final.model] || final.model} ({final.runtime || "cpu"})
                            </>
                          )}
                        </span>
                        {final.confidence < 0.65 && (
                          <span className="badge warn">
                            <AlertTriangle size={14} /> Low confidence — inspect manually
                          </span>
                        )}
                        <div className="tip"><b>What to do: </b>{TIPS[final.label]}</div>

                        {/* Beta-testing feedback bar */}
                        <div className="feedback-box">
                          {fbState === "sent" ? (
                            <span className="fb-done"><CheckCircle2 size={14} /> Thanks! Feedback saved for testing.</span>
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

                    <div className="grid stag">
                      {data.results.map((m) => (
                        <div className="card" key={m.model}>
                          <h3>{NAMES[m.model] || m.model}<span className="pill">Test acc {(m.test_accuracy * 100).toFixed(2)}%</span></h3>
                          <p className="sub">Macro F1 {m.test_macro_f1}{m.latency_ms ? ` · ${m.latency_ms} ms` : ""}</p>
                          <div className="ml" style={{ color: COLORS[m.label] }}>{m.label} · {pct(m.confidence)}</div>
                          {CLASSES.map((c) => (
                            <div className="bar" key={c}>
                              <div className="t"><span>{c}</span><span>{pct(m.probabilities[c])}</span></div>
                              <div className="track"><div className="fill" style={{ width: `${m.probabilities[c] * 100}%`, background: COLORS[c] }} /></div>
                            </div>
                          ))}
                        </div>
                      ))}
                    </div>

                    {hasBothModels && !isEmbed && (
                      <div className="card" style={{ marginTop: 18 }}>
                        <h3>Model comparison</h3><p className="sub">Class-wise probability for this image (%)</p>
                        <div style={{ height: 270 }}>
                          <ResponsiveContainer>
                            <BarChart data={cmp}>
                              <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                              <XAxis dataKey="name" stroke="#6b675c" /><YAxis stroke="#6b675c" unit="%" />
                              <Tooltip contentStyle={tip} /><Legend />
                              <Bar dataKey="ResNet50" fill={MC.resnet50} radius={[4, 4, 0, 0]} />
                              <Bar dataKey="ViT" fill={MC.vit} radius={[4, 4, 0, 0]} />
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
                <div className="kpis stag">
                  <Kpi icon={Activity} color="#1f6b45" label="Total predictions" hint="saved in MongoDB"><Count to={stats?.total || 0} /></Kpi>
                  <Kpi icon={Target} color="#3d6f8e" label="Models agree" hint="ResNet50 = ViT"><Count to={(stats?.agreeRate || 0) * 100} suffix="%" /></Kpi>
                  <Kpi icon={CheckCircle2} color="#4f7d3a" label="Tester accuracy" hint={`${stats?.feedbackTotal || 0} rated`}>
                    {stats?.feedbackTotal ? <Count to={stats.feedbackCorrectRate * 100} suffix="%" /> : "-"}
                  </Kpi>
                  <Kpi icon={Layers} color={COLORS[topClass] || "#7a5c99"} label="Top class" hint="most detected">
                    <span style={{ textTransform: "capitalize" }}>{topClass}</span>
                  </Kpi>
                </div>
                <div className="grid">
                  <div className="card"><h3>Class distribution</h3><p className="sub">Based on the final verdict</p>
                    <div style={{ height: 270 }}><ResponsiveContainer><PieChart>
                      <Pie data={CLASSES.map((c) => ({ name: c, value: stats?.classCounts?.[c] || 0 }))} dataKey="value" innerRadius={65} outerRadius={100} paddingAngle={4} stroke="none">
                        {CLASSES.map((c) => <Cell key={c} fill={COLORS[c]} />)}
                      </Pie><Tooltip contentStyle={tip} /><Legend /></PieChart></ResponsiveContainer></div></div>
                  <div className="card"><h3>Average confidence</h3><p className="sub">Average confidence of each model so far</p>
                    <div style={{ height: 270 }}><ResponsiveContainer>
                      <BarChart data={Object.keys(NAMES).map((k) => ({ name: NAMES[k], value: +((stats?.avgConf?.[k] || 0) * 100).toFixed(1) }))}>
                        <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                        <XAxis dataKey="name" stroke="#6b675c" /><YAxis stroke="#6b675c" domain={[0, 100]} unit="%" />
                        <Tooltip contentStyle={tip} />
                        <Bar dataKey="value" radius={[6, 6, 0, 0]}>{Object.keys(NAMES).map((k) => <Cell key={k} fill={MC[k]} />)}</Bar>
                      </BarChart></ResponsiveContainer></div></div>
                  <div className="card"><h3>Activity, last 7 days</h3><p className="sub">Predictions made per day</p>
                    <div style={{ height: 270 }}><ResponsiveContainer>
                      <AreaChart data={stats?.timeline || []}>
                        <defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#1f6b45" stopOpacity={0.5} /><stop offset="100%" stopColor="#1f6b45" stopOpacity={0} /></linearGradient></defs>
                        <CartesianGrid stroke="rgba(0,0,0,.08)" vertical={false} />
                        <XAxis dataKey="date" stroke="#6b675c" /><YAxis stroke="#6b675c" allowDecimals={false} />
                        <Tooltip contentStyle={tip} />
                        <Area type="monotone" dataKey="count" stroke="#1f6b45" strokeWidth={2.5} fill="url(#g)" />
                      </AreaChart></ResponsiveContainer></div></div>
                  <div className="card"><h3>Per-class F1 radar</h3><p className="sub">Results on 1,473 test images</p>
                    <div style={{ height: 270 }}><ResponsiveContainer>
                      <RadarChart data={CLASSES.map((c, i) => ({ c, ResNet50: BENCH.resnet50.pc[i], ViT: BENCH.vit.pc[i] }))}>
                        <PolarGrid stroke="rgba(0,0,0,.15)" /><PolarAngleAxis dataKey="c" stroke="#6b675c" />
                        <Radar dataKey="ResNet50" stroke={MC.resnet50} fill={MC.resnet50} fillOpacity={0.3} />
                        <Radar dataKey="ViT" stroke={MC.vit} fill={MC.vit} fillOpacity={0.25} />
                        <Legend /><Tooltip contentStyle={tip} /></RadarChart></ResponsiveContainer></div></div>
                </div>
              </>
            )}

            {!isEmbed && tab === "history" && (
              <div className="card">
                <div className="filters">
                  {["all", ...CLASSES].map((f) => <button key={f} className={`f ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>{f}</button>)}
                  <span style={{ flex: 1 }} />
                  <button className="btn ghost" onClick={clearHistory}><Trash2 size={16} />Clear</button>
                </div>
                <div className="scroll"><table>
                  <thead><tr><th>File</th><th>Final</th><th>Confidence</th><th>ResNet50</th><th>ViT</th><th>Feedback</th><th>Time</th></tr></thead>
                  <tbody>
                    {history.filter((h) => filter === "all" || bestOf(h.results).label === filter).map((h, i) => {
                      const f = bestOf(h.results);
                      const r = h.results.find((m) => m.model === "resnet50");
                      const v = h.results.find((m) => m.model === "vit");
                      return (
                        <tr key={h._id || i} style={{ animationDelay: `${i * 30}ms` }}>
                          <td>{h.filename}</td>
                          <td><span className="chip" style={{ background: COLORS[f.label] }}>{f.label}</span></td>
                          <td>{pct(f.confidence, 0)}</td>
                          <td>{r ? `${r.label} ${pct(r.confidence, 0)}` : "-"}</td>
                          <td>{v ? `${v.label} ${pct(v.confidence, 0)}` : "-"}</td>
                          <td>{h.feedback ? (h.feedback.isCorrect ? "Correct" : `Wrong (${h.feedback.actualLabel || "?"})`) : "-"}</td>
                          <td style={{ color: "#6b675c" }}>{new Date(h.createdAt).toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody></table>
                  {history.length === 0 && <div className="empty">No predictions yet. Upload an image from the Classify tab.</div>}
                </div>
              </div>
            )}

            {!isEmbed && tab === "models" && (
              <div className="grid stag">
                {Object.keys(NAMES).map((k) => (
                  <div className="card" key={k}>
                    <h3>{NAMES[k]}<span className="pill">{k === "vit" ? "Transformer" : "CNN"}</span></h3>
                    <p className="sub">{k === "vit" ? "ViT-Base, patch 16, 224x224" : "ResNet50, ImageNet pretrained, 224x224"}</p>
                    <div className="mrow"><i style={{ background: MC[k] + "22", color: MC[k] }}><Trophy size={18} /></i><div><b><Count to={BENCH[k].acc} dec={2} suffix="%" /></b><span>Test accuracy</span></div></div>
                    <div className="mrow"><i style={{ background: MC[k] + "22", color: MC[k] }}><Sparkles size={18} /></i><div><b>{BENCH[k].f1}</b><span>Macro F1</span></div></div>
                    {CLASSES.map((c, i) => (
                      <div className="bar" key={c}>
                        <div className="t"><span>{c} F1</span><span>{BENCH[k].pc[i]}</span></div>
                        <div className="track"><div className="fill" style={{ width: `${BENCH[k].pc[i] * 100}%`, background: COLORS[c] }} /></div>
                      </div>
                    ))}
                  </div>
                ))}
                <div className="card" style={{ gridColumn: "1 / -1" }}>
                  <h3>How is the final verdict decided?</h3>
                  <p className="sub">When both models are active, the higher-confidence prediction wins and agreement is highlighted. On Render Free Tier, ResNet50 runs via quantized ONNX Runtime (~24 MB) to stay comfortably within 512 MB RAM.</p>
                </div>
              </div>
            )}
          </div>
        </main>
      </div>
    </>
  );
}
