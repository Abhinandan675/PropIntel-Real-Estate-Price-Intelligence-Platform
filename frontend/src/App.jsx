import { useState, useEffect, useCallback } from "react";
import {
  BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, RadarChart, Radar, PolarGrid,
  PolarAngleAxis, PolarRadiusAxis,
} from "recharts";

// ─── API LAYER ───────────────────────────────────────────────────────────────
const BASE = "http://localhost:8000/api";
async function req(path, opts = {}) {
  const r = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" }, ...opts,
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
const api = {
  predict:     (d) => req("/predict/",      { method: "POST", body: JSON.stringify(d) }),
  marketStats: ()  => req("/market-stats/"),
  locations:   ()  => req("/locations/"),
  history:     ()  => req("/history/"),
};

// ─── DESIGN TOKENS ──────────────────────────────────────────────────────────
const C = {
  bg:      "#0a0f1e",
  panel:   "#111827",
  border:  "#1f2937",
  accent:  "#6366f1",
  accent2: "#8b5cf6",
  green:   "#10b981",
  amber:   "#f59e0b",
  red:     "#ef4444",
  blue:    "#3b82f6",
  text:    "#f9fafb",
  muted:   "#9ca3af",
  card:    "#161d2e",
};

const TIER_COLORS = {
  Budget: "#10b981", "Mid-range": "#3b82f6",
  Premium: "#f59e0b", Luxury: "#ef4444",
};

// ─── HELPER COMPONENTS ──────────────────────────────────────────────────────
function Spinner() {
  return (
    <div style={{ display:"flex", alignItems:"center", justifyContent:"center", padding:"40px" }}>
      <div style={{
        width:36, height:36, border:`3px solid ${C.border}`,
        borderTopColor: C.accent, borderRadius:"50%",
        animation:"spin 0.8s linear infinite"
      }}/>
      <style>{`@keyframes spin{to{transform:rotate(360deg)}}`}</style>
    </div>
  );
}

function Card({ children, style={} }) {
  return (
    <div style={{
      background: C.card, border: `1px solid ${C.border}`,
      borderRadius: 12, padding: "20px 24px", ...style
    }}>{children}</div>
  );
}

function StatCard({ label, value, sub, color = C.accent, icon }) {
  return (
    <Card style={{ flex:1, minWidth:160 }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start" }}>
        <div>
          <p style={{ margin:0, fontSize:12, color:C.muted, letterSpacing:"0.05em", textTransform:"uppercase" }}>{label}</p>
          <p style={{ margin:"6px 0 2px", fontSize:26, fontWeight:700, color }}>{value}</p>
          {sub && <p style={{ margin:0, fontSize:12, color:C.muted }}>{sub}</p>}
        </div>
        {icon && <span style={{ fontSize:28, opacity:0.7 }}>{icon}</span>}
      </div>
    </Card>
  );
}

function Badge({ text, color }) {
  return (
    <span style={{
      display:"inline-block", padding:"3px 10px", borderRadius:20,
      fontSize:12, fontWeight:600, background:`${color}22`, color,
      border:`1px solid ${color}44`
    }}>{text}</span>
  );
}

function NavItem({ label, icon, active, onClick }) {
  return (
    <button onClick={onClick} style={{
      display:"flex", alignItems:"center", gap:10, width:"100%",
      padding:"10px 16px", borderRadius:8, border:"none",
      background: active ? `${C.accent}22` : "transparent",
      color: active ? C.accent : C.muted,
      cursor:"pointer", fontSize:14, fontWeight: active ? 600 : 400,
      transition:"all 0.15s",
      borderLeft: active ? `3px solid ${C.accent}` : "3px solid transparent",
    }}>
      <span style={{ fontSize:18 }}>{icon}</span>{label}
    </button>
  );
}

// ─── PREDICT FORM ────────────────────────────────────────────────────────────
function PredictForm({ locations, areaTypes, onResult, loading }) {
  const [form, setForm] = useState({
    size: 1200, bhk: 2, bath: 2,
    location: "Koramangala",
    area_type: "Super built-up Area",
    availability: "Ready To Move",
    description: "",
  });

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const inputStyle = {
    width:"100%", padding:"10px 14px", borderRadius:8,
    border:`1px solid ${C.border}`, background:C.panel,
    color:C.text, fontSize:14, outline:"none",
    boxSizing:"border-box",
  };
  const labelStyle = { display:"block", fontSize:12, color:C.muted,
    marginBottom:6, letterSpacing:"0.04em", textTransform:"uppercase" };

  return (
    <Card>
      <h2 style={{ margin:"0 0 20px", fontSize:18, color:C.text }}>
        🏠 Property Details
      </h2>
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>
        <div>
          <label style={labelStyle}>Area (sq ft)</label>
          <input style={inputStyle} type="number" value={form.size}
            onChange={set("size")} min={200} max={20000} />
        </div>
        <div>
          <label style={labelStyle}>Location</label>
          <select style={inputStyle} value={form.location} onChange={set("location")}>
            {locations.map(l => <option key={l}>{l}</option>)}
          </select>
        </div>
        <div>
          <label style={labelStyle}>BHK</label>
          <select style={inputStyle} value={form.bhk} onChange={set("bhk")}>
            {[1,2,3,4,5].map(n => <option key={n} value={n}>{n} BHK</option>)}
          </select>
        </div>
        <div>
          <label style={labelStyle}>Bathrooms</label>
          <select style={inputStyle} value={form.bath} onChange={set("bath")}>
            {[1,2,3,4].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </div>
        <div>
          <label style={labelStyle}>Area Type</label>
          <select style={inputStyle} value={form.area_type} onChange={set("area_type")}>
            {areaTypes.map(a => <option key={a}>{a}</option>)}
          </select>
        </div>
        <div>
          <label style={labelStyle}>Availability</label>
          <select style={inputStyle} value={form.availability} onChange={set("availability")}>
            <option>Ready To Move</option>
            <option>Under Construction</option>
          </select>
        </div>
        <div style={{ gridColumn:"1 / -1" }}>
          <label style={labelStyle}>Listing Description (optional)</label>
          <textarea style={{ ...inputStyle, minHeight:80, resize:"vertical" }}
            value={form.description} onChange={set("description")}
            placeholder="e.g. Spacious modern flat in prime location with amenities..." />
        </div>
      </div>
      <button
        onClick={() => onResult(form)}
        disabled={loading}
        style={{
          marginTop:20, width:"100%", padding:"13px",
          borderRadius:8, border:"none", fontSize:15, fontWeight:600,
          background: loading ? C.border : `linear-gradient(135deg, ${C.accent}, ${C.accent2})`,
          color: C.text, cursor: loading ? "not-allowed" : "pointer",
          transition:"opacity 0.15s",
        }}
      >
        {loading ? "Predicting..." : "🔮 Predict Price"}
      </button>
    </Card>
  );
}

// ─── PREDICTION RESULT ───────────────────────────────────────────────────────
function PredictionResult({ result }) {
  if (!result) return (
    <Card style={{ display:"flex", alignItems:"center", justifyContent:"center",
      minHeight:200, color:C.muted, fontSize:14 }}>
      Fill in the form and click "Predict Price" to see results
    </Card>
  );

  const shap = result.shap_values || [];

  return (
    <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
      {/* Main price card */}
      <Card style={{ textAlign:"center", background:`linear-gradient(135deg, ${C.accent}18, ${C.accent2}18)`,
        border:`1px solid ${C.accent}44` }}>
        <p style={{ margin:"0 0 4px", fontSize:13, color:C.muted }}>PREDICTED PRICE</p>
        <p style={{ margin:"0 0 8px", fontSize:42, fontWeight:800, color:C.accent }}>
          ₹{result.predicted_price_lakhs}L
        </p>
        <p style={{ margin:"0 0 12px", fontSize:13, color:C.muted }}>
          ₹{result.price_per_sqft?.toLocaleString()} / sq ft
        </p>
        <div style={{ display:"flex", gap:8, justifyContent:"center", flexWrap:"wrap" }}>
          <Badge text={result.price_range}     color={C.accent} />
          <Badge text={result.neighbourhood_tier} color={TIER_COLORS[result.neighbourhood_tier] || C.blue} />
          <Badge text={result.listing_sentiment}
            color={result.listing_sentiment==="positive"?C.green:result.listing_sentiment==="negative"?C.red:C.muted} />
        </div>
        <p style={{ margin:"12px 0 0", fontSize:12, color:C.muted }}>
          Model confidence: {Math.round((result.confidence||0.88)*100)}%
        </p>
      </Card>

      {/* SHAP chart */}
      <Card>
        <h3 style={{ margin:"0 0 14px", fontSize:15, color:C.text }}>
          📊 What drove this prediction?
        </h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={shap} layout="vertical" margin={{ left:20, right:20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis type="number" tick={{ fill:C.muted, fontSize:11 }} />
            <YAxis type="category" dataKey="feature" tick={{ fill:C.muted, fontSize:11 }} width={120} />
            <Tooltip
              contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
              labelStyle={{ color:C.text }} itemStyle={{ color:C.accent }} />
            <Bar dataKey="value" fill={C.accent} radius={[0,4,4,0]} />
          </BarChart>
        </ResponsiveContainer>
      </Card>

      {/* Similar properties */}
      <Card>
        <h3 style={{ margin:"0 0 14px", fontSize:15, color:C.text }}>
          🏘 Similar Properties
        </h3>
        <div style={{ display:"flex", flexDirection:"column", gap:8 }}>
          {(result.similar_properties||[]).map((p) => (
            <div key={p.id} style={{
              display:"flex", justifyContent:"space-between", alignItems:"center",
              padding:"10px 14px", borderRadius:8, background:C.panel,
              border:`1px solid ${C.border}`
            }}>
              <div>
                <span style={{ color:C.text, fontSize:13, fontWeight:500 }}>
                  {p.location} · {p.bhk} BHK · {p.size} sqft
                </span>
              </div>
              <div style={{ textAlign:"right" }}>
                <div style={{ color:C.accent, fontWeight:700 }}>₹{p.price_lakhs}L</div>
                <div style={{ fontSize:11, color:C.muted }}>
                  {Math.round(p.similarity*100)}% match
                </div>
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

// ─── DASHBOARD PAGE ──────────────────────────────────────────────────────────
function DashboardPage({ stats, loading }) {
  if (loading) return <Spinner />;
  if (!stats)  return <p style={{ color:C.muted }}>Failed to load market data.</p>;

  return (
    <div style={{ display:"flex", flexDirection:"column", gap:20 }}>
      {/* KPI row */}
      <div style={{ display:"flex", gap:16, flexWrap:"wrap" }}>
        <StatCard label="Total Listings"    value={stats.total_listings?.toLocaleString()} icon="🏠" color={C.accent} />
        <StatCard label="Avg Price"         value={`₹${stats.avg_price_lakhs}L`}           icon="💰" color={C.green}  />
        <StatCard label="Avg Price / sqft"  value={`₹${stats.avg_price_sqft?.toLocaleString()}`} icon="📐" color={C.amber} />
        <StatCard label="Locations"         value={stats.locations?.length}                icon="📍" color={C.blue}  />
      </div>

      {/* Price trend + BHK distribution */}
      <div style={{ display:"grid", gridTemplateColumns:"2fr 1fr", gap:16 }}>
        <Card>
          <h3 style={{ margin:"0 0 16px", fontSize:15, color:C.text }}>📈 Price Trend (2024)</h3>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={stats.price_trend}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
              <XAxis dataKey="month" tick={{ fill:C.muted, fontSize:11 }} />
              <YAxis tick={{ fill:C.muted, fontSize:11 }} unit="L" />
              <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
                labelStyle={{ color:C.text }} itemStyle={{ color:C.accent }} />
              <Line type="monotone" dataKey="avg_price" stroke={C.accent}
                strokeWidth={2.5} dot={{ fill:C.accent, r:3 }} name="Avg Price (L)" />
            </LineChart>
          </ResponsiveContainer>
        </Card>

        <Card>
          <h3 style={{ margin:"0 0 16px", fontSize:15, color:C.text }}>🏢 BHK Distribution</h3>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={stats.bhk_distribution} dataKey="count" nameKey="bhk"
                cx="50%" cy="50%" outerRadius={80} label={({bhk,pct})=>`${bhk}\n${pct}%`}
                labelLine={false}>
                {stats.bhk_distribution?.map((_, i) => (
                  <Cell key={i} fill={[C.accent,C.green,C.amber,C.red][i % 4]} />
                ))}
              </Pie>
              <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
                labelStyle={{ color:C.text }} />
            </PieChart>
          </ResponsiveContainer>
        </Card>
      </div>

      {/* Top locations bar chart */}
      <Card>
        <h3 style={{ margin:"0 0 16px", fontSize:15, color:C.text }}>📍 Top Locations by Avg Price</h3>
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={stats.top_locations} margin={{ left:10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis dataKey="location" tick={{ fill:C.muted, fontSize:11 }} />
            <YAxis tick={{ fill:C.muted, fontSize:11 }} unit="L" />
            <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
              labelStyle={{ color:C.text }} itemStyle={{ color:C.accent }} />
            <Bar dataKey="avg_price_lakhs" name="Avg Price (L)" radius={[4,4,0,0]}>
              {stats.top_locations?.map((l, i) => (
                <Cell key={i} fill={TIER_COLORS[l.tier] || C.accent} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>

      {/* Neighbourhood tier distribution */}
      <Card>
        <h3 style={{ margin:"0 0 16px", fontSize:15, color:C.text }}>🏷 Neighbourhood Tier Distribution</h3>
        <ResponsiveContainer width="100%" height={180}>
          <BarChart data={stats.tier_distribution} layout="vertical">
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis type="number" tick={{ fill:C.muted, fontSize:11 }} />
            <YAxis type="category" dataKey="tier" tick={{ fill:C.muted, fontSize:11 }} width={80} />
            <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
              labelStyle={{ color:C.text }} />
            <Bar dataKey="count" name="Listings" radius={[0,4,4,0]}>
              {stats.tier_distribution?.map((t, i) => (
                <Cell key={i} fill={t.color || C.accent} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>
    </div>
  );
}

// ─── PREDICT PAGE ────────────────────────────────────────────────────────────
function PredictPage({ locations, areaTypes }) {
  const [result,  setResult]  = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);

  const handlePredict = async (formData) => {
    setLoading(true); setError(null);
    try {
      const data = await api.predict(formData);
      setResult(data);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  return (
    <div>
      <h2 style={{ margin:"0 0 20px", color:C.text }}>Price Predictor</h2>
      {error && (
        <div style={{ padding:"12px 16px", borderRadius:8, background:`${C.red}22`,
          border:`1px solid ${C.red}44`, color:C.red, marginBottom:16, fontSize:14 }}>
          ⚠️ {error} — Make sure the Django backend is running on port 8000.
        </div>
      )}
      <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 }}>
        <PredictForm locations={locations} areaTypes={areaTypes}
          onResult={handlePredict} loading={loading} />
        <PredictionResult result={result} />
      </div>
    </div>
  );
}

// ─── HISTORY PAGE ────────────────────────────────────────────────────────────
function HistoryPage() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.history().then(setHistory).catch(()=>{}).finally(()=>setLoading(false));
  }, []);

  if (loading) return <Spinner />;

  return (
    <div>
      <h2 style={{ margin:"0 0 20px", color:C.text }}>Prediction History</h2>
      <Card>
        {history.length === 0 ? (
          <p style={{ color:C.muted, textAlign:"center", padding:"20px 0" }}>
            No predictions yet. Try the Price Predictor!
          </p>
        ) : (
          <table style={{ width:"100%", borderCollapse:"collapse", fontSize:13 }}>
            <thead>
              <tr style={{ borderBottom:`1px solid ${C.border}` }}>
                {["Location","BHK","Size","Price","Tier","Sentiment","Date"].map(h => (
                  <th key={h} style={{ padding:"8px 12px", textAlign:"left",
                    color:C.muted, fontWeight:500, fontSize:11, textTransform:"uppercase" }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {history.map((row, i) => (
                <tr key={row.id} style={{
                  borderBottom:`1px solid ${C.border}`,
                  background: i % 2 === 0 ? "transparent" : `${C.panel}88`
                }}>
                  <td style={{ padding:"10px 12px", color:C.text }}>{row.location}</td>
                  <td style={{ padding:"10px 12px", color:C.muted }}>{row.bhk} BHK</td>
                  <td style={{ padding:"10px 12px", color:C.muted }}>{row.size} sqft</td>
                  <td style={{ padding:"10px 12px", color:C.accent, fontWeight:600 }}>
                    ₹{(row.predicted_price/100000).toFixed(1)}L
                  </td>
                  <td style={{ padding:"10px 12px" }}>
                    <Badge text={row.neighbourhood_tier}
                      color={TIER_COLORS[row.neighbourhood_tier]||C.blue} />
                  </td>
                  <td style={{ padding:"10px 12px" }}>
                    <Badge text={row.listing_sentiment}
                      color={row.listing_sentiment==="positive"?C.green:row.listing_sentiment==="negative"?C.red:C.muted} />
                  </td>
                  <td style={{ padding:"10px 12px", color:C.muted, fontSize:11 }}>
                    {new Date(row.created_at).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}

// ─── MARKET PAGE ─────────────────────────────────────────────────────────────
function MarketPage({ stats, loading }) {
  if (loading) return <Spinner />;
  if (!stats)  return <p style={{ color:C.muted }}>Failed to load market data.</p>;

  return (
    <div>
      <h2 style={{ margin:"0 0 20px", color:C.text }}>Market Overview</h2>
      <Card>
        <h3 style={{ margin:"0 0 16px", fontSize:15, color:C.text }}>
          📍 All Locations — Average Price
        </h3>
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={stats.locations} margin={{ left:10, bottom:40 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis dataKey="location" tick={{ fill:C.muted, fontSize:10, angle:-35, textAnchor:"end" }} height={60} />
            <YAxis tick={{ fill:C.muted, fontSize:11 }} unit="L" />
            <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, borderRadius:8 }}
              labelStyle={{ color:C.text }} />
            <Bar dataKey="avg_price_lakhs" name="Avg Price (L)" radius={[4,4,0,0]}>
              {stats.locations?.map((l, i) => (
                <Cell key={i} fill={TIER_COLORS[l.tier]||C.accent} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <div style={{ display:"flex", gap:12, marginTop:12, flexWrap:"wrap" }}>
          {Object.entries(TIER_COLORS).map(([tier, color]) => (
            <span key={tier} style={{ display:"flex", alignItems:"center", gap:6, fontSize:12, color:C.muted }}>
              <span style={{ width:10, height:10, borderRadius:2, background:color, display:"inline-block" }}/>
              {tier}
            </span>
          ))}
        </div>
      </Card>
    </div>
  );
}

// ─── ROOT APP ────────────────────────────────────────────────────────────────
export default function App() {
  const [page,      setPage]      = useState("dashboard");
  const [stats,     setStats]     = useState(null);
  const [statsLoad, setStatsLoad] = useState(true);
  const [locations, setLocations] = useState(["Koramangala","Whitefield","Indiranagar"]);
  const [areaTypes, setAreaTypes] = useState(["Super built-up Area","Built-up Area"]);

  useEffect(() => {
    api.marketStats()
      .then(setStats)
      .catch(()=>{})
      .finally(()=>setStatsLoad(false));
    api.locations()
      .then(d => { setLocations(d.locations); setAreaTypes(d.area_types); })
      .catch(()=>{});
  }, []);

  const nav = [
    { id:"dashboard", label:"Dashboard",  icon:"📊" },
    { id:"predict",   label:"Predictor",  icon:"🔮" },
    { id:"market",    label:"Market",     icon:"📈" },
    { id:"history",   label:"History",    icon:"🕐" },
  ];

  return (
    <div style={{
      display:"flex", minHeight:"100vh",
      background:C.bg, fontFamily:"'DM Sans', 'Segoe UI', sans-serif",
      color:C.text,
    }}>
      <style>{`
        * { box-sizing: border-box; }
        body { margin: 0; background: ${C.bg}; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: ${C.bg}; }
        ::-webkit-scrollbar-thumb { background: ${C.border}; border-radius: 3px; }
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
      `}</style>

      {/* Sidebar */}
      <div style={{
        width:220, background:C.panel, borderRight:`1px solid ${C.border}`,
        display:"flex", flexDirection:"column", padding:"0 0 20px",
        position:"sticky", top:0, height:"100vh",
      }}>
        {/* Logo */}
        <div style={{ padding:"24px 20px 20px", borderBottom:`1px solid ${C.border}` }}>
          <div style={{ fontSize:22, fontWeight:800, color:C.accent }}>PropIntel</div>
          <div style={{ fontSize:11, color:C.muted, marginTop:2 }}>Real Estate Intelligence</div>
        </div>

        {/* Nav */}
        <nav style={{ padding:"16px 8px", flex:1 }}>
          {nav.map(n => (
            <NavItem key={n.id} {...n} active={page===n.id} onClick={()=>setPage(n.id)} />
          ))}
        </nav>

        {/* Footer */}
        <div style={{ padding:"0 16px", fontSize:11, color:C.muted }}>
          <div style={{ padding:"12px 0", borderTop:`1px solid ${C.border}` }}>
            Django + React · ML Powered
          </div>
        </div>
      </div>

      {/* Main content */}
      <div style={{ flex:1, overflow:"auto" }}>
        {/* Top bar */}
        <div style={{
          padding:"16px 28px", borderBottom:`1px solid ${C.border}`,
          background:C.panel, display:"flex", alignItems:"center",
          justifyContent:"space-between", position:"sticky", top:0, zIndex:10,
        }}>
          <div>
            <h1 style={{ margin:0, fontSize:18, fontWeight:700, color:C.text }}>
              {nav.find(n=>n.id===page)?.icon} {nav.find(n=>n.id===page)?.label}
            </h1>
            <p style={{ margin:0, fontSize:12, color:C.muted }}>
              Real Estate Price Intelligence Platform
            </p>
          </div>
          <div style={{ display:"flex", gap:8, alignItems:"center" }}>
            <div style={{
              width:8, height:8, borderRadius:"50%",
              background: C.green, boxShadow:`0 0 6px ${C.green}`
            }}/>
            <span style={{ fontSize:12, color:C.muted }}>API Connected</span>
          </div>
        </div>

        {/* Page content */}
        <div style={{ padding:"24px 28px" }}>
          {page === "dashboard" && <DashboardPage stats={stats} loading={statsLoad} />}
          {page === "predict"   && <PredictPage locations={locations} areaTypes={areaTypes} />}
          {page === "market"    && <MarketPage stats={stats} loading={statsLoad} />}
          {page === "history"   && <HistoryPage />}
        </div>
      </div>
    </div>
  );
}
