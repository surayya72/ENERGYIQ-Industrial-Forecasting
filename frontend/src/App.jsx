import { useEffect, useState } from "react";
import {
  Activity, AlertTriangle, BarChart3, Bolt, BrainCircuit, CalendarDays,
  ChartNoAxesCombined, Gauge, LayoutDashboard, Play, RefreshCw, Zap
} from "lucide-react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis
} from "recharts";
import {
  getSummary, getEda, trainModels, getModels, getForecast, getAnomalies,
  getActualPredicted
} from "./api";
import MetricCard from "./components/MetricCard";

const navItems = [
  ["Overview", LayoutDashboard], ["EDA", BarChart3], ["Model Training", BrainCircuit],
  ["Forecasting", CalendarDays], ["Peak Load", Gauge], ["Anomaly Detection", AlertTriangle],
  ["Model Evaluation", ChartNoAxesCombined]
];

export default function App() {
  const [page, setPage] = useState("Overview");
  const [summary, setSummary] = useState(null);
  const [eda, setEda] = useState(null);
  const [models, setModels] = useState([]);
  const [forecast, setForecast] = useState(null);
  const [anomalies, setAnomalies] = useState(null);
  const [actual, setActual] = useState([]);
  const [model, setModel] = useState("Random Forest");
  const [horizon, setHorizon] = useState("24h");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  async function refresh() {
    try {
      const [s, e, m, a] = await Promise.all([getSummary(), getEda(), getModels(), getActualPredicted()]);
      setSummary(s); setEda(e); setModels(m.results || []); setActual(a.records || []);
    } catch (err) { setMessage(err.response?.data?.detail || "Cannot connect to API. Start FastAPI first."); }
  }
  useEffect(() => { refresh(); }, []);

  async function train() {
    setBusy(true); setMessage("Training three models with GridSearchCV and time-series cross-validation...");
    try {
      const result = await trainModels();
      setModels(result.results);
      const a = await getActualPredicted(); setActual(a.records || []);
      setMessage(`Training complete. Best model: ${result.metadata.best_model}`);
    } catch (err) { setMessage(err.response?.data?.detail || err.message); }
    finally { setBusy(false); }
  }
  async function runForecast() {
    setBusy(true); setMessage("");
    try { setForecast(await getForecast(model, horizon)); }
    catch (err) { setMessage(err.response?.data?.detail || err.message); }
    finally { setBusy(false); }
  }
  async function runAnomalies() {
    setBusy(true);
    try { setAnomalies(await getAnomalies(0.015)); }
    catch (err) { setMessage(err.response?.data?.detail || err.message); }
    finally { setBusy(false); }
  }

  const fmt = n => Number(n || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  const chartForecast = forecast?.forecast?.filter((_, i) => {
    const step = horizon === "30d" ? 96 : horizon === "7d" ? 24 : 1;
    return i % step === 0;
  }) || [];

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><Zap size={22}/></div><div><b>ENERGY<span>IQ</span></b><small>INDUSTRIAL ANALYTICS</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      {navItems.map(([label, Icon]) => <button key={label}
        className={`nav-item ${page === label ? "active" : ""}`} onClick={() => setPage(label)}>
        <Icon size={18}/><span>{label}</span>
      </button>)}
      <div className="sidebar-bottom"><span className="status-dot"/> Local API connection</div>
    </aside>

    <main className="main-content">
      <header className="topbar">
        <div><div className="eyebrow">INDUSTRIAL ENERGY MANAGEMENT</div><h1>{page}</h1></div>
        <button className="ghost-btn" onClick={refresh}><RefreshCw size={16}/> Refresh data</button>
      </header>

      {message && <div className="notice">{message}</div>}

      {page === "Overview" && <>
        <section className="hero">
          <div><div className="hero-kicker">SMART ENERGY • MACHINE LEARNING</div>
            <h2>Understand demand.<br/><em>Predict what comes next.</em></h2>
            <p>Monitor historical industrial electricity consumption and use machine learning to forecast demand, detect unusual patterns and identify peak-load intervals.</p>
          </div>
          <div className="hero-art"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><Bolt size={74}/><div className="hero-chip">15 MIN DATA</div></div>
        </section>
        <section className="metric-grid">
          <MetricCard title="TOTAL ENERGY" value={`${fmt(summary?.total_usage_kwh)} kWh`} note="Dataset period"/>
          <MetricCard title="AVERAGE INTERVAL" value={`${fmt(summary?.average_usage_kwh)} kWh`} note="Per 15-minute interval"/>
          <MetricCard title="MAXIMUM INTERVAL" value={`${fmt(summary?.maximum_usage_kwh)} kWh`} note="Observed usage"/>
          <MetricCard title="DATA RECORDS" value={fmt(summary?.records)} note="Preprocessed records"/>
        </section>
        <section className="panel">
          <div className="panel-heading"><div><h3>Daily electricity consumption</h3><p>Historical usage aggregated by day</p></div><span className="tag">HISTORICAL</span></div>
          <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><AreaChart data={eda?.daily || []}><defs><linearGradient id="energyFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#e7a84b" stopOpacity={0.35}/><stop offset="95%" stopColor="#e7a84b" stopOpacity={0}/></linearGradient></defs><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="date" tick={{fontSize:10}} minTickGap={28}/><YAxis tick={{fontSize:11}}/><Tooltip/><Area type="monotone" dataKey="usage_kwh" stroke="#d89536" fill="url(#energyFill)" strokeWidth={2}/></AreaChart></ResponsiveContainer></div>
        </section>
        <div className="info-strip"><Activity size={18}/><span>Dataset: Steel Industry Energy Consumption · 2018 · 15-minute sampling · 11 original columns</span></div>
      </>}

      {page === "EDA" && <section className="panel-grid">
        {[["Daily consumption", eda?.daily], ["Weekly consumption", eda?.weekly], ["Monthly consumption", eda?.monthly]].map(([title, data]) =>
          <div className="panel" key={title}><div className="panel-heading"><h3>{title}</h3></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><LineChart data={data || []}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="date" tick={{fontSize:10}}/><YAxis tick={{fontSize:10}}/><Tooltip/><Line type="monotone" dataKey="usage_kwh" stroke="#d89536" dot={false}/></LineChart></ResponsiveContainer></div></div>)}
        <div className="panel"><div className="panel-heading"><h3>Average usage by hour</h3></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={summary?.hourly_profile || []}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="hour"/><YAxis/><Tooltip/><Bar dataKey="average_usage_kwh" fill="#d89536" radius={[4,4,0,0]}/></BarChart></ResponsiveContainer></div></div>
      </section>}

      {page === "Model Training" && <section className="panel">
        <div className="panel-heading"><div><h3>Train forecasting algorithms</h3><p>Chronological 80/20 split · TimeSeriesSplit · GridSearchCV</p></div><span className="tag">REGRESSION</span></div>
        <div className="algorithm-grid">{["Decision Tree Regressor","Random Forest Regressor","Support Vector Regression"].map((n,i)=><div className="algorithm" key={n}><div className="algorithm-number">0{i+1}</div><b>{n}</b><small>{["Tree-based baseline","Ensemble learning","Kernel-based regression"][i]}</small></div>)}</div>
        <button className="primary-btn" disabled={busy} onClick={train}><Play size={16}/>{busy ? "Training..." : "Train and compare all models"}</button>
        <p className="muted">Training may take a few minutes. Do not close the backend terminal while it runs.</p>
        {models.length > 0 && <ResultsTable rows={models}/>}
      </section>}

      {page === "Forecasting" && <section className="panel">
        <div className="panel-heading"><div><h3>Multi-horizon electricity forecast</h3><p>Recursive 15-minute predictions using historical lag features</p></div><span className="tag">PREDICTIVE</span></div>
        <div className="form-row"><label>Algorithm<select value={model} onChange={e=>setModel(e.target.value)}><option>Random Forest</option><option>Decision Tree</option><option>SVR</option></select></label><label>Forecast horizon<select value={horizon} onChange={e=>setHorizon(e.target.value)}><option value="24h">Next 24 hours</option><option value="7d">Next 7 days</option><option value="30d">Next 30 days</option></select></label><button className="primary-btn" disabled={busy} onClick={runForecast}>Generate forecast</button></div>
        {forecast && <><div className="metric-grid three"><MetricCard title="EXPECTED PEAK" value={`${fmt(forecast.summary.peak_usage_kwh)} kWh`} note={new Date(forecast.summary.peak_timestamp).toLocaleString()}/><MetricCard title="AVERAGE FORECAST" value={`${fmt(forecast.summary.average_forecast_kwh)} kWh`}/><MetricCard title="HIGH DEMAND INTERVALS" value={forecast.summary.high_demand_intervals}/></div><div className="chart-wrap large"><ResponsiveContainer width="100%" height="100%"><AreaChart data={chartForecast}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="timestamp" tick={{fontSize:10}}/><YAxis/><Tooltip/><Area dataKey="predicted_usage_kwh" stroke="#d89536" fill="#f3d7a8" name="Predicted kWh"/></AreaChart></ResponsiveContainer></div><button className="secondary-btn" onClick={()=>downloadCsv(forecast.forecast,"electricity_forecast.csv")}>Download forecast CSV</button></>}
      </section>}

      {page === "Peak Load" && <section className="panel">
        <div className="panel-heading"><div><h3>Peak load management</h3><p>Demand bands use the training-period consumption quantiles.</p></div><Gauge/></div>
        <p className="muted">Generate a forecast in the Forecasting section. Predicted intervals are classified as Low, Medium or High using training-set thresholds. High-demand periods should be reviewed against production and safety requirements before rescheduling.</p>
        {forecast && <div className="demand-grid">{["Low","Medium","High"].map(level=><div className={`demand-card ${level.toLowerCase()}`} key={level}><b>{level} demand</b><strong>{forecast.forecast.filter(x=>x.demand_level===level).length}</strong><small>15-minute intervals</small></div>)}</div>}
        {!forecast && <div className="empty-state">Generate a forecast first to view predicted peak-load intervals.</div>}
      </section>}

      {page === "Anomaly Detection" && <section className="panel">
        <div className="panel-heading"><div><h3>Unusual consumption detection</h3><p>Isolation Forest unsupervised anomaly detection</p></div><AlertTriangle/></div>
        <button className="primary-btn" disabled={busy} onClick={runAnomalies}>Run anomaly detection</button>
        {anomalies && <><div className="metric-grid three"><MetricCard title="RECORDS ANALYSED" value={fmt(anomalies.total_records)}/><MetricCard title="ANOMALIES" value={fmt(anomalies.anomaly_count)}/><MetricCard title="FLAG RATE" value={`${(100*anomalies.anomaly_count/anomalies.total_records).toFixed(2)}%`}/></div><div className="table-wrap"><table><thead><tr><th>Timestamp</th><th>Usage kWh</th><th>Alert</th></tr></thead><tbody>{anomalies.anomalies.slice(0,100).map((x,i)=><tr key={i}><td>{new Date(x.timestamp).toLocaleString()}</td><td>{fmt(x.Usage_kWh)}</td><td><span className="danger-pill">Unusual consumption</span></td></tr>)}</tbody></table></div></>}
      </section>}

      {page === "Model Evaluation" && <section className="panel">
        <div className="panel-heading"><div><h3>Model performance comparison</h3><p>Chronological holdout metrics</p></div><ChartNoAxesCombined/></div>
        {models.length ? <><ResultsTable rows={models}/><div className="chart-wrap large"><ResponsiveContainer width="100%" height="100%"><BarChart data={models}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="model"/><YAxis/><Tooltip/><Legend/><Bar dataKey="mae" fill="#d89536"/><Bar dataKey="rmse" fill="#395b65"/></BarChart></ResponsiveContainer></div></> : <div className="empty-state">Train the models to see MAE, MSE, RMSE and R² results.</div>}
        {actual.length > 0 && <div className="chart-wrap large"><ResponsiveContainer width="100%" height="100%"><LineChart data={actual}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="timestamp" hide/><YAxis/><Tooltip/><Legend/><Line dataKey="actual" dot={false} stroke="#172f38"/><Line dataKey="Random Forest" dot={false} stroke="#d89536"/></LineChart></ResponsiveContainer></div>}
      </section>}
      <footer>ENERGYIQ · Industrial Electricity Demand Forecasting · Built with React + FastAPI</footer>
    </main>
  </div>;
}

function ResultsTable({ rows }) {
  return <div className="table-wrap"><table><thead><tr><th>Model</th><th>MAE</th><th>MSE</th><th>RMSE</th><th>R²</th></tr></thead><tbody>{rows.map(r=><tr key={r.model}><td><b>{r.model}</b></td><td>{Number(r.mae).toFixed(4)}</td><td>{Number(r.mse).toFixed(4)}</td><td>{Number(r.rmse).toFixed(4)}</td><td>{Number(r.r2).toFixed(4)}</td></tr>)}</tbody></table></div>;
}
function downloadCsv(rows, name) {
  if (!rows?.length) return;
  const headers = Object.keys(rows[0]);
  const csv = [headers.join(","), ...rows.map(r=>headers.map(h=>JSON.stringify(r[h] ?? "")).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], {type:"text/csv"}));
  const a = document.createElement("a"); a.href=url; a.download=name; a.click(); URL.revokeObjectURL(url);
}
