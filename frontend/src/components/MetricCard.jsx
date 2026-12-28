export default function MetricCard({ title, value, note }) {
  return <div className="metric-card">
    <div className="metric-title">{title}</div>
    <div className="metric-value">{value}</div>
    {note && <div className="metric-note">{note}</div>}
  </div>;
}
