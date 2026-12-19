export default function ClassificationCard({ classification }) {
    if (!classification) return null;
    const pct = (val) => `${((val ?? 0) * 100).toFixed(1)}%`;

    if (classification.status === "unavailable") {
        return (
            <div className="notice notice-warn">
                <strong>CNN Classifier Unavailable:</strong> {classification.reason || "No ONNX model loaded."}
            </div>
        );
    }

    return (
        <div className="card">
            <h3>
                {classification.status === "rejected"
                    ? `Rejected / Uncertain (${pct(classification.confidence)})`
                    : `${classification.top_label} (${pct(classification.confidence)})`}
            </h3>
            {classification.reason && <p className="muted">{classification.reason}</p>}
            <ul className="score-list">
                {(classification.top_k || []).map((item) => (
                    <li key={item.label} className="score-row">
                        <span>{item.label}</span>
                        <div className="bar-track">
                            <div className="bar-fill" style={{ width: pct(item.confidence) }} />
                        </div>
                        <span>{pct(item.confidence)}</span>
                    </li>
                ))}
            </ul>
        </div>
    );
}