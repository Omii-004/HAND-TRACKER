import { useEffect, useState } from "react";
import { analyzeImage } from "../api/visioClient";
import ClassificationCard from "./ClassificationCard";

export default function ImageIntelligence() {
    const [file, setFile] = useState(null);
    const [previewUrl, setPreviewUrl] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const [result, setResult] = useState(null);

    useEffect(() => {
        if (!file) {
            setPreviewUrl("");
            return undefined;
        }
        const url = URL.createObjectURL(file);
        setPreviewUrl(url);
        return () => URL.revokeObjectURL(url);
    }, [file]);

    async function handleAnalyze() {
        if (!file) return;
        setLoading(true);
        setError("");
        try {
            const data = await analyzeImage(file);
            setResult(data);
        } catch (err) {
            setError(err.message || "Failed to analyze image.");
        } finally {
            setLoading(false);
        }
    }

    return (
        <section className="panel">
            <div className="controls">
                <input
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    onChange={(e) => {
                        setFile(e.target.files?.[0] || null);
                        setResult(null);
                        setError("");
                    }}
                />
                <button onClick={handleAnalyze} disabled={!file || loading}>
                    {loading ? "Analyzing..." : "Analyze Image"}
                </button>
            </div>
            {error && <div className="notice notice-err">{error}</div>}
            <div className="split-grid">
                <div className="preview-box">
                    {previewUrl ? <img src={previewUrl} alt="Selected preview" /> : <p className="muted">Select a JPG, PNG, or WebP image.</p>}
                </div>
                <div className="results-col">
                    {result && (
                        <>
                            <p className="muted">Dimensions: {result.width} × {result.height}</p>
                            <ClassificationCard classification={result.classification} />
                            <div className="card">
                                <h3>Detected Hands ({result.hands.length})</h3>
                                {result.hands.length === 0 ? (
                                    <p className="muted">No hands detected in image.</p>
                                ) : (
                                    result.hands.map((h, i) => (
                                        <p key={i}>{h.handedness}: <strong>{h.pose}</strong></p>
                                    ))
                                )}
                            </div>
                        </>
                    )}
                </div>
            </div>
        </section>
    );
}