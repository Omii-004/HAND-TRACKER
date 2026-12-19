import { useEffect, useState } from "react";
import { fetchHealth } from "./api/visioClient";
import ImageIntelligence from "./components/ImageIntelligence";
import LiveVision from "./components/LiveVision";

export default function App() {
    const [mode, setMode] = useState("image");
    const [health, setHealth] = useState(null);
    const [healthErr, setHealthErr] = useState("");

    useEffect(() => {
        fetchHealth()
            .then(setHealth)
            .catch((err) => setHealthErr(err.message || "Backend unreachable."));
    }, []);

    return (
        <main className="app">
            <header className="topbar">
                <div>
                    <h1>VISIO</h1>
                    <p className="muted">Multimodal Visual Intelligence & Hand Interaction</p>
                </div>
                <div className="tabs">
                    <button className={mode === "image" ? "active" : ""} onClick={() => setMode("image")}>
                        Image Intelligence
                    </button>
                    <button className={mode === "live" ? "active" : ""} onClick={() => setMode("live")}>
                        Live Vision
                    </button>
                </div>
            </header>
            {healthErr && <div className="notice notice-err">{healthErr}</div>}
            {health && (
                <div className="status-row">
                    {Object.entries(health.models).map(([name, ok]) => (
                        <span key={name} className={`pill ${ok ? "pill-ok" : "pill-off"}`}>
                            {name}: {ok ? "ready" : "missing"}
                        </span>
                    ))}
                </div>
            )}
            {mode === "image" ? <ImageIntelligence /> : <LiveVision />}
        </main>
    );
}