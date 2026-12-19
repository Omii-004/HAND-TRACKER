import { useEffect, useRef, useState } from "react";
import { getLiveWebSocketUrl } from "../api/visioClient";
import ClassificationCard from "./ClassificationCard";

export default function LiveVision() {
    const [running, setRunning] = useState(false);
    const [classify, setClassify] = useState(false);
    const [error, setError] = useState("");
    const [frameSrc, setFrameSrc] = useState("");
    const [liveData, setLiveData] = useState({ hands: [], classification: null });

    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const wsRef = useRef(null);
    const streamRef = useRef(null);
    const timerRef = useRef(null);
    const inFlightRef = useRef(false);

    function stopStream() {
        if (timerRef.current) clearInterval(timerRef.current);
        timerRef.current = null;
        if (wsRef.current) wsRef.current.close();
        wsRef.current = null;
        if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        if (videoRef.current) videoRef.current.srcObject = null;
        inFlightRef.current = false;
        setRunning(false);
    }

    useEffect(() => stopStream, []);

    function sendFrame() {
        const ws = wsRef.current;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN || inFlightRef.current) return;
        if (!video || video.readyState < 2 || !canvas) return;
        canvas.width = 480;
        canvas.height = 360;
        canvas.getContext("2d").drawImage(video, 0, 0, 480, 360);
        inFlightRef.current = true;
        canvas.toBlob(
            (blob) => {
                if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob);
                else inFlightRef.current = false;
            },
            "image/jpeg",
            0.75
        );
    }

    async function startStream() {
        setError("");
        if (!navigator.mediaDevices?.getUserMedia) {
            setError("Webcam API unavailable in this browser.");
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
            streamRef.current = stream;
            if (videoRef.current) videoRef.current.srcObject = stream;
            const ws = new WebSocket(getLiveWebSocketUrl({ trackMotion: true, classify, draw: true }));
            wsRef.current = ws;
            ws.onopen = () => {
                setRunning(true);
                timerRef.current = setInterval(sendFrame, 80);
            };
            ws.onmessage = (evt) => {
                inFlightRef.current = false;
                const msg = JSON.parse(evt.data);
                if (msg.error) setError(msg.error);
                if (msg.annotated_frame_b64) setFrameSrc(`data:image/jpeg;base64,${msg.annotated_frame_b64}`);
                setLiveData({ hands: msg.hands || [], classification: msg.classification || null });
            };
            ws.onerror = () => setError("WebSocket connection error.");
            ws.onclose = () => stopStream();
        } catch (err) {
            setError(err.message || "Camera permission denied.");
            stopStream();
        }
    }

    return (
        <section className="panel">
            <div className="controls">
                <button onClick={running ? stopStream : startStream}>{running ? "Stop Camera" : "Start Camera"}</button>
                <label className="toggle">
                    <input type="checkbox" checked={classify} disabled={running} onChange={(e) => setClassify(e.target.checked)} />
                    Run CNN Classification
                </label>
            </div>
            {error && <div className="notice notice-err">{error}</div>}
            <div className="split-grid">
                <div className="preview-box">
                    <video ref={videoRef} autoPlay playsInline muted className={frameSrc && running ? "hidden" : ""} />
                    {frameSrc && running && <img src={frameSrc} alt="Live annotated vision" />}
                    <canvas ref={canvasRef} className="hidden" />
                </div>
                <div className="results-col">
                    <div className="card">
                        <h3>Live Hand Interaction ({liveData.hands.length})</h3>
                        {liveData.hands.length === 0 ? (
                            <p className="muted">{running ? "No hands in frame." : "Start camera to stream."}</p>
                        ) : (
                            liveData.hands.map((h, i) => (
                                <p key={i}>{h.handedness}: <strong>{h.pose}</strong> {h.motion ? `• Motion: ${h.motion}` : ""}</p>
                            ))
                        )}
                    </div>
                    <ClassificationCard classification={liveData.classification} />
                </div>
            </div>
        </section>
    );
}