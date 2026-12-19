/** Centralized API and WebSocket client for VISIO backend. */

export async function fetchHealth() {
    const res = await fetch("/health");
    if (!res.ok) {
        throw new Error(`Health check failed (${res.status})`);
    }
    return res.json();
}

export async function analyzeImage(file) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/analyze/image", { method: "POST", body: form });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Request failed (${res.status})`);
    }
    return res.json();
}

export function getLiveWebSocketUrl({ trackMotion = true, classify = false, draw = true } = {}) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const params = new URLSearchParams({
        track_motion: String(trackMotion),
        classify: String(classify),
        draw: String(draw),
    });
    return `${proto}//${window.location.host}/ws/live?${params.toString()}`;
}