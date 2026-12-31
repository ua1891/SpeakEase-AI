"""SpeakEase AI — FastAPI backend skeleton (Week 1 Day 1 setup).

Model inference endpoints (/predict-word, /generate) will be added in Week 3.
"""

from fastapi import FastAPI

app = FastAPI(
    title="SpeakEase AI API",
    description="English AAC predictive communication assistant research prototype.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status without storing or logging raw user inputs."""
    return {"status": "ok"}
