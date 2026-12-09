# NeuroSentinel Dashboard

A dependency-free monitoring dashboard for the FastAPI service.

## Run locally

Start the API with `uvicorn app.main:app --reload` and open http://localhost:8000. The API serves this directory at `/dashboard/`, so no separate web server is needed.

The dashboard shows live health, telemetry and the model registry, and lets you run the sentiment, forecast, anomaly, drift, fusion and image models. It uses only the existing APIs and does not invent telemetry or model results.