# TraceRAG backend

FastAPI service for the TraceRAG visual RAG walkthrough.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8010
```

Health check: `http://localhost:8010/api/health`

The `/api/trace` endpoint currently returns a deterministic trace contract so the UI can be built before the real ingestion, retrieval, and generation providers are connected.
