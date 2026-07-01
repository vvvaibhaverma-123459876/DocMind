# DocMind

Production-oriented personal document RAG assistant.

See [docmind/README.md](docmind/README.md) for architecture and design decisions.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn docmind.backend.main:app --reload --port 8011
streamlit run docmind/frontend/app.py --server.port 8511
```

Or with Docker:

```bash
docker compose up --build
```

