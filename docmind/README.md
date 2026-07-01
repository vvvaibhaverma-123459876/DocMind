# DocMind

Personal document RAG assistant for PDF, text, and Markdown files.

```mermaid
flowchart LR
  Upload --> Chunk[500-token chunks / 50 overlap]
  Chunk --> Embed[all-MiniLM-L6-v2]
  Embed --> Store[Persistent vector index]
  Query --> Retrieve[Top-k retrieval]
  Retrieve --> Prompt[Citation-forcing prompt]
  Prompt --> Answer[Answer with page citations]
```

## Design Decisions

- Chunking uses word-token approximation at 500 tokens with 50-token overlap. This keeps chunks large enough for context but small enough for precise citations.
- The vector layer uses sentence-transformers when available with a deterministic fallback for constrained environments.
- The prompt requires citations from retrieved chunks and refuses unsupported claims in production LLM modes.

## Run

```bash
uvicorn docmind.backend.main:app --reload --port 8011
streamlit run docmind/frontend/app.py --server.port 8511
```

HF Spaces can run the Streamlit app with `API_BASE_URL` pointing at a Render-hosted FastAPI service.

