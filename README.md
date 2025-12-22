# GraphRAG Frontend (Optimized)

Lightweight Flask UI plus GraphRAG engine for querying a Neo4j knowledge graph with OpenAI models. Includes a PDF→KG builder to ingest specs (text, figures, tables) and create embeddings.

## Features
- Browser chat UI with retrieval-only or hybrid (retrieval + model prior) modes.
- Embedding-based chunk ranking with Neo4j-backed context graph.
- Optional LLM relation extraction to enrich the graph.
- PDF asset extraction (text, tables via Camelot, figures with OCR) and batch embedding pipeline.

## Requirements
- Python 3.10+ recommended.
- System deps: Tesseract OCR, Ghostscript (for Camelot), Poppler/Freetype stack for PyMuPDF; ensure they are on PATH.
- Python deps: see `requirements.txt`.
- spaCy model: `python -m spacy download en_core_web_sm`.

## Configuration
Create a `.env` in the project root:
```
NEO4J_URI=bolt+s://<your-uri>
NEO4J_USER=neo4j
NEO4J_PASSWORD=<password>
OPENAI_KEY=<api-key>
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_MODEL=gpt-5
```

## Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run the chat app
```bash
python app.py
# Opens http://127.0.0.1:8080
```
- `/ask` POST expects JSON `{ "question": "...", "mode": "retrieval"|"hybrid" }`.
- `/status` reports whether the engine warmed up; `/shutdown` stops the server.

## Build the knowledge graph
`kg_creation_enhanced.py` ingests a PDF, extracts assets, embeds chunks, and writes to Neo4j.
```bash
python kg_creation_enhanced.py `
  --pdf path/to/spec.pdf `
  --out ./output_dir `
  --neo4j-uri bolt+s://<uri> `
  --neo4j-user neo4j `
  --neo4j-pw <password> `
  --openai-key <api-key> `
  --embedding-model text-embedding-3-large `
  --llm-model gpt-5
```
- Adds Document/Page/Chunk/Table/Figure/Entity/Relation nodes, embeddings, and indexes.
- `--no-llm-relations` disables relation extraction. `--rate` throttles embedding batches.

## Retrieval engine details
- Implemented in `graph_rag_vectorv4.py`.
- Loads cached embeddings from `embeddings_cache.npz` when available; otherwise fetches chunks from Neo4j and rebuilds cache.
- Filters candidates by label hints from `GRAPH_TAG_LABELS` env (defaults to `HBM4,HBM3,PMIC`), then ranks via cosine similarity.

## Packaging (optional)
- `GraphRAG.spec` configures PyInstaller, bundling templates, static assets, `.env`, and openai/neo4j hooks.
```bash
pyinstaller GraphRAG.spec
```

## Tips & troubleshooting
- Ensure Neo4j is reachable and populated before starting the app; missing embeddings will raise an error on warm-up.
- Camelot needs Ghostscript; if tables aren’t detected, check `manifest.json` under `--out`.
- Tesseract should be on PATH for figure OCR (`pytesseract`).
- For large PDFs, adjust `--chunk-size`, `--overlap`, and `--batch-size` to control embedding volume.
