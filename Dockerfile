# Serves the FastAPI backend (api/main.py) only -- the frontend is a static
# site meant to be deployed separately (see netlify.toml).
#
# The vector index must already exist at data/chroma/ before building this
# image (run ingest/extract.py then ingest/build_index.py locally first).
# Docker COPY reads straight from disk, so it picks up that generated index
# even though data/chroma/ is gitignored.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the multilingual embedding model at build time so the first
# request after a cold start doesn't have to hit the Hugging Face Hub.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

COPY api/ api/
COPY data/sources.json data/sources.json
COPY data/chroma/ data/chroma/

EXPOSE 8000
ENV PORT=8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
