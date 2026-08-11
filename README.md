# State Government Scheme RAG Assistant

![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![Retrieval hit rate](https://img.shields.io/badge/retrieval%20hit%20rate-100%25-brightgreen)
![Languages](https://img.shields.io/badge/languages-5-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Citation-first, multilingual RAG assistant that answers questions about
Indian state government welfare schemes using only real official PDFs.
Every answer shows the exact source sentence, page number, and a link to
the original PDF — never a paraphrased guess. Built to be used by people
who can't read/write comfortably: ask by voice, in your own language, get
back a plain-language answer with proof.

![Demo](docs/demo.gif)

## What makes this more than a "chat with your PDF" demo

Most portfolio RAG projects stop at "it retrieves and answers." This one
also has the parts that make retrieval trustworthy enough to hand to a real
person deciding whether they qualify for money:

- **Hybrid retrieval, not vector-only.** Dense embeddings alone miss exact
  terms buried in noisy OCR text — `api/main.py`'s `/query` blends BM25
  keyword search with vector search, plus a relevance floor on both (see
  [Eval results](#eval-results)) so an off-topic question gets zero
  citations instead of forced "nearest" matches.
- **A data-quality auditor that already caught 3 real bugs.**
  `ingest/check_coverage.py` scans every ingested scheme for how densely it
  mentions actual benefit/eligibility terms, and flagged 2 schemes whose
  only source PDF turned out to be an SSO portal login manual, not the
  scheme's rules — the same failure mode Palanhar Yojana had before its
  real rules PDFs were found and added (see [Known limitations](#known-limitations-and-how-they-were-found) below for the full story).
- **A retrieval eval harness with real numbers**, run against the actual
  API (`/retrieve`, no LLM in the loop so results aren't gated on API rate
  limits), not vibes.
- **Cross-document safety net.** A scheme whose rules come from several
  separately-scanned PDFs (a base document plus later amendment orders)
  gets at least one chunk from *every* document considered together, so a
  numeric disagreement between two official sources is visible to the
  model instead of one silently winning by embedding luck.

## Eval results

Run `python eval/run_eval.py` against a running backend (or see
`eval/results.md` for the last run):

- **Retrieval hit rate: 25/25 (100%)** — the correct scheme is cited for
  every one of 25 hand-written questions spanning all 3 states, 8+
  categories, and both English and Hindi phrasing.
- **Grounding: 1/1** — an out-of-domain question ("What is the capital of
  France?") returns zero citations instead of a forced-nearest hallucinated
  one.
- Average retrieval latency: ~0.5s.

This isn't a static number — `eval/questions.json` is a real, versioned
test set; add a case whenever a new scheme or a new failure mode shows up.

## Known limitations (and how they were found)

**The Palanhar Yojana incident.** Early testing surfaced a question
("what benefits does Palanhar Yojana provide?") that the assistant
couldn't answer despite having a source PDF for it. Investigation found
the ingested `palanhar.pdf` was a 9-page portal *application walkthrough*
(screenshots of form fields) with zero mentions of amounts or eligibility
anywhere in it — not a retrieval bug, a missing-source bug. Fix: found and
added the actual 2022 consolidated rules PDF and an official FAQ doc from
the same government site, extended `data/sources.json` to support multiple
source documents per scheme (each with its own citation URL), and wrote
`ingest/check_coverage.py` to catch this class of bug automatically going
forward — it immediately flagged 2 more schemes with the identical
signature (`indira_mahila_shakti_udyam_protsahan_yojana` and
`mp_mmsky_skill_development`, both currently just portal/course-list PDFs,
queued for the same fix).

**OCR digit errors on scanned Devanagari tables are a real, open risk.**
Cross-checking two independent official PDFs for Palanhar's benefit amounts
found they disagree with each other on the numbers for one category — most
likely a Tesseract OCR misread on one of them (a table border read as an
extra digit), possibly a genuine revision between document dates. Mitigations
in place: the system prompt instructs the model to surface disagreeing
numbers rather than silently pick one, and retrieval guarantees chunks from
every source document are considered together so a conflict is visible when
it exists. What's *not* solved: there's no automatic OCR confidence check,
so a citizen-facing deployment of this should not treat OCR'd monetary
amounts as final without a human spot-check. The honest fix is proper
document-level provenance tracking (e.g. flag OCR'd numeric claims for
review) — noted as a next step, not implemented.

## Scope
- **States**: Rajasthan (14 schemes), Gujarat (10), Madhya Pradesh (10).
  Maharashtra was researched but every candidate PDF's domain
  (`*.maharashtra.gov.in`) refused connections from this network — revisit
  if that changes.
- **Schemes**: 34 total, 38 source documents (see `data/sources.json`)
- **Languages**: English, Hindi, Gujarati, Marathi, Tamil
- **Input**: text or voice — speak a question in any of the 5 supported
  languages, it's transcribed (Gemini) and answered in the same language
- **Categories not yet covered**: Unemployment Allowance and Urban
  Employment for Gujarat/MP/Maharashtra (no verifiable official PDF found)

## Structure
```
data/pdfs/          official scheme PDFs (source of truth)
data/sources.json   scheme metadata + source document URLs
ingest/extract.py   PDF/OCR extraction (Tesseract fallback for scans)
ingest/build_index.py   chunk + embed text into local Chroma vector DB
ingest/check_coverage.py   audits ingested schemes for missing substance
eval/                retrieval eval harness + versioned question set
api/                 FastAPI backend: hybrid retrieval, Groq answer
                      generation, Gemini voice transcription
frontend/             static multilingual chat UI (deployed to Netlify)
```

## Setup
```
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY and GEMINI_API_KEY
```

`GROQ_API_KEY` powers `/query` answer generation (free tier, get one at
https://console.groq.com/keys). `GEMINI_API_KEY` powers voice input on
`/transcribe` (free tier, get one at https://aistudio.google.com/apikey) —
the app still works without it, just without the microphone button.

**OCR (for scanned PDFs)**: install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
and [Poppler](https://github.com/oschwartz10612/poppler-windows/releases),
then drop `hin.traineddata` / `guj.traineddata` (from
[tessdata](https://github.com/tesseract-ocr/tessdata)) into `tessdata/`. Set
`TESSERACT_EXE`/`POPPLER_BIN` in `.env` if they're not on PATH. Not required
to run the API against the already-ingested data, only to re-run `ingest/extract.py`.

## Pipeline
1. `ingest/extract.py` — extract text from PDFs (OCR fallback for scans)
2. `ingest/check_coverage.py` — audit: flag schemes likely missing real
   rules/benefit content (run after step 1, before step 3)
3. `ingest/build_index.py` — chunk + embed text into local Chroma vector DB
4. `api/main.py` — `/query`: hybrid (vector + BM25) retrieval, Groq LLM
   answer generation with a citation-first prompt; `/retrieve`: retrieval
   only, no LLM, used by the eval harness
5. `frontend/index.html` — multilingual chat UI, voice input, calls the API

## Testing
```
pip install -r requirements-dev.txt
pytest tests/                 # unit tests: keyword/state detection, tokenizer, chunking
python eval/run_eval.py       # retrieval quality against a running backend
```

## Deployment

The backend and frontend deploy separately.

### Backend (API) — Docker

The vector index must exist locally first (steps 1-3 in Pipeline above) —
`docker build` copies `data/chroma/` straight from disk into the image.

```
docker build -t rajasthan-scheme-api .
docker run -p 8000:8000 --env-file .env rajasthan-scheme-api
```

Or with Docker Compose:
```
docker compose up --build
```

Deploy the image to any container host (Render, Railway, Fly.io, etc.). Set
`GROQ_API_KEY`, `GEMINI_API_KEY`, and `ALLOWED_ORIGINS` (your frontend's
deployed URL) as environment variables there — don't rely on `.env` being
present in production.

A `Procfile` is included for buildpack-based hosts that skip Docker
entirely, but note: those hosts build from what's in git, and
`data/chroma/` and `data/extracted.json` are gitignored (they're
regenerated locally, not committed). If you deploy that way, either commit
those two paths for that platform or use the Docker path above instead.

### Frontend — Netlify

`netlify.toml` publishes the `frontend/` folder as-is (static HTML/JS, no
build step). Before deploying, point it at your deployed backend:

```
cp frontend/config.example.js frontend/config.js
# edit config.js: window.API_URL = "https://your-deployed-api/query"
```

`config.js` is gitignored so each deployment target can point at a
different backend URL without touching tracked files. If it's absent, the
frontend falls back to `http://localhost:8000/query` for local dev.

## Next steps (not yet built)

- Streaming answers (SSE) instead of waiting for the full response
- Multi-turn conversational memory (follow-up questions like "what about
  the income limit?" currently have no context from the prior turn)
- OCR confidence flagging for numeric claims (see Known Limitations)
- A live deployed demo link
