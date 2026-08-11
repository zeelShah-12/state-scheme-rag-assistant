"""
FastAPI backend for the State Government Scheme RAG Assistant (Rajasthan,
Gujarat, Madhya Pradesh).

/query retrieves the most relevant chunks from the local Chroma vector DB and
asks the Groq LLM to answer using ONLY those chunks, always citing the exact
source sentence, page number, and PDF/source URL it came from.
"""

import json
import logging
import os
import re
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types as genai_types
from groq import GroqError
from groq import Groq
from pydantic import BaseModel, field_validator
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CHROMA_DIR = ROOT / "data" / "chroma"
SOURCES_FILE = ROOT / "data" / "sources.json"
COLLECTION_NAME = "govt_schemes"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K = int(os.environ.get("TOP_K", "5"))
BM25_TOP_K = int(os.environ.get("BM25_TOP_K", "5"))
# Chroma's default distance (squared L2 on these embeddings) separates
# cleanly: on-topic questions land ~12-14, off-topic ones ~39-42. Without a
# cutoff, vector search always forces back its "nearest" K chunks even for
# a question about baking a cake, which is a real hallucination-citation
# risk for a citation-first assistant -- so this rejects the weak matches
# instead of citing them like they're relevant.
MAX_VECTOR_DISTANCE = float(os.environ.get("MAX_VECTOR_DISTANCE", "25"))
# A single coincidental real-word match (e.g. "capital" in "capital of
# France" landing on a startup policy PDF that talks about venture capital)
# still scores positive after stopword removal -- genuine topical matches
# score noticeably higher (~15-22 in spot checks) than a one-word financial-
# jargon coincidence (~6-10), so this floor is the same false-citation guard
# as MAX_VECTOR_DISTANCE, tuned for BM25's score scale instead.
BM25_MIN_SCORE = float(os.environ.get("BM25_MIN_SCORE", "11"))
MAX_QUESTION_LENGTH = 500
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15MB -- generous for a short spoken question clip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("rag_api")

# Words a question might use to name a state -- kept separate from scheme
# keywords below (a state name should narrow retrieval to that state, not be
# treated as part of any one scheme's distinguishing name).
STATE_ALIASES = {
    "Rajasthan": {"rajasthan", "राजस्थान"},
    "Gujarat": {"gujarat", "gujrat", "ગુજરાત"},
    "Madhya Pradesh": {"madhya", "pradesh", "mp", "मध्यप्रदेश", "मध्य", "प्रदेश"},
    "Maharashtra": {"maharashtra", "महाराष्ट्र"},
}

# Generic words that appear across most scheme names and don't help
# distinguish one scheme's name from another.
NAME_STOPWORDS = {
    "mukhyamantri", "yojana", "scheme", "the", "of", "and",
    "for", "state", "government", "department", "rules", "rajya",
    "मुख्यमंत्री", "योजना", "सरकार", "विभाग", "एवं", "व", "नियम",
}
for _aliases in STATE_ALIASES.values():
    NAME_STOPWORDS |= _aliases


def load_scheme_keywords() -> list[tuple[str, str, set[str]]]:
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    result = []
    for scheme in sources["schemes"]:
        words = set(re.findall(r"[A-Za-z]+", scheme["name_en"].lower()))
        words |= set(scheme["name_local"].split())
        words -= NAME_STOPWORDS
        result.append((scheme["id"], scheme["state"], words))
    return result


def load_scheme_pdf_files() -> dict[str, list[str]]:
    """A scheme whose documents come from separately-scanned PDFs (e.g. a
    base rules PDF plus later amendment orders) can have OCR errors in one
    document that a second, independent document doesn't share. Retrieval
    that only pulls the single closest-matching chunk can end up citing just
    the document with the error. Knowing every PDF a scheme has lets /query
    make sure at least one chunk from each is considered together, so a
    numeric disagreement between documents is visible rather than silently
    decided by whichever one embeds closest to the question."""
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    result = {}
    for scheme in sources["schemes"]:
        docs = scheme.get("documents") or [{"file": f} for f in scheme["pdf_files"]]
        result[scheme["id"]] = [d["file"] for d in docs]
    return result


SCHEME_KEYWORDS = load_scheme_keywords()
SCHEME_ID_TO_STATE = {scheme_id: state for scheme_id, state, _words in SCHEME_KEYWORDS}
SCHEME_ID_TO_PDF_FILES = load_scheme_pdf_files()


def detect_states(question: str) -> list[str]:
    q_words = set(re.findall(r"[A-Za-z]+", question.lower()))
    q_words |= set(question.split())
    return [state for state, aliases in STATE_ALIASES.items() if aliases & q_words]


def detect_scheme_ids(question: str) -> list[str]:
    q_words = set(re.findall(r"[A-Za-z]+", question.lower()))
    q_words |= set(question.split())
    matched = [
        scheme_id for scheme_id, _state, words in SCHEME_KEYWORDS if words and words & q_words
    ]
    return matched


def narrow_scheme_ids_by_state(scheme_ids: list[str], states: list[str]) -> list[str]:
    """A category word shared across states (e.g. "pension") can match a
    same-category scheme in the wrong state too. When a state is also named,
    prefer just the matched scheme(s) actually in it -- falling back to the
    unnarrowed list if none of the matched schemes belong to that state."""
    if not scheme_ids or not states:
        return scheme_ids
    narrowed = [sid for sid in scheme_ids if SCHEME_ID_TO_STATE.get(sid) in states]
    return narrowed or scheme_ids

app = FastAPI(title="State Government Scheme RAG Assistant")

# Comma-separated list of allowed origins, e.g. "https://my-app.netlify.app".
# Defaults to "*" for local development; lock this down via .env in production.
_allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = (
    ["*"] if _allowed_origins_env == "*" else [o.strip() for o in _allowed_origins_env.split(",")]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

_embed_model: SentenceTransformer | None = None
_collection = None
_groq_client: Groq | None = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def get_collection():
    global _collection
    if _collection is None:
        if not CHROMA_DIR.exists():
            raise HTTPException(
                status_code=503,
                detail="Vector index not found. Run ingest/build_index.py first.",
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


_bm25_index = None  # (BM25Okapi, ids, documents, metadatas), built lazily from the collection


# Common function words BM25 should ignore -- without this, "What is the
# capital of France?" scores a positive BM25 match against any English-
# language policy PDF purely on "the"/"is"/"of" overlap, which is exactly
# the false-relevance BM25 is supposed to avoid (unlike TF-IDF-naive
# matching, real BM25 usage always strips stopwords before scoring).
BM25_STOPWORDS = {
    "the", "is", "of", "a", "an", "and", "or", "to", "in", "for", "on", "at",
    "by", "with", "what", "how", "does", "do", "did", "are", "was", "were",
    "this", "that", "it", "as", "be", "can", "i", "you",
    "है", "का", "की", "के", "में", "से", "को", "और", "है?", "क्या", "हैं",
    "છે", "ના", "ની", "ને", "માં", "થી", "અને", "શું",
}


TOKEN_RE = re.compile(r"[^\s.,;:!?\"'()\[\]{}।॥\-]+")


def tokenize(text: str) -> list[str]:
    # NOT \w+: Python's Unicode \w excludes combining marks (category Mn),
    # which is exactly what Devanagari/Gujarati vowel signs (matras) are --
    # "पालनहार" would silently fragment into "प", "ल्नह", "र" and similar
    # garbage instead of staying one token, wrecking BM25 for every Hindi/
    # Marathi/Gujarati query. Matching "not whitespace, not punctuation"
    # instead keeps a word's matras attached to their consonant.
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in BM25_STOPWORDS]


def get_bm25_index():
    """Vector search alone misses exact terms buried in badly-OCR'd text --
    the embedding model doesn't reliably rank a chunk higher just because it
    contains the literal number or word being asked about. BM25 is a plain
    keyword/term-frequency ranker, so it complements the embedding search: it
    finds the chunk that literally says "500 रुपये प्रतिमाह" even when OCR
    noise elsewhere in that chunk confuses the embedding."""
    global _bm25_index
    if _bm25_index is None:
        collection = get_collection()
        data = collection.get(include=["documents", "metadatas"])
        documents = data["documents"]
        tokenized = [tokenize(d) for d in documents]
        bm25 = BM25Okapi(tokenized)
        _bm25_index = (bm25, data["ids"], documents, data["metadatas"])
    return _bm25_index


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured.")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


_gemini_client: genai.Client | None = None


def get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


class QueryRequest(BaseModel):
    question: str
    language: str | None = None  # "en", "hi", or None for auto

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        if len(stripped) > MAX_QUESTION_LENGTH:
            raise ValueError(f"question must be at most {MAX_QUESTION_LENGTH} characters")
        return stripped


class Citation(BaseModel):
    scheme_id: str
    state: str
    name_en: str
    name_local: str
    pdf_file: str
    source_url: str
    page: int
    quote: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


class RetrieveResponse(BaseModel):
    citations: list[Citation]
    matched_scheme_ids: list[str]
    matched_states: list[str]


LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati", "mr": "Marathi", "ta": "Tamil"}


def build_system_prompt(language: str | None) -> str:
    if language in LANGUAGE_NAMES:
        lang_name = LANGUAGE_NAMES[language]
        language_rule = (
            f"1. MANDATORY LANGUAGE OVERRIDE: Write your entire answer in {lang_name}, "
            f"and ONLY {lang_name} -- no exceptions. This applies even if the question "
            "itself is written in a different language. Never switch languages partway "
            "through the answer."
        )
    else:
        language_rule = (
            "1. Answer in the same language as the question (Hindi question -> Hindi "
            "answer, English question -> English answer). If mixed, prefer the dominant "
            "language."
        )
    return f"""You are a citation-first assistant for Indian state government welfare \
schemes (currently covering Rajasthan, Gujarat, and Madhya Pradesh). You \
answer ONLY using the provided source excerpts — never from prior knowledge, never \
guessing, never paraphrasing beyond what is needed for clarity. Each excerpt is \
labeled with the state it belongs to -- if a question doesn't specify a state and \
excerpts from multiple states are provided, make clear in your answer which state \
each fact applies to, since the same category of scheme (e.g. old-age pension) has \
different rules in each state.

Rules:
{language_rule}
2. Every claim in your answer must be directly supported by one of the excerpts.
3. If the excerpts don't contain enough information to answer, say so plainly \
(still in the required language above), and advise the person to contact their \
state government's scheme helpline or local government office for accurate, \
up-to-date details -- instead of guessing.
4. Keep the answer concise and directly address the question.
5. Do not invent scheme names, amounts, eligibility criteria, or deadlines that \
are not present in the excerpts.
6. Write like you're talking to a regular person, not drafting a government \
circular: plain everyday words, short sentences, no legal or bureaucratic \
phrasing, no stiff filler like "I apologize" or "based on the provided \
excerpts". Just answer the question directly and warmly, the way a helpful \
neighbor who happens to know the rules would.
7. Never write "Excerpt 1", "Excerpt 2", etc. in your answer -- those labels \
are only for you to tell sources apart internally. The person reading your \
answer sees the actual sources separately, so just state the facts (naming \
the state/scheme where relevant) without citing excerpt numbers.
8. If two excerpts give a different number for the same thing (amount, age \
limit, deadline, etc.), do NOT silently pick one and state it as fact -- \
that's a real risk for someone relying on this for money or a deadline. \
Say both numbers, note that the rules may have been revised over time, and \
advise confirming the current figure with the local scheme office before \
relying on it.
"""


def build_user_prompt(question: str, chunks: list[dict], language: str | None) -> str:
    excerpt_blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        excerpt_blocks.append(
            f"[Excerpt {i}] State: {meta['state']} | Scheme: {meta['name_en']} / "
            f"{meta['name_local']} (page {meta['page']} of {meta['pdf_file']})\n{c['document']}"
        )
    excerpts_text = "\n\n".join(excerpt_blocks)
    instruction = "Answer the question using only the excerpts above."
    if language in LANGUAGE_NAMES:
        instruction += (
            f" Write your answer in {LANGUAGE_NAMES[language]} only, regardless of the "
            "language the question below is written in."
        )
    return f"Question: {question}\n\nSource excerpts:\n\n{excerpts_text}\n\n{instruction}"


class SchemeInfo(BaseModel):
    id: str
    state: str
    name_en: str
    name_local: str
    category: str
    source_url: str


class TranscribeResponse(BaseModel):
    transcript: str
    language: str


def build_transcribe_prompt(language: str | None) -> str:
    hint = (
        f" The speaker has selected {LANGUAGE_NAMES[language]} as their conversation "
        f"language, so expect the speech to be in {LANGUAGE_NAMES[language]} -- but "
        "transcribe whatever is actually said, even if it turns out to be a different "
        "language."
        if language in LANGUAGE_NAMES
        else ""
    )
    return f"""Transcribe the spoken question in this audio exactly as spoken, in its \
native script (Devanagari for Hindi/Marathi, Gujarati script for Gujarati, Tamil script \
for Tamil, Latin script for English). Do not translate it.{hint} Then identify which one \
of these language codes it is: en (English), hi (Hindi), gu (Gujarati), mr (Marathi), ta \
(Tamil) -- pick whichever is the closest match even if unsure.

Respond with strict JSON only, no markdown fences, in exactly this shape:
{{"transcript": "...", "language": "en"}}"""


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...), language: str | None = Form(None)):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=400, detail="Audio file is too large.")

    client = get_gemini_client()
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                genai_types.Part.from_bytes(
                    data=audio_bytes, mime_type=audio.content_type or "audio/webm"
                ),
                build_transcribe_prompt(language),
            ],
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
        )
    except Exception:
        logger.exception("transcribe: Gemini API call failed")
        raise HTTPException(
            status_code=502,
            detail="The transcription service is temporarily unavailable. Please try again shortly.",
        )

    try:
        data = json.loads(response.text)
        transcript = data["transcript"].strip()
        language = data.get("language")
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        logger.exception("transcribe: unexpected Gemini response text=%r", getattr(response, "text", None))
        raise HTTPException(status_code=502, detail="Could not parse the transcription result.")

    if not transcript:
        raise HTTPException(status_code=422, detail="No speech was detected in the audio.")
    if language not in LANGUAGE_NAMES:
        language = "en"

    logger.info("transcribe: ok language=%s chars=%d", language, len(transcript))
    return TranscribeResponse(transcript=transcript, language=language)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/schemes", response_model=list[SchemeInfo])
def list_schemes():
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    return [
        SchemeInfo(
            id=s["id"],
            state=s["state"],
            name_en=s["name_en"],
            name_local=s["name_local"],
            category=s["category"],
            source_url=s["source_url"],
        )
        for s in sources["schemes"]
    ]


def retrieve_chunks(question: str) -> tuple[list[dict], list[str], list[str]]:
    """Retrieval only -- no LLM call. Split out from /query so retrieval
    quality can be measured (eval harness) or debugged independent of the
    answer-generation provider's availability/rate limits."""
    collection = get_collection()
    model = get_embed_model()
    query_embedding = model.encode([question]).tolist()

    matched_scheme_ids = detect_scheme_ids(question)
    matched_states = detect_states(question)
    matched_scheme_ids = narrow_scheme_ids_by_state(matched_scheme_ids, matched_states)

    query_kwargs = {"query_embeddings": query_embedding, "n_results": TOP_K}
    if matched_scheme_ids:
        # A named scheme is the most precise signal -- filter to it directly.
        query_kwargs["where"] = {"scheme_id": {"$in": matched_scheme_ids}}
    elif matched_states:
        # No specific scheme named, but a state was -- narrow to that state's
        # documents so e.g. "Gujarat pension scheme" doesn't pull in Rajasthan's.
        query_kwargs["where"] = {"state": {"$in": matched_states}}

    results = collection.query(**query_kwargs)

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    if not matched_scheme_ids and not matched_states:
        # No scheme/state was identified by keyword, so this is a fully
        # open-vocabulary semantic search over the whole corpus -- the case
        # where a distance cutoff matters. When a scheme/state IS already
        # confirmed via keyword match, keep every chunk regardless of
        # distance instead: that's what makes badly-OCR'd-but-genuinely-
        # relevant chunks (see Palanhar) still get through.
        kept = [
            (d, m) for d, m, dist in zip(documents, metadatas, distances)
            if dist <= MAX_VECTOR_DISTANCE
        ]
        documents = [d for d, _m in kept]
        metadatas = [m for _d, m in kept]

    seen_chunks = {(m["pdf_file"], m["page"], d) for d, m in zip(documents, metadatas)}

    # Hybrid search: blend in keyword (BM25) matches alongside the vector
    # search above. Respects the same scheme/state narrowing so results stay
    # scoped the same way, then merges in whatever the embedding search
    # missed.
    bm25, _bm25_ids, bm25_docs, bm25_metas = get_bm25_index()
    bm25_scores = bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
    # Same reasoning as the vector distance cutoff above: only enforce the
    # "is this actually relevant" floor for open-vocabulary search. Once a
    # scheme/state is confirmed via keyword match, take any positive-score
    # chunk from it -- weak BM25 score there just means unusual phrasing,
    # not irrelevance.
    min_score = BM25_MIN_SCORE if not matched_scheme_ids and not matched_states else 0
    added = 0
    for idx in ranked:
        if added >= BM25_TOP_K or bm25_scores[idx] <= min_score:
            break
        meta = bm25_metas[idx]
        if matched_scheme_ids and meta["scheme_id"] not in matched_scheme_ids:
            continue
        if not matched_scheme_ids and matched_states and meta["state"] not in matched_states:
            continue
        doc = bm25_docs[idx]
        key = (meta["pdf_file"], meta["page"], doc)
        if key in seen_chunks:
            continue
        documents.append(doc)
        metadatas.append(meta)
        seen_chunks.add(key)
        added += 1

    # A named scheme with more than one source PDF (e.g. a base rules PDF
    # plus separately-scanned amendment orders) can have OCR errors in one
    # document that another document of the same scheme doesn't share.
    # Similarity search alone can end up citing only the document with the
    # error. Make sure at least one chunk from every one of that scheme's
    # PDFs is considered, so a numeric disagreement between documents is
    # visible to the model instead of silently decided by embedding distance.
    for scheme_id in matched_scheme_ids:
        pdf_files = SCHEME_ID_TO_PDF_FILES.get(scheme_id, [])
        if len(pdf_files) <= 1:
            continue
        covered = {m["pdf_file"] for m in metadatas if m["scheme_id"] == scheme_id}
        for pdf_file in pdf_files:
            if pdf_file in covered:
                continue
            extra = collection.query(
                query_embeddings=query_embedding,
                n_results=2,
                where={"$and": [{"scheme_id": scheme_id}, {"pdf_file": pdf_file}]},
            )
            for doc, meta in zip(extra["documents"][0], extra["metadatas"][0]):
                documents.append(doc)
                metadatas.append(meta)

    chunks = [{"document": d, "metadata": m} for d, m in zip(documents, metadatas)]
    return chunks, matched_scheme_ids, matched_states


NO_RESULT_MESSAGES = {
    "hi": "उपलब्ध योजना दस्तावेज़ों में इस प्रश्न से संबंधित कोई जानकारी नहीं मिली। "
    "कृपया सटीक जानकारी के लिए अपने राज्य सरकार की योजना हेल्पलाइन या स्थानीय सरकारी "
    "कार्यालय से संपर्क करें।",
    "gu": "ઉપલબ્ધ યોજના દસ્તાવેજોમાં આ પ્રશ્નને લગતી કોઈ માહિતી મળી નથી. કૃપા કરી "
    "સચોટ માહિતી માટે તમારી રાજ્ય સરકારની યોજના હેલ્પલાઇન અથવા સ્થાનિક સરકારી "
    "કચેરીનો સંપર્ક કરો.",
    "mr": "उपलब्ध योजना कागदपत्रांमध्ये या प्रश्नाशी संबंधित माहिती आढळली नाही. कृपया "
    "अचूक माहितीसाठी तुमच्या राज्य सरकारच्या योजना हेल्पलाइनशी किंवा स्थानिक सरकारी "
    "कार्यालयाशी संपर्क साधा.",
    "ta": "கிடைக்கும் திட்ட ஆவணங்களில் இந்த கேள்விக்கான தகவல் எதுவும் கிடைக்கவில்லை. "
    "துல்லியமான தகவலுக்கு உங்கள் மாநில அரசின் திட்ட உதவி மையத்தை அல்லது உள்ளூர் "
    "அரசு அலுவலகத்தை தொடர்பு கொள்ளவும்.",
}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    start = time.monotonic()
    question = req.question  # already stripped/length-checked by the validator

    chunks, matched_scheme_ids, matched_states = retrieve_chunks(question)

    if not chunks:
        logger.info(
            "query: no_chunks question=%r matched_schemes=%s matched_states=%s elapsed_ms=%d",
            question, matched_scheme_ids, matched_states, int((time.monotonic() - start) * 1000),
        )
        no_result_message = NO_RESULT_MESSAGES.get(
            req.language,
            "No relevant information was found in the available scheme documents. Please "
            "contact your state government's scheme helpline or local government office "
            "for accurate details.",
        )
        return QueryResponse(answer=no_result_message, citations=[])

    client = get_groq_client()
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": build_system_prompt(req.language)},
                {"role": "user", "content": build_user_prompt(question, chunks, req.language)},
            ],
            temperature=0.1,
        )
    except GroqError:
        logger.exception("query: Groq API call failed question=%r", question)
        raise HTTPException(
            status_code=502,
            detail="The language model is temporarily unavailable. Please try again shortly.",
        )
    answer = completion.choices[0].message.content

    citations = [
        Citation(
            scheme_id=c["metadata"]["scheme_id"],
            state=c["metadata"]["state"],
            name_en=c["metadata"]["name_en"],
            name_local=c["metadata"]["name_local"],
            pdf_file=c["metadata"]["pdf_file"],
            source_url=c["metadata"]["source_url"],
            page=c["metadata"]["page"],
            quote=c["document"],
        )
        for c in chunks
    ]

    logger.info(
        "query: ok question=%r matched_schemes=%s matched_states=%s chunks=%d elapsed_ms=%d",
        question, matched_scheme_ids, matched_states, len(chunks),
        int((time.monotonic() - start) * 1000),
    )
    return QueryResponse(answer=answer, citations=citations)


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: QueryRequest):
    """Retrieval only, no LLM call -- for the eval harness and for debugging
    retrieval quality independent of the answer-generation provider's
    availability, rate limits, or cost."""
    chunks, matched_scheme_ids, matched_states = retrieve_chunks(req.question)
    citations = [
        Citation(
            scheme_id=c["metadata"]["scheme_id"],
            state=c["metadata"]["state"],
            name_en=c["metadata"]["name_en"],
            name_local=c["metadata"]["name_local"],
            pdf_file=c["metadata"]["pdf_file"],
            source_url=c["metadata"]["source_url"],
            page=c["metadata"]["page"],
            quote=c["document"],
        )
        for c in chunks
    ]
    return RetrieveResponse(
        citations=citations, matched_scheme_ids=matched_scheme_ids, matched_states=matched_states
    )
