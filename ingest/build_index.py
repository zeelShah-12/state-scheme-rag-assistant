"""
Chunk extracted page text and embed it into a local Chroma vector DB.

Chunks never cross page boundaries, so every chunk can be traced back to an
exact page number in an exact source PDF -- this is what makes citation-first
answers possible downstream.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_FILE = ROOT / "data" / "extracted.json"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "govt_schemes"

# Multilingual model: supports Hindi + English in the same embedding space.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 800  # chars
CHUNK_OVERLAP = 150  # chars


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def main():
    documents = json.loads(EXTRACTED_FILE.read_text(encoding="utf-8"))

    print(f"Loading embedding model: {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_texts, all_embed_texts, all_ids, all_metadatas = [], [], [], []
    chunk_counter = 0

    for scheme in documents:
        scheme_prefix = (
            f"State: {scheme['state']} | Scheme: {scheme['name_local']} / {scheme['name_en']}\n"
        )
        for page in scheme["pages"]:
            if not page["text"].strip():
                continue
            for chunk in chunk_text(page["text"]):
                chunk_counter += 1
                chunk_id = f"{scheme['scheme_id']}_p{page['page']}_c{chunk_counter}"
                all_ids.append(chunk_id)
                all_texts.append(chunk)
                all_embed_texts.append(scheme_prefix + chunk)
                all_metadatas.append(
                    {
                        "scheme_id": scheme["scheme_id"],
                        "state": scheme["state"],
                        "name_en": scheme["name_en"],
                        "name_local": scheme["name_local"],
                        "category": scheme["category"],
                        "pdf_file": scheme["pdf_file"],
                        "source_url": scheme["source_url"],
                        "page": page["page"],
                        "extraction_method": page["extraction_method"],
                    }
                )

    print(f"Embedding {len(all_texts)} chunks ...")
    embeddings = model.encode(all_embed_texts, show_progress_bar=True, batch_size=32).tolist()

    collection.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_texts,
        metadatas=all_metadatas,
    )

    print(f"Indexed {len(all_texts)} chunks from {len(documents)} schemes into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
