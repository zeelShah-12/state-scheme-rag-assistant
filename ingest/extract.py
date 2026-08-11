"""
Extract text from official scheme PDFs, page by page, with citation metadata.

Primary path: native text extraction via pypdf (fast, exact source text).
Fallback: OCR via pytesseract + pdf2image for pages with little/no extractable
text (scanned PDFs). OCR requires Tesseract and Poppler to be installed on
the system; if they're missing, the page is flagged as OCR_UNAVAILABLE
instead of failing the whole run.
"""

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
GUJARATI_RE = re.compile(r"[઀-૿]")
ENGLISH_STOPWORDS = {
    "the", "and", "of", "for", "to", "is", "in", "shall", "scheme", "yojana",
    "government", "state", "rajasthan", "department", "rules", "shri", "under",
    "with", "will", "act", "section", "office", "district",
}

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
SOURCES_FILE = ROOT / "data" / "sources.json"
OUTPUT_FILE = ROOT / "data" / "extracted.json"
TESSDATA_DIR = ROOT / "tessdata"

# These default paths match this project's original dev machine. Override via
# env vars (e.g. in .env) on any other machine instead of editing this file.
TESSERACT_EXE = os.environ.get(
    "TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
POPPLER_BIN = os.environ.get(
    "POPPLER_BIN",
    r"C:\Users\admin\AppData\Local\Microsoft\WinGet\Packages"
    r"\oschwartz10612.Poppler_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\poppler-25.07.0\Library\bin",
)

MIN_CHARS_FOR_NATIVE_TEXT = 20  # below this, treat page as scanned/empty

# Marathi is written in the same Devanagari script as Hindi, so "hin" OCR
# covers it reasonably. Gujarati uses its own script and needs its own
# trained data (tessdata/guj.traineddata).
STATE_OCR_LANG = {
    "Rajasthan": "hin+eng",
    "Madhya Pradesh": "hin+eng",
    "Maharashtra": "hin+eng",
    "Gujarat": "guj+eng",
}
DEFAULT_OCR_LANG = "hin+eng"


def looks_garbled(text: str) -> bool:
    """Detect text extracted through a legacy non-Unicode Hindi font's private
    encoding (e.g. Kruti Dev / DevLys), which pypdf decodes into meaningless
    Latin-lookalike character soup instead of real Devanagari or English."""
    if len(text) < MIN_CHARS_FOR_NATIVE_TEXT:
        return False
    indic_ratio = (len(DEVANAGARI_RE.findall(text)) + len(GUJARATI_RE.findall(text))) / len(text)
    if indic_ratio > 0.03:
        return False
    words = set(re.findall(r"[A-Za-z]+", text.lower()))
    if len(words & ENGLISH_STOPWORDS) >= 3:
        return False
    return True

os.environ.setdefault("TESSDATA_PREFIX", str(TESSDATA_DIR))


def try_ocr(pdf_path: Path, page_number: int, ocr_lang: str) -> str | None:
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        return None

    if Path(TESSERACT_EXE).exists():
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

    try:
        poppler_path = POPPLER_BIN if Path(POPPLER_BIN).exists() else None
        images = convert_from_path(
            str(pdf_path),
            first_page=page_number,
            last_page=page_number,
            poppler_path=poppler_path,
        )
        if not images:
            return None
        return pytesseract.image_to_string(images[0], lang=ocr_lang)
    except Exception as e:
        print(f"  OCR failed for {pdf_path.name} page {page_number}: {e}", file=sys.stderr)
        return None


def extract_pdf(pdf_path: Path, ocr_lang: str) -> list[dict]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        method = "native"
        if len(text) < MIN_CHARS_FOR_NATIVE_TEXT or looks_garbled(text):
            needs_ocr_reason = "empty" if len(text) < MIN_CHARS_FOR_NATIVE_TEXT else "garbled"
            ocr_text = try_ocr(pdf_path, i, ocr_lang)
            if ocr_text and len(ocr_text.strip()) >= MIN_CHARS_FOR_NATIVE_TEXT:
                text = ocr_text.strip()
                method = "ocr"
            elif ocr_text is None:
                method = "ocr_unavailable"
            else:
                method = needs_ocr_reason
        pages.append({"page": i, "text": text, "extraction_method": method})
    return pages


def main():
    sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    results = []

    for scheme in sources["schemes"]:
        ocr_lang = STATE_OCR_LANG.get(scheme.get("state"), DEFAULT_OCR_LANG)
        # A scheme's PDFs usually all come from the same page, so one
        # `source_url` for all of them (`pdf_files`) is enough. A scheme
        # whose documents come from different official pages (e.g. a base
        # rules PDF plus separately-hosted amendment orders) instead lists
        # `documents`: [{file, source_url}, ...] so each chunk cites the
        # page it actually came from.
        documents = scheme.get("documents") or [
            {"file": f, "source_url": scheme["source_url"]} for f in scheme["pdf_files"]
        ]
        for doc in documents:
            pdf_name = doc["file"]
            pdf_path = PDF_DIR / pdf_name
            if not pdf_path.exists():
                print(f"MISSING PDF: {pdf_path}", file=sys.stderr)
                continue
            print(f"Extracting {pdf_name} ({scheme['name_en']}) [{ocr_lang}] ...")
            pages = extract_pdf(pdf_path, ocr_lang)
            results.append(
                {
                    "scheme_id": scheme["id"],
                    "state": scheme["state"],
                    "name_en": scheme["name_en"],
                    "name_local": scheme["name_local"],
                    "category": scheme["category"],
                    "pdf_file": pdf_name,
                    "source_url": doc["source_url"],
                    "pages": pages,
                }
            )
            n_native = sum(1 for p in pages if p["extraction_method"] == "native")
            n_ocr = sum(1 for p in pages if p["extraction_method"] == "ocr")
            n_unavailable = sum(1 for p in pages if p["extraction_method"] == "ocr_unavailable")
            n_empty = sum(1 for p in pages if p["extraction_method"] == "empty")
            print(
                f"  {len(pages)} pages: {n_native} native, {n_ocr} ocr, "
                f"{n_unavailable} needs-ocr-tools, {n_empty} empty"
            )

    OUTPUT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
