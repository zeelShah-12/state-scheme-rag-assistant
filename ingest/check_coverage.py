"""
Data-quality auditor: flags schemes whose ingested PDFs likely don't contain
the substantive information (amounts, eligibility, benefits) the assistant
would need to actually answer questions -- as opposed to a portal "how to
apply" walkthrough, which is what the Palanhar Yojana bug turned out to be
(9 pages of screenshots, zero rupee amounts, zero eligibility rules).

Heuristic: for each scheme, count how many "substance" keywords (amount,
eligibility, rupees, benefit, etc., in each of the ingested languages) show
up per page of extracted text. A scheme whose only source document has a low
hit rate is a candidate for the same fix Palanhar got -- find the actual
rules/notification PDF, not just the citizen application guide.

Run after ingest/extract.py: `python ingest/check_coverage.py`
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_FILE = ROOT / "data" / "extracted.json"

# Words that indicate a document actually states rules/benefits, not just
# "how to apply" UI instructions. One list per script/language mix already
# used in this corpus (Hindi/Marathi share Devanagari, Gujarati its own
# script, plus English for policy PDFs that are in English).
SUBSTANCE_KEYWORDS = [
    "रुपये", "रुपए", "रूपये", "प्रतिमाह", "राशि", "पात्रता", "अनुदान", "लाभ",  # Hindi/Marathi
    "રૂપિયા", "રકમ", "પાત્રતા", "સહાય", "લાભ",  # Gujarati
    "amount", "eligib", "benefit", "rupee", "rs.", "subsidy", "grant", "income",  # English
]
KEYWORD_RE = re.compile("|".join(re.escape(k) for k in SUBSTANCE_KEYWORDS), re.IGNORECASE)

MIN_HITS_PER_PAGE = 0.15  # below this, the doc is probably process-only, not rules


def main():
    documents = json.loads(EXTRACTED_FILE.read_text(encoding="utf-8"))

    by_scheme = {}
    for doc in documents:
        by_scheme.setdefault(doc["scheme_id"], []).append(doc)

    flagged = []
    for scheme_id, docs in sorted(by_scheme.items()):
        total_pages = sum(len(d["pages"]) for d in docs)
        total_hits = sum(
            len(KEYWORD_RE.findall(p["text"])) for d in docs for p in d["pages"]
        )
        hits_per_page = total_hits / total_pages if total_pages else 0
        name = docs[0]["name_en"]
        state = docs[0]["state"]
        pdfs = [d["pdf_file"] for d in docs]
        status = "OK" if hits_per_page >= MIN_HITS_PER_PAGE else "FLAGGED"
        if status == "FLAGGED":
            flagged.append((scheme_id, name, state, pdfs, hits_per_page))
        print(f"[{status:7}] {scheme_id:45} {hits_per_page:5.2f} hits/page  ({state}, {len(pdfs)} doc(s): {', '.join(pdfs)})")

    print()
    if flagged:
        print(f"{len(flagged)} of {len(by_scheme)} schemes flagged for low substance-keyword density:")
        for scheme_id, name, state, pdfs, rate in flagged:
            print(f"  - {scheme_id} ({name}, {state}): {rate:.2f} hits/page across {pdfs}")
        print(
            "\nA flag doesn't guarantee a bug (a short/simple scheme can legitimately "
            "score low) -- but it's exactly the signature the Palanhar Yojana bug had "
            "(5234 chars, 0 keyword hits) before its rules PDFs were added. Worth a look."
        )
    else:
        print(f"All {len(by_scheme)} schemes look OK -- no low-substance documents detected.")


if __name__ == "__main__":
    main()
