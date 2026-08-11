from extract import looks_garbled


def test_real_devanagari_text_is_not_garbled():
    text = (
        "राजस्थान सरकार सामाजिक न्याय एवं अधिकारिता विभाग वृद्धावस्था पेंशन नियम "
        "55 वर्ष या इससे अधिक आयु की महिला तथा 58 वर्ष या इससे अधिक आयु का पुरूष"
    )
    assert looks_garbled(text) is False


def test_real_english_text_is_not_garbled():
    text = (
        "The Government of Rajasthan hereby notifies the following rules for the "
        "welfare of senior citizens under the state social security scheme."
    )
    assert looks_garbled(text) is False


def test_legacy_font_garbage_is_detected():
    # Representative of pypdf decoding a Kruti Dev/DevLys-encoded PDF: mostly
    # Latin-lookalike symbol soup, no real Devanagari, no English stopwords.
    text = (
        ".Tfud Enft, fui rftifud T{|q ft-6H i qe*enft-a rq / cng6 / 3TM 3rffi, "
        "\\d r4.ifuo q.n Forq d 5c t T6rd{,/sc {6jd{/q,{rcfr/sc q.{rqfr/sqa"
    )
    assert looks_garbled(text) is True


def test_short_text_is_never_garbled():
    # Below the OCR-fallback threshold; handled separately by the empty-text path.
    assert looks_garbled("short") is False


def test_empty_text_is_never_garbled():
    assert looks_garbled("") is False
