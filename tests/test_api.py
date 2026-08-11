from main import SCHEME_ID_TO_STATE, detect_scheme_ids, detect_states, narrow_scheme_ids_by_state


def test_detects_scheme_named_in_english():
    ids = detect_scheme_ids("What benefits does the Palanhar Yojana provide?")
    assert "palanhar" in ids


def test_detects_scheme_named_in_hindi():
    ids = detect_scheme_ids("मुख्यमंत्री राजश्री योजना के तहत कितनी राशि मिलती है?")
    assert "rajshri" in ids


def test_no_match_for_generic_question():
    ids = detect_scheme_ids("What is the capital of France?")
    assert ids == []


def test_generic_scheme_words_alone_do_not_match_everything():
    # "Yojana"/"Mukhyamantri" appear in most scheme names and are stripped as
    # stopwords, so a question using only those words should match nothing.
    ids = detect_scheme_ids("मुख्यमंत्री योजना के बारे में बताएं")
    assert ids == []


def test_detects_gujarat_scheme_by_name():
    ids = detect_scheme_ids("What is Vahli Dikri Yojana?")
    assert "vahli_dikri_yojana" in ids
    # A Rajasthan-only scheme name must not also match.
    assert "rajshri" not in ids


def test_detects_state_from_english_name():
    assert detect_states("What pension schemes does Gujarat offer?") == ["Gujarat"]


def test_detects_state_from_hindi_name():
    assert detect_states("मध्य प्रदेश में वृद्धावस्था पेंशन योजना क्या है?") == ["Madhya Pradesh"]


def test_no_state_detected_for_generic_question():
    assert detect_states("What is the capital of France?") == []


def test_narrows_to_matched_state_when_category_spans_states():
    # "pension" matches Rajasthan's and both of MP's pension-named schemes;
    # naming MP explicitly should drop the Rajasthan match but keep every
    # matched MP scheme rather than arbitrarily picking just one.
    ids = detect_scheme_ids("मध्य प्रदेश में वृद्धावस्था पेंशन योजना के बारे में बताएं")
    assert "old_age_pension" in ids and "social_security_pension_mp" in ids  # sanity: both matched
    narrowed = narrow_scheme_ids_by_state(ids, ["Madhya Pradesh"])
    assert "old_age_pension" not in narrowed
    assert "social_security_pension_mp" in narrowed
    assert all(SCHEME_ID_TO_STATE.get(sid) == "Madhya Pradesh" for sid in narrowed)


def test_narrow_falls_back_when_no_scheme_in_named_state():
    # If none of the matched schemes belong to the named state, keep the
    # original list rather than filtering everything out.
    result = narrow_scheme_ids_by_state(["rajshri"], ["Gujarat"])
    assert result == ["rajshri"]


def test_narrow_is_noop_without_a_state():
    assert narrow_scheme_ids_by_state(["rajshri"], []) == ["rajshri"]
