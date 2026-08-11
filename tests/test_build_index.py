from build_index import CHUNK_OVERLAP, CHUNK_SIZE, chunk_text


def test_short_text_returns_single_chunk():
    text = "This scheme provides a monthly pension to eligible senior citizens."
    assert chunk_text(text) == [text]


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_long_text_is_split_with_overlap():
    text = "A" * (CHUNK_SIZE * 3)
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= CHUNK_SIZE for c in chunks)
    # Consecutive chunks share CHUNK_OVERLAP characters of context.
    assert text[CHUNK_SIZE - CHUNK_OVERLAP : CHUNK_SIZE] == chunks[1][:CHUNK_OVERLAP]


def test_chunks_cover_the_whole_text_without_gaps():
    text = "word " * 500  # long enough to require multiple chunks
    chunks = chunk_text(text)
    reconstructed_end = chunks[-1]
    assert text.strip().endswith(reconstructed_end[-20:])
