"""Hybrid RAG tests: chunking, BM25 keyword search and Reciprocal Rank Fusion."""
from backend.agents import _clean_json
from backend.rag import DocumentIndex, SimpleRAG, chunk_text, words_of

CHUNKS = [
    "Built a real-time pipeline with Kafka and PySpark",
    "Developed a FastAPI backend with PostgreSQL",
    "Teaching assistant for operating systems labs",
    "Trained a LightGBM model with scikit-learn",
]


def test_chunk_text_keeps_text_and_cleans_spaces():
    chunks = chunk_text("Line one\n\n   Line   two\n\nLine three")
    joined = " ".join(chunks)
    assert "Line two" in joined
    assert "  " not in joined


def test_words_of_keeps_tech_names():
    words = words_of("Skilled in C++, C# and Node.js")
    assert "c++" in words and "c#" in words and "node.js" in words


def test_keyword_search_finds_exact_skill():
    index = DocumentIndex(CHUNKS)
    assert index.search_by_words("kafka", k=2) == [0]


def test_keyword_search_ignores_unrelated_query():
    index = DocumentIndex(CHUNKS)
    assert index.search_by_words("kubernetes", k=2) == []


def test_hybrid_search_returns_k_ranked_results():
    index = DocumentIndex(CHUNKS)
    results = index.search("FastAPI backend", k=2, mode="hybrid")
    assert len(results) == 2
    assert results[0]["text"] == CHUNKS[1]
    assert results[0]["score"] >= results[1]["score"]


def test_sessions_are_kept_separate():
    rag = SimpleRAG()
    rag.sessions["a"] = {"resume": DocumentIndex(CHUNKS), "jd": DocumentIndex(CHUNKS)}
    assert rag.search("a", "resume", "kafka")
    assert rag.search("b", "resume", "kafka") == []
    rag.remove("a")
    assert rag.search("a", "resume", "kafka") == []


def test_clean_json_strips_markdown_fences():
    raw = 'Here you go:\n```json\n{"score": 8, "action": "continue"}\n```'
    assert _clean_json(raw) == '{"score": 8, "action": "continue"}'
