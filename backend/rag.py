"""RAG: read the resume and job description PDFs and search them.

How it works:
  1. Read the text from each PDF.
  2. Split the text into small chunks (keeps resume bullet points whole).
  3. Build two search indexes for every chunk:
       - FAISS : search by MEANING  (embeddings from MiniLM)
       - BM25  : search by EXACT WORDS (good for skill names like "dbt", "Kafka")
  4. When searching, run both and merge the two rankings (hybrid search).

Every interview session gets its OWN indexes, so two users never see each other's documents.
"""
import re

import faiss
import fitz
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer

from backend import config

# ----------------------------------------------------------------------
# Embedding model (loaded once, the first time it is needed)
# ----------------------------------------------------------------------
_model = None


def embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def embed(texts):
    """Turn a list of texts into vectors (one row of numbers per text)."""
    vectors = embedding_model().encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


# ----------------------------------------------------------------------
# Reading and splitting the PDF
# ----------------------------------------------------------------------
def extract_pdf_text(path):
    doc = fitz.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages)


# Tries to split at paragraphs first, then lines, then sentences, then words.
# So a resume bullet point usually stays inside one chunk.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_text(text):
    chunks = []
    for piece in splitter.split_text(text):
        piece = " ".join(piece.split())   # clean extra spaces and line breaks
        if piece:
            chunks.append(piece)
    return chunks


def words_of(text):
    """Lowercase words for keyword search. Keeps things like c++, c#, node.js."""
    return re.findall(r"[a-z0-9+#.]+", text.lower())


# ----------------------------------------------------------------------
# Search index for ONE document (the resume, or the job description)
# ----------------------------------------------------------------------
class DocumentIndex:
    def __init__(self, chunks):
        self.chunks = chunks

        # 1) FAISS index for meaning-based search
        vectors = embed(chunks)
        self.faiss_index = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine (vectors are normalised)
        self.faiss_index.add(vectors)

        # 2) BM25 index for exact-word search
        self.chunk_words = []
        for chunk in chunks:
            self.chunk_words.append(words_of(chunk))
        self.bm25 = BM25Plus(self.chunk_words)

    def search_by_meaning(self, query, k):
        """Return chunk numbers, best first, using FAISS."""
        query_vector = embed([query])
        k = min(k, len(self.chunks))
        scores, ids = self.faiss_index.search(query_vector, k)

        result = []
        for chunk_id in ids[0]:
            if chunk_id >= 0:
                result.append(int(chunk_id))
        return result

    def search_by_words(self, query, k):
        """Return chunk numbers, best first, using BM25 (only chunks that share a word with the query)."""
        query_words = words_of(query)
        scores = self.bm25.get_scores(query_words)

        ranked = np.argsort(-scores)   # chunk numbers sorted from highest to lowest score
        result = []
        for chunk_id in ranked:
            chunk_id = int(chunk_id)
            shares_a_word = False
            for word in query_words:
                if word in self.chunk_words[chunk_id]:
                    shares_a_word = True
                    break
            if shares_a_word:
                result.append(chunk_id)
            if len(result) == k:
                break
        return result

    def search(self, query, k, mode="hybrid"):
        """mode = "dense" (meaning), "sparse" (words) or "hybrid" (both merged)."""
        if mode == "dense":
            ids = self.search_by_meaning(query, k)
            return [{"score": 1.0, "text": self.chunks[i]} for i in ids]

        if mode == "sparse":
            ids = self.search_by_words(query, k)
            return [{"score": 1.0, "text": self.chunks[i]} for i in ids]

        # Hybrid: Reciprocal Rank Fusion (RRF).
        # Each list gives a chunk 1 / (60 + its position) points.
        # A chunk ranked high in BOTH lists gets the most points.
        candidates = max(k * 3, 10)
        points = {}
        for ranking in [self.search_by_meaning(query, candidates), self.search_by_words(query, candidates)]:
            for position, chunk_id in enumerate(ranking):
                if chunk_id not in points:
                    points[chunk_id] = 0.0
                points[chunk_id] += 1.0 / (config.RRF_K + position + 1)

        best_ids = sorted(points, key=points.get, reverse=True)[:k]

        results = []
        for chunk_id in best_ids:
            results.append({"score": round(points[chunk_id], 4), "text": self.chunks[chunk_id]})
        return results


# ----------------------------------------------------------------------
# All sessions: session_id -> {"resume": DocumentIndex, "jd": DocumentIndex}
# ----------------------------------------------------------------------
class SimpleRAG:
    def __init__(self):
        self.sessions = {}

    def index_documents(self, session_id, resume_path, jd_path):
        resume_chunks = chunk_text(extract_pdf_text(resume_path))
        jd_chunks = chunk_text(extract_pdf_text(jd_path))

        if not resume_chunks:
            raise ValueError("Resume PDF contains no extractable text.")
        if not jd_chunks:
            raise ValueError("Job description PDF contains no extractable text.")

        self.sessions[session_id] = {
            "resume": DocumentIndex(resume_chunks),
            "jd": DocumentIndex(jd_chunks),
        }

    def search(self, session_id, kind, query, k=None, mode="hybrid"):
        """kind = "resume" or "jd". Returns a list of {"score", "text"}."""
        if session_id not in self.sessions:
            return []
        k = k or config.TOP_K
        return self.sessions[session_id][kind].search(query, k, mode)

    def remove(self, session_id):
        self.sessions.pop(session_id, None)


RAG = SimpleRAG()
