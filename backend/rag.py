from pathlib import Path
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from backend import config

_model = None

def embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model

def extract_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    text = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    return text

def chunk_text(text: str, chunk_size=700, overlap=100):
    text = " ".join(text.split())
    chunks=[]
    start=0
    while start < len(text):
        end=min(len(text), start+chunk_size)
        chunk=text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start=end-overlap
    return chunks

class SimpleRAG:
    def __init__(self):
        self.resume_chunks=[]
        self.jd_chunks=[]
        self.resume_index=None
        self.jd_index=None

    def _build(self, chunks):
        emb=embedding_model().encode(chunks, normalize_embeddings=True)
        emb=np.asarray(emb, dtype="float32")
        idx=faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)
        return idx

    def index_documents(self, resume_path: str, jd_path: str):
        self.resume_chunks=chunk_text(extract_pdf_text(resume_path))
        self.jd_chunks=chunk_text(extract_pdf_text(jd_path))
        if not self.resume_chunks:
            raise ValueError("Resume PDF contains no extractable text.")
        if not self.jd_chunks:
            raise ValueError("Job description PDF contains no extractable text.")
        self.resume_index=self._build(self.resume_chunks)
        self.jd_index=self._build(self.jd_chunks)

    def search(self, kind: str, query: str, k=None):
        k=k or config.TOP_K
        chunks=self.resume_chunks if kind=="resume" else self.jd_chunks
        idx=self.resume_index if kind=="resume" else self.jd_index
        if idx is None:
            return []
        q=embedding_model().encode([query], normalize_embeddings=True)
        q=np.asarray(q, dtype="float32")
        scores, ids=idx.search(q, min(k, len(chunks)))
        return [{"score":float(s), "text":chunks[int(i)]} for s,i in zip(scores[0], ids[0]) if i>=0]

RAG = SimpleRAG()
