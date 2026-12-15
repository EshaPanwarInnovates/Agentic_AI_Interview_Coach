import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-flash")  # used when the main model is busy or out of quota
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "3"))                             # retries when Gemini is busy (waits 2s, 4s, 8s)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))        # max characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))   # characters shared between neighbouring chunks
RRF_K = 60                                              # constant used to merge FAISS + BM25 rankings
MAX_INTERVIEW_QUESTIONS = int(os.getenv("MAX_INTERVIEW_QUESTIONS", "10"))
STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")
os.makedirs(STORAGE_DIR, exist_ok=True)