"""
config.py — Centralised configuration for TechNova RAG app.
All tunables live here; secrets are loaded from environment variables.
"""

import os
import logging
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging — one shared logger used everywhere
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("rag_app")


# ---------------------------------------------------------------------------
# Config dataclass — import this wherever you need settings
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # --- Groq API ---
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = "llama-3.3-70b-versatile"   # best free model on Groq
    max_tokens: int = 1024

    # --- MongoDB Atlas ---
    mongo_uri: str = field(default_factory=lambda: os.getenv("MONGO_URI", ""))
    mongo_db: str = "docmind"
    mongo_collection: str = "document_chunks"

    # --- Embedding ---
    embedding_model: str = "all-MiniLM-L6-v2"

    # --- Chunking ---
    chunk_size: int = 600
    chunk_overlap: int = 120

    # --- Retrieval ---
    top_k: int = 4
    similarity_threshold: float = 0.20

    # --- UI ---
    app_title: str = "📄 DocMind"
    app_subtitle: str = "Ask anything about your document"
    max_history_turns: int = 10   # older turns dropped from context

    def validate(self) -> list[str]:
        """Return a list of validation error strings (empty = all good)."""
        errors = []
        if not self.groq_api_key:
            errors.append("GROQ_API_KEY is not set. Add it to your .env file. Get a free key at console.groq.com")
        if not self.mongo_uri:
            errors.append("MONGO_URI is not set. Add your MongoDB Atlas connection string to .env")
        if self.chunk_size <= self.chunk_overlap:
            errors.append("chunk_size must be greater than chunk_overlap.")
        return errors


cfg = Config()