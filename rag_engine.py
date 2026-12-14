"""
rag_engine.py — Pure RAG logic, decoupled from the Streamlit UI.
Handles PDF parsing, chunking, MongoDB Atlas storage, retrieval, and Groq generation.
"""

import hashlib
import logging
from dataclasses import dataclass

import groq
import numpy as np
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import cfg

logger = logging.getLogger("rag_app.engine")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------
@dataclass
class RetrievedChunk:
    text: str
    score: float
    index: int


@dataclass
class RAGResponse:
    answer: str
    chunks: list[RetrievedChunk]
    used_context: bool          # False when score < threshold ("I don't know")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_hash(data: bytes) -> str:
    """MD5 hash of raw file bytes — used to detect re-uploads of the same file."""
    return hashlib.md5(data).hexdigest()


def extract_text(file) -> str:
    """Extract plain text from an uploaded PDF file object."""
    try:
        reader = PdfReader(file)
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError("No extractable text found in the PDF. Is it a scanned image?")
        logger.info("Extracted %d characters from %d pages.", len(text), len(reader.pages))
        return text
    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc)
        raise


def chunk_text(text: str, chunk_size: int = cfg.chunk_size, overlap: int = cfg.chunk_overlap) -> list[str]:
    """
    Sentence-aware chunking: split on sentence boundaries where possible so
    chunks don't cut mid-sentence, while still respecting the size limit.
    """
    import re

    # Split into sentences (handles ". ", "? ", "! ", newlines)
    sentence_endings = re.compile(r'(?<=[.?!])\s+|\n{2,}')
    sentences = sentence_endings.split(text)

    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # If adding this sentence keeps us under chunk_size, append it
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            # Start next chunk with overlap from the end of the previous chunk
            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = (overlap_text + " " + sentence).strip()

    if current:
        chunks.append(current)

    logger.info("Created %d chunks (size=%d, overlap=%d).", len(chunks), chunk_size, overlap)
    return chunks


# ---------------------------------------------------------------------------
# MongoDB Atlas document store
# ---------------------------------------------------------------------------
class AtlasDocumentStore:
    """
    Persists document chunks and their embeddings in MongoDB Atlas.
    Works on the free M0 tier — no Atlas Vector Search required.
    Cosine similarity is computed in Python after fetching chunks.
    """

    def __init__(self):
        self._client = MongoClient(cfg.mongo_uri, serverSelectionTimeoutMS=10_000)
        db = self._client[cfg.mongo_db]
        self._col: Collection = db[cfg.mongo_collection]
        # Ensure indexes for fast lookups
        self._col.create_index("file_hash")
        logger.info("Connected to MongoDB Atlas — collection: %s.%s",
                    cfg.mongo_db, cfg.mongo_collection)

    def document_exists(self, fhash: str) -> bool:
        """Return True if this file hash already has chunks stored in Atlas."""
        return self._col.count_documents({"file_hash": fhash}, limit=1) > 0

    def store_chunks(
        self,
        fhash: str,
        file_name: str,
        chunks: list[str],
        embeddings: np.ndarray,
    ) -> None:
        """Upsert all chunks+embeddings for a given file hash."""
        ops = [
            UpdateOne(
                {"file_hash": fhash, "chunk_index": i},
                {"$set": {
                    "file_hash": fhash,
                    "file_name": file_name,
                    "chunk_index": i,
                    "text": chunk,
                    "embedding": embeddings[i].tolist(),
                }},
                upsert=True,
            )
            for i, chunk in enumerate(chunks)
        ]
        result = self._col.bulk_write(ops, ordered=False)
        logger.info(
            "Stored %d chunks for hash=%s (upserted=%d, modified=%d).",
            len(chunks), fhash, result.upserted_count, result.modified_count,
        )

    def search(
        self,
        fhash: str,
        query_embedding: np.ndarray,
        k: int = cfg.top_k,
    ) -> list[RetrievedChunk]:
        """
        Fetch all chunks for the given file hash, compute cosine similarity
        in Python, and return the top-k results.
        """
        docs = list(self._col.find(
            {"file_hash": fhash},
            {"chunk_index": 1, "text": 1, "embedding": 1, "_id": 0},
        ))

        if not docs:
            logger.warning("No chunks found in Atlas for hash=%s", fhash)
            return []

        # Stack embeddings and compute cosine similarity
        stored = np.array([d["embedding"] for d in docs], dtype=np.float32)
        q = query_embedding.astype(np.float32).flatten()

        # L2-normalise both for cosine similarity via dot product
        stored_norms = np.linalg.norm(stored, axis=1, keepdims=True)
        stored_norms = np.where(stored_norms == 0, 1e-10, stored_norms)
        stored_normed = stored / stored_norms

        q_norm = np.linalg.norm(q)
        q_normed = q / (q_norm if q_norm > 0 else 1e-10)

        scores = stored_normed @ q_normed   # shape: (n_chunks,)

        # Top-k by score
        top_k = min(k, len(docs))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = [
            RetrievedChunk(
                text=docs[i]["text"],
                score=float(scores[i]),
                index=docs[i]["chunk_index"],
            )
            for i in top_indices
        ]
        return results

    def get_chunk_count(self, fhash: str) -> int:
        """Return number of stored chunks for a given file hash."""
        return self._col.count_documents({"file_hash": fhash})

    def close(self):
        self._client.close()


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------
class RAGEngine:
    """
    Stateless engine — the Streamlit app passes in the file hash,
    embedding model, and chat history on each call.
    """

    def __init__(self, store: AtlasDocumentStore):
        self._client = groq.Groq(api_key=cfg.groq_api_key)
        self._store = store

    def answer(
        self,
        query: str,
        file_hash: str,
        embedding_model: SentenceTransformer,
        chat_history: list[dict],
    ) -> RAGResponse:

        # 1. Retrieve from Atlas
        q_emb = embedding_model.encode([query], show_progress_bar=False)
        chunks = self._store.search(file_hash, q_emb, k=cfg.top_k)

        if not chunks or chunks[0].score < cfg.similarity_threshold:
            logger.info("Query below threshold (best=%.3f). Returning 'I don't know'.",
                        chunks[0].score if chunks else 0)
            return RAGResponse(
                answer="I couldn't find relevant information in the document to answer that question.",
                chunks=chunks,
                used_context=False,
            )

        # 2. Build context string
        context_parts = [f"[Source {i+1}]\n{c.text}" for i, c in enumerate(chunks)]
        context = "\n\n".join(context_parts)

        # 3. Build messages — Groq uses the same OpenAI-style format
        trimmed_history = chat_history[-(cfg.max_history_turns * 2):]

        system_prompt = (
            "You are a helpful document assistant. Answer the user's question using ONLY "
            "the context excerpts provided. Be concise and precise. "
            "If the context does not contain enough information, say so clearly — "
            "do not hallucinate or use outside knowledge.\n\n"
            f"DOCUMENT CONTEXT:\n{context}"
        )

        messages = (
            [{"role": "system", "content": system_prompt}]
            + trimmed_history
            + [{"role": "user", "content": query}]
        )

        # 4. Call Groq
        try:
            response = self._client.chat.completions.create(
                model=cfg.groq_model,
                max_tokens=cfg.max_tokens,
                messages=messages,
            )
            answer = response.choices[0].message.content
            logger.info("Groq responded (%d chars).", len(answer))
        except groq.APIError as exc:
            logger.error("Groq API error: %s", exc)
            raise RuntimeError(f"Groq API error: {exc}") from exc

        return RAGResponse(answer=answer, chunks=chunks, used_context=True)