"""
RAG retriever — loads a FAISS index built by rag_pipeline.py
and pulls relevant chunks for a query.

This is retrieval only. Build the index separately first:
    python FAISS_RAG/rag_pipeline.py
"""

import os
import re
import logging
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

log = logging.getLogger(__name__)

INDEX_DIR = os.path.join(
    Path(__file__).resolve().parent.parent,
    "FAISS_RAG", "vectorstore", "db_faiss",
)


class RAGRetriever:

    def __init__(self, index_dir=None, embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                 k=5, search_type="mmr"):
        self._index_dir = index_dir or INDEX_DIR
        self._model_name = embedding_model
        self._k = k
        self._search_type = search_type
        # lazy loaded
        self._embeddings = None
        self._vectorstore = None

    # -- lazy loaders (only init when first needed) --

    @property
    def embeddings(self):
        if self._embeddings is None:
            try:
                log.info("Loading embeddings: %s", self._model_name)
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self._model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as e:
                log.error("Embedding model failed to load: %s", e)
                raise
        return self._embeddings

    @property
    def vectorstore(self):
        if self._vectorstore is None:
            idx_file = os.path.join(self._index_dir, "index.faiss")
            if not os.path.isfile(idx_file):
                raise FileNotFoundError(
                    f"No FAISS index at '{self._index_dir}'. "
                    "Run: python FAISS_RAG/rag_pipeline.py"
                )
            try:
                log.info("Loading FAISS from %s", self._index_dir)
                self._vectorstore = FAISS.load_local(
                    folder_path=self._index_dir,
                    embeddings=self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception as e:
                log.error("FAISS load failed: %s", e)
                raise
        return self._vectorstore

    # -- text cleaning (strips pdf junk) --

    @staticmethod
    def _clean_chunk(text):
        """Strip common PDF artifacts — section numbers, emails, watermarks, etc."""
        text = re.sub(r"(?m)^(\d+\.)+\d*\s+", "", text)          # section nums
        text = re.sub(r"\[[^\]]{0,100}\]\s*", "", text)           # [bracketed stuff]
        text = re.sub(r"(?m)^\d{1,3}(\.\d{1,3}){3}\s*", "", text)  # IP addrs
        text = re.sub(r"\S+@\S+\.\S+", "", text)                 # emails
        text = re.sub(r"(?m)^https?://\S+\s*", "", text)         # URLs
        text = re.sub(r"(?mi)^(?:page\s*\d+|p\.\s*\d+|-\s*\d+\s*-)\\s*$", "", text)
        text = re.sub(r"(?mi)^.*licensed to.*$", "", text)        # watermarks
        text = re.sub(r"(?mi)^.*Manning\s*(Publications|MEAP).*$", "", text)
        text = re.sub(r"(?mi)^.*MEAP\s*V\d+.*$", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)                   # collapse blanks
        return text.strip()

    # -- public methods --

    def retrieve(self, query, k=None):
        """Get relevant chunks as a single formatted string."""
        if not query or not query.strip():
            return "Error: empty query."

        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k or self._k)
        except Exception as e:
            log.error("Search failed: %s", e)
            return f"Error retrieving results: {e}"

        if not results:
            return "No relevant information found."

        chunks = []
        for doc, _score in results:
            cleaned = self._clean_chunk(doc.page_content)
            if cleaned:
                chunks.append(cleaned)

        return "\n\n---\n\n".join(chunks) if chunks else "No relevant information found."

    def retrieve_documents(self, query, k=None):
        """Get chunks as a list of dicts (for programmatic use)."""
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k or self._k)
        except Exception as e:
            log.error("Doc search failed: %s", e)
            return []

        return [
            {
                "content": doc.page_content,
                "score": float(score),
                "source_file": doc.metadata.get("source_file", "unknown"),
                "page": doc.metadata.get("page"),
            }
            for doc, score in results
        ]
