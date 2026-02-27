"""
RAG Retriever Tool — loads a pre-built FAISS index and retrieves
relevant context for any incoming query.

This is retrieval-only. Index building is done separately via
FAISS_RAG/rag_pipeline.py.

Usage:
    from tools.rag import RAGRetriever

    rag = RAGRetriever()
    context = rag.retrieve("What is self-attention?")
"""

import os
import re
import logging
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

# Default path to the pre-built FAISS index
DEFAULT_INDEX_DIR = os.path.join(
    Path(__file__).resolve().parent.parent,
    "FAISS_RAG", "vectorstore", "db_faiss",
)


class RAGRetriever:
    """
    Retrieval-only tool that loads an existing FAISS index
    and returns relevant chunks for a given query.

    The FAISS index must already be built using rag_pipeline.py.
    """

    def __init__(
        self,
        index_dir: str | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        k: int = 5,
        search_type: str = "mmr",
    ) -> None:
        self._index_dir = index_dir or DEFAULT_INDEX_DIR
        self._model_name = embedding_model
        self._k = k
        self._search_type = search_type

        # Lazy-loaded
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._vectorstore: FAISS | None = None

    # ── Lazy loading ─────────────────────────────────────
    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            logger.info("Loading embedding model: %s", self._model_name)
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def vectorstore(self) -> FAISS:
        if self._vectorstore is None:
            if not os.path.isfile(os.path.join(self._index_dir, "index.faiss")):
                raise FileNotFoundError(
                    f"No FAISS index found at '{self._index_dir}'.\n"
                    "Build it first by running: python FAISS_RAG/rag_pipeline.py"
                )
            logger.info("Loading FAISS index from %s …", self._index_dir)
            self._vectorstore = FAISS.load_local(
                folder_path=self._index_dir,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("✅  FAISS index loaded.")
        return self._vectorstore

    # ── Cleaning ──────────────────────────────────────────
    @staticmethod
    def _clean_chunk(text: str) -> str:
        """Remove PDF header/footer artifacts and document metadata from text."""

        # 1. Strip leading section numbers: "1.1.1.1 ", "7.9.4 ", "3.2 "
        text = re.sub(r"(?m)^(\d+\.)+\d*\s+", "", text)

        # 2. Strip bracketed markers: [Chapter 7], [Section 3.2], [your email address], etc.
        text = re.sub(r"\[[^\]]{0,100}\]\s*", "", text)

        # 3. Strip standalone IP addresses (PDF watermarks/headers)
        text = re.sub(r"(?m)^\d{1,3}(\.\d{1,3}){3}\s*", "", text)

        # 4. Strip email addresses anywhere in text
        text = re.sub(r"\S+@\S+\.\S+", "", text)

        # 5. Strip standalone URLs at start of lines
        text = re.sub(r"(?m)^https?://\S+\s*", "", text)

        # 6. Strip page number lines: "Page 5", "- 12 -", "p. 7"
        text = re.sub(r"(?mi)^(?:page\s*\d+|p\.\s*\d+|-\s*\d+\s*-)\s*$", "", text)

        # 7. Strip MEAP/Manning watermark lines
        text = re.sub(r"(?mi)^.*licensed to.*$", "", text)
        text = re.sub(r"(?mi)^.*Manning\s*(Publications|MEAP).*$", "", text)
        text = re.sub(r"(?mi)^.*MEAP\s*V\d+.*$", "", text)

        # 8. Collapse multiple blank lines into one
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    # ── Public API ───────────────────────────────────────
    def retrieve(self, query: str, k: int | None = None) -> str:
        """
        Retrieve relevant chunks as a formatted string
        (ready to inject into an LLM prompt).
        """
        results = self.vectorstore.similarity_search_with_score(
            query, k=k or self._k
        )
        if not results:
            return "No relevant information found."

        chunks: list[str] = []
        for i, (doc, score) in enumerate(results, 1):
            clean_text = self._clean_chunk(doc.page_content)
            if clean_text:  # skip empty chunks after cleaning
                chunks.append(clean_text)
        return "\n\n---\n\n".join(chunks) if chunks else "No relevant information found."

    def retrieve_documents(self, query: str, k: int | None = None) -> list[dict]:
        """
        Retrieve relevant chunks as a list of dicts
        (for programmatic use by agents).
        """
        results = self.vectorstore.similarity_search_with_score(
            query, k=k or self._k
        )
        return [
            {
                "content": doc.page_content,
                "score": float(score),
                "source_file": doc.metadata.get("source_file", "unknown"),
                "page": doc.metadata.get("page"),
                "file_type": doc.metadata.get("file_type"),
                "chunk_index": doc.metadata.get("chunk_index"),
            }
            for doc, score in results
        ]

    def get_retriever(self):
        """
        Return a LangChain Retriever object for use in chains
        (RetrievalQA, ConversationalRetrievalChain, etc.).
        """
        search_kwargs = {"k": self._k}
        if self._search_type == "mmr":
            search_kwargs["fetch_k"] = 20
            search_kwargs["lambda_mult"] = 0.7

        return self.vectorstore.as_retriever(
            search_type=self._search_type,
            search_kwargs=search_kwargs,
        )


# ─────────────────────────────────────────────────────────
#  Quick test — run: python tools/rag.py
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    rag = RAGRetriever()

    print("\n📚  RAG Retriever Ready!  Type your queries below.")
    print("    Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("🔍  Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye! 👋")
            break

        print("\n" + rag.retrieve(query, k=3))
        print()
