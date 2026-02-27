"""
FAISS-based RAG Vector Store Pipeline (Single-file, OOP).

Supports loading multiple files from a directory:
  • PDF  (.pdf)
  • TXT  (.txt)
  • CSV  (.csv)

Usage:
    pipeline = RAGPipeline(data_dir="path/to/dataset")
    pipeline.build()                       # loads all files, chunks, embeds, saves
    results = pipeline.search("query")     # similarity search
"""

import os
import csv
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end FAISS vector store pipeline.

    Handles: Multi-file loading → chunking → embedding → FAISS indexing → persistence.

    Best practices applied:
      • Normalised embeddings for cosine similarity
      • RecursiveCharacterTextSplitter respects natural text boundaries
      • Chunk overlap prevents context loss at boundaries
      • Persistent index avoids re-embedding on every run
      • MMR search for relevance + diversity
      • Metadata enrichment for source traceability
    """

    # ── Supported file types and their loaders ───────────
    SUPPORTED_EXTENSIONS: dict[str, type] = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".csv": CSVLoader,
    }

    # ── Default Configuration ────────────────────────────
    DEFAULT_INDEX_DIR = os.path.join(
        os.path.dirname(__file__), "vectorstore", "db_faiss"
    )
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    DEFAULT_CHUNK_SIZE = 800
    DEFAULT_CHUNK_OVERLAP = 150

    def __init__(
        self,
        data_dir: str | None = None,
        index_dir: str | None = None,
        embedding_model: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self._data_dir = data_dir
        self._index_dir = index_dir or self.DEFAULT_INDEX_DIR
        self._chunk_size = chunk_size or self.DEFAULT_CHUNK_SIZE
        self._chunk_overlap = chunk_overlap or self.DEFAULT_CHUNK_OVERLAP
        self._model_name = embedding_model or self.DEFAULT_MODEL

        # Lazy-init members
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._vectorstore: FAISS | None = None

    # ── Properties ───────────────────────────────────────
    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazily initialise the embedding model (loaded once, reused)."""
        if self._embeddings is None:
            logger.info("Loading embedding model: %s", self._model_name)
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},  # cosine-ready
            )
        return self._embeddings

    @property
    def vectorstore(self) -> FAISS:
        """Return the active vector store (must be built or loaded first)."""
        if self._vectorstore is None:
            raise RuntimeError(
                "Vector store not ready. Call build() or load() first."
            )
        return self._vectorstore

    @property
    def index_exists(self) -> bool:
        """Check if a saved FAISS index exists on disk."""
        return os.path.isfile(os.path.join(self._index_dir, "index.faiss"))

    # ── File Discovery ───────────────────────────────────
    def _discover_files(self) -> list[Path]:
        """
        Scan the data directory and return all files with supported
        extensions, sorted alphabetically.
        """
        if not self._data_dir:
            raise ValueError("No data_dir provided.")
        data_path = Path(self._data_dir)
        if not data_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {self._data_dir}")

        files = sorted(
            f for f in data_path.iterdir()
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

        if not files:
            supported = ", ".join(self.SUPPORTED_EXTENSIONS.keys())
            raise FileNotFoundError(
                f"No supported files ({supported}) found in {self._data_dir}"
            )

        logger.info(
            "Discovered %d file(s) in %s: %s",
            len(files), self._data_dir,
            ", ".join(f.name for f in files),
        )
        return files

    # ── Document Loading ─────────────────────────────────
    def _load_single_file(self, filepath: Path) -> list[Document]:
        """
        Load a single file using the appropriate loader based on extension.

        Each document is enriched with source metadata for traceability.
        """
        ext = filepath.suffix.lower()
        loader_cls = self.SUPPORTED_EXTENSIONS.get(ext)
        if loader_cls is None:
            logger.warning("Unsupported file type: %s — skipping.", filepath.name)
            return []

        logger.info("Loading [%s]: %s", ext.upper().lstrip("."), filepath.name)
        try:
            # CSVLoader and TextLoader need encoding for safety
            if loader_cls == TextLoader:
                loader = loader_cls(str(filepath), encoding="utf-8")
            elif loader_cls == CSVLoader:
                loader = loader_cls(str(filepath), encoding="utf-8")
            else:
                loader = loader_cls(str(filepath))

            docs = loader.load()

            # Enrich metadata with source info
            for doc in docs:
                doc.metadata["source_file"] = filepath.name
                doc.metadata["file_type"] = ext.lstrip(".")

            logger.info("  → %d document(s) loaded from %s", len(docs), filepath.name)
            return docs

        except Exception:
            logger.exception("Failed to load %s — skipping.", filepath.name)
            return []

    def _load_all_files(self) -> list[Document]:
        """Discover and load all supported files from the data directory."""
        files = self._discover_files()
        all_docs: list[Document] = []

        for filepath in files:
            all_docs.extend(self._load_single_file(filepath))

        logger.info(
            "Total: %d document(s) loaded from %d file(s).",
            len(all_docs), len(files),
        )
        return all_docs

    # ── Chunking ─────────────────────────────────────────
    def _split_documents(self, docs: list[Document]) -> list[Document]:
        """
        Split documents into retrieval-friendly chunks.

        Uses RecursiveCharacterTextSplitter which tries to split on
        natural boundaries (paragraphs → sentences → words) before
        falling back to character-level splits.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            add_start_index=True,  # tracks char offset for debugging
        )
        chunks = splitter.split_documents(docs)

        # Tag each chunk with its ordinal index
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        logger.info(
            "Split into %d chunks (size=%d, overlap=%d).",
            len(chunks), self._chunk_size, self._chunk_overlap,
        )
        return chunks

    # ── Index Lifecycle ──────────────────────────────────
    def build(self) -> FAISS:
        """
        Full pipeline: load all files → chunk → embed → save FAISS index.

        Returns the FAISS vectorstore instance.
        """
        docs = self._load_all_files()
        chunks = self._split_documents(docs)

        logger.info("Building FAISS index from %d chunks …", len(chunks))
        self._vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
        )
        self.save()
        logger.info("✅  FAISS index built and saved (%d vectors).", len(chunks))
        return self._vectorstore

    def load(self) -> FAISS:
        """Load a previously saved FAISS index from disk."""
        if not self.index_exists:
            raise FileNotFoundError(
                f"No FAISS index at {self._index_dir}. Call build() first."
            )
        logger.info("Loading FAISS index from %s …", self._index_dir)
        self._vectorstore = FAISS.load_local(
            folder_path=self._index_dir,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("✅  Index loaded successfully.")
        return self._vectorstore

    def save(self) -> None:
        """Persist the current FAISS index to disk."""
        os.makedirs(self._index_dir, exist_ok=True)
        self.vectorstore.save_local(self._index_dir)
        logger.info("Index saved to %s", self._index_dir)

    def build_or_load(self) -> FAISS:
        """Smart init: load existing index if available, else build new."""
        if self.index_exists:
            return self.load()
        return self.build()

    # ── Retrieval ────────────────────────────────────────
    def get_retriever(self, search_type: str = "mmr", k: int = 5, **kwargs):
        """
        Return a LangChain Retriever backed by FAISS.

        search_type options:
          • "similarity"  — plain cosine similarity
          • "mmr"         — Maximal Marginal Relevance (balanced relevance + diversity)
          • "similarity_score_threshold" — filter by minimum score
        """
        search_kwargs = {"k": k}
        if search_type == "mmr":
            search_kwargs["fetch_k"] = kwargs.get("fetch_k", 20)
            search_kwargs["lambda_mult"] = kwargs.get("lambda_mult", 0.7)
        elif search_type == "similarity_score_threshold":
            search_kwargs["score_threshold"] = kwargs.get("score_threshold", 0.5)

        return self.vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    def search(self, query: str, k: int = 5) -> list[Document]:
        """Similarity search — returns the top-k most relevant chunks."""
        return self.vectorstore.similarity_search(query, k=k)

    def search_with_scores(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Similarity search with distance scores (lower = more similar)."""
        return self.vectorstore.similarity_search_with_score(query, k=k)


# ─────────────────────────────────────────────────────────
#  Direct execution
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    DATA_DIR = r"C:\Users\verma\Desktop\bot's project\dataset"

    pipeline = RAGPipeline(data_dir=DATA_DIR)
    vectorstore = pipeline.build_or_load()

    print(f"\n✅  Vector store ready with {vectorstore.index.ntotal} vectors.\n")

    # Quick test search
    results = pipeline.search("What is a transformer?", k=3)
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source_file", "?")
        page = doc.metadata.get("page", "?")
        ftype = doc.metadata.get("file_type", "?")
        print(f"[{i}] {src} ({ftype}) | page {page}")
        print(f"    {doc.page_content[:150]}…\n")