"""Vector store implementation using Qdrant.

Supports:
- Google Gemini embeddings (recommended)
- FastEmbed for local embeddings (fallback)
- Local (in-memory/disk) and cloud Qdrant deployments

Includes utilities for building persistent databases from ArXiv papers.
"""

import json
import os
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from loguru import logger

from .pdf_pipeline import DocumentChunk


class EmbeddingProvider(str, Enum):
    """Embedding model providers."""

    GOOGLE = "google"  # Google Gemini embeddings (recommended)
    FASTEMBED = "fastembed"  # Local embeddings via FastEmbed


@dataclass
class SearchResult:
    """A search result with score and metadata."""

    content: str
    score: float
    metadata: dict
    chunk_id: Optional[str] = None


class QdrantVectorStore:
    """Vector store using Qdrant for similarity search.

    Supports:
    - Google Gemini embeddings (default, requires GOOGLE_API_KEY)
    - FastEmbed for local embeddings (no API calls)
    - Local mode (in-memory or disk-based)
    - Cloud mode (Qdrant Cloud)
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_provider: str = "google",
        embedding_model: str = "gemini-embedding-001",
        vector_size: int = 768,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        path: Optional[str] = None,
    ):
        """Initialize Qdrant vector store.

        Args:
            collection_name: Name of the collection
            embedding_provider: "google" (default) or "fastembed"
            embedding_model: Model name for embeddings
                - Google: "gemini-embedding-001" or "gemini-embedding-2-preview"
                - FastEmbed: "sentence-transformers/all-MiniLM-L6-v2"
            vector_size: Dimension of embeddings (768 for Google, 384 for MiniLM)
            url: Qdrant server URL (for cloud/remote). If None, uses local mode.
            api_key: Qdrant API key (for cloud)
            path: Local storage path (for persistent local mode). If None, uses in-memory.

        Examples:
            # With Google embeddings (recommended)
            store = QdrantVectorStore(
                embedding_provider="google",
                embedding_model="gemini-embedding-001",
                path="./data/qdrant"
            )

            # With local FastEmbed (no API needed)
            store = QdrantVectorStore(
                embedding_provider="fastembed",
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                vector_size=384
            )
        """
        try:
            from qdrant_client import QdrantClient, models
        except ImportError:
            raise ImportError("qdrant-client not installed. Run: pip install qdrant-client")

        self.collection_name = collection_name
        self.embedding_provider = EmbeddingProvider(embedding_provider.lower())
        self.embedding_model = embedding_model
        self.vector_size = vector_size
        self._models = models

        # Initialize Qdrant client
        if url:
            self.client = QdrantClient(
                url=url,
                api_key=api_key or os.getenv("QDRANT_API_KEY"),
            )
            logger.info(f"Connected to Qdrant at {url}")
        elif path:
            self.client = QdrantClient(path=path)
            logger.info(f"Using local Qdrant at {path}")
        else:
            self.client = QdrantClient(":memory:")
            logger.info("Using in-memory Qdrant")

        # Initialize embedding model
        self._init_embeddings()

        # Ensure collection exists
        self._ensure_collection()

    def _init_embeddings(self):
        """Initialize the embedding model based on provider."""
        if self.embedding_provider == EmbeddingProvider.GOOGLE:
            try:
                from google import genai

                api_key = os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("GOOGLE_API_KEY environment variable not set")

                self._google_client = genai.Client(api_key=api_key)
                self._embedder_type = "google"
                logger.info(f"Using Google embeddings: {self.embedding_model}")
            except ImportError:
                raise ImportError(
                    "google-genai not installed. Run: pip install google-genai"
                )

        elif self.embedding_provider == EmbeddingProvider.FASTEMBED:
            try:
                from fastembed import TextEmbedding

                self._fastembed_model = TextEmbedding(model_name=self.embedding_model)
                self._embedder_type = "fastembed"
                logger.info(f"Using FastEmbed: {self.embedding_model}")
            except ImportError:
                raise ImportError(
                    "fastembed not installed. Run: pip install fastembed"
                )

    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self._models.VectorParams(
                    size=self.vector_size,
                    distance=self._models.Distance.COSINE,
                ),
            )
            logger.info(f"Created collection: {self.collection_name} (dim={self.vector_size})")
        else:
            logger.debug(f"Collection exists: {self.collection_name}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for texts.

        Args:
            texts: List of text strings

        Returns:
            List of embedding vectors
        """
        if self._embedder_type == "google":
            from google.genai import types

            result = self._google_client.models.embed_content(
                model=self.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=self.vector_size),
            )
            return [list(e.values) for e in result.embeddings]

        elif self._embedder_type == "fastembed":
            embeddings = list(self._fastembed_model.embed(texts))
            return [e.tolist() for e in embeddings]

        raise ValueError(f"Unknown embedder type: {self._embedder_type}")

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Add document chunks to the vector store.

        Args:
            chunks: List of DocumentChunk objects

        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        embeddings = self._embed(texts)

        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point = self._models.PointStruct(
                id=hash(chunk.chunk_id or f"chunk_{i}") % (2**63),
                vector=embedding,
                payload={
                    "content": chunk.content,
                    "chunk_id": chunk.chunk_id,
                    "page_number": chunk.page_number,
                    "section": chunk.section,
                    **chunk.metadata,
                },
            )
            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        logger.info(f"Added {len(chunks)} chunks to {self.collection_name}")
        return len(chunks)

    def add_texts(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        """Add raw texts to the vector store."""
        if not texts:
            return 0

        metadatas = metadatas or [{} for _ in texts]
        chunks = [
            DocumentChunk(
                content=text,
                chunk_id=f"text_{i}",
                metadata=meta,
            )
            for i, (text, meta) in enumerate(zip(texts, metadatas))
        ]
        return self.add_chunks(chunks)

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search for similar documents.

        Args:
            query: Search query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score (0-1)

        Returns:
            List of SearchResult objects
        """
        query_embedding = self._embed([query])[0]

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
        )

        return [
            SearchResult(
                content=r.payload.get("content", ""),
                score=r.score,
                metadata={k: v for k, v in r.payload.items() if k != "content"},
                chunk_id=r.payload.get("chunk_id"),
            )
            for r in response.points
        ]

    def delete_collection(self):
        """Delete the entire collection."""
        self.client.delete_collection(self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")

    def count(self) -> int:
        """Get the number of documents in the collection."""
        info = self.client.get_collection(self.collection_name)
        return info.points_count

    def get_context(
        self,
        query: str,
        limit: int = 5,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """Get relevant context for a query as a single string."""
        results = self.search(query, limit=limit)
        contexts = [r.content for r in results]
        return separator.join(contexts)


# Convenience functions
def create_vector_store(
    collection_name: str = "documents",
    mode: str = "memory",
    path: str = "./data/qdrant",
    embedding_provider: str = "google",
    url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> QdrantVectorStore:
    """Create a vector store with common configurations.

    Args:
        collection_name: Name of the collection
        mode: "memory" (fast, ephemeral), "local" (persistent), or "cloud"
        path: Path for local storage
        embedding_provider: "google" or "fastembed"
        url: Qdrant Cloud URL
        api_key: Qdrant Cloud API key

    Returns:
        Configured QdrantVectorStore
    """
    kwargs = {
        "collection_name": collection_name,
        "embedding_provider": embedding_provider,
    }

    if embedding_provider == "fastembed":
        kwargs["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
        kwargs["vector_size"] = 384

    if mode == "memory":
        return QdrantVectorStore(**kwargs)
    elif mode == "local":
        return QdrantVectorStore(path=path, **kwargs)
    elif mode == "cloud":
        return QdrantVectorStore(
            url=url or os.getenv("QDRANT_URL"),
            api_key=api_key or os.getenv("QDRANT_API_KEY"),
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


# =============================================================================
# Pre-built AI Papers Database
# =============================================================================

DEFAULT_AI_DB_PATH = "./data/qdrant_ai"
DEFAULT_AI_COLLECTION = "ai_papers"

AI_SEARCH_QUERIES = [
    "artificial intelligence machine learning",
    "deep learning neural networks",
    "large language models LLM",
    "transformer attention mechanism",
    "reinforcement learning",
    "computer vision image recognition",
    "natural language processing NLP",
    "generative AI diffusion models",
    "retrieval augmented generation RAG",
    "AI safety alignment",
]


def load_ai_papers_db(
    path: str = DEFAULT_AI_DB_PATH,
    collection_name: str = DEFAULT_AI_COLLECTION,
    embedding_provider: str = "google",
) -> QdrantVectorStore:
    """Load a pre-built AI papers database.

    Args:
        path: Path to the Qdrant database directory
        collection_name: Name of the collection
        embedding_provider: Must match what was used during build

    Returns:
        QdrantVectorStore connected to the AI papers database

    Example:
        store = load_ai_papers_db()
        results = store.search("transformer attention mechanism")
        for r in results:
            print(f"{r.metadata.get('title')}: {r.content[:100]}...")
    """
    db_path = Path(path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"AI papers database not found at {path}. "
            f"Run build_ai_papers_db() first to create it."
        )

    kwargs = {"collection_name": collection_name, "path": path}

    if embedding_provider == "google":
        kwargs["embedding_provider"] = "google"
        kwargs["embedding_model"] = "gemini-embedding-001"
        kwargs["vector_size"] = 768
    else:
        kwargs["embedding_provider"] = "fastembed"
        kwargs["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
        kwargs["vector_size"] = 384

    store = QdrantVectorStore(**kwargs)
    count = store.count()
    logger.info(f"Loaded AI papers database: {count} chunks")
    return store


def build_ai_papers_db(
    num_papers: int = 100,
    path: str = DEFAULT_AI_DB_PATH,
    collection_name: str = DEFAULT_AI_COLLECTION,
    processor_type: str = "mistral",
    embedding_provider: str = "google",
    search_queries: Optional[list[str]] = None,
    papers_per_query: int = 10,
) -> dict:
    """Build a persistent Qdrant database with AI papers from ArXiv.

    Downloads papers from ArXiv, processes them with Mistral OCR, generates
    embeddings with Google Gemini, and stores in local Qdrant.

    Args:
        num_papers: Target number of papers to download
        path: Directory for Qdrant storage
        collection_name: Name of the Qdrant collection
        processor_type: "mistral" (cloud OCR) or "glm" (local OCR)
        embedding_provider: "google" (default) or "fastembed"
        search_queries: Custom search queries (uses default AI topics if None)
        papers_per_query: Papers to fetch per search query

    Returns:
        Statistics dict with papers_found, papers_processed, total_chunks, etc.

    Metadata stored per chunk:
        - arxiv_id: ArXiv paper ID
        - title: Paper title
        - authors: First 3 authors
        - categories: ArXiv categories (e.g., cs.AI, cs.LG)
        - published: Publication date (ISO format)
        - pdf_name: Original PDF filename

    Example:
        stats = build_ai_papers_db(num_papers=50)
        print(f"Processed {stats['papers_processed']} papers")

        store = load_ai_papers_db()
        results = store.search("attention mechanism")
    """
    from .arxiv import ArxivClient
    from .pdf_pipeline import ProcessorType, get_processor

    queries = search_queries or AI_SEARCH_QUERIES

    logger.info(f"Building AI papers database: {num_papers} papers -> {path}")
    logger.info(f"Embedding provider: {embedding_provider}")

    # Initialize components
    arxiv_client = ArxivClient(download_dir="./data/raw/papers")

    # Configure vector store based on embedding provider
    if embedding_provider == "google":
        vector_store = QdrantVectorStore(
            collection_name=collection_name,
            path=path,
            embedding_provider="google",
            embedding_model="gemini-embedding-001",
            vector_size=768,
        )
    else:
        vector_store = QdrantVectorStore(
            collection_name=collection_name,
            path=path,
            embedding_provider="fastembed",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            vector_size=384,
        )

    pdf_processor = get_processor(
        ProcessorType(processor_type.lower()),
        chunk_size=512,
        chunk_overlap=50,
    )

    # Track progress
    stats = {
        "papers_found": 0,
        "papers_downloaded": 0,
        "papers_processed": 0,
        "papers_failed": [],
        "total_chunks": 0,
        "queries_used": [],
        "embedding_provider": embedding_provider,
        "embedding_model": vector_store.embedding_model,
        "vector_size": vector_store.vector_size,
    }

    # Search for papers
    papers_to_process = []
    logger.info("Searching ArXiv for AI papers...")

    for query in queries:
        if len(papers_to_process) >= num_papers:
            break

        remaining = num_papers - len(papers_to_process)
        fetch_count = min(papers_per_query, remaining)

        logger.info(f"Query: '{query}' (fetching {fetch_count})")
        try:
            papers = arxiv_client.search(query, max_results=fetch_count, sort_by="relevance")
            papers_to_process.extend(papers)
            stats["queries_used"].append(query)
        except Exception as e:
            logger.error(f"Search failed for '{query}': {e}")

        time.sleep(1)

    # Deduplicate
    seen_ids = set()
    unique_papers = []
    for paper in papers_to_process:
        if paper.arxiv_id not in seen_ids:
            seen_ids.add(paper.arxiv_id)
            unique_papers.append(paper)

    papers_to_process = unique_papers[:num_papers]
    stats["papers_found"] = len(papers_to_process)
    logger.info(f"Total unique papers: {len(papers_to_process)}")

    # Save metadata
    db_path = Path(path)
    db_path.mkdir(parents=True, exist_ok=True)
    metadata_file = db_path / "papers_metadata.json"

    papers_metadata = [
        {
            "arxiv_id": p.arxiv_id,
            "title": p.title,
            "authors": p.authors,
            "abstract": p.abstract,
            "categories": p.categories,
            "published": p.published,
        }
        for p in papers_to_process
    ]

    with open(metadata_file, "w") as f:
        json.dump(papers_metadata, f, indent=2)

    # Download and process each paper
    for i, paper in enumerate(papers_to_process):
        logger.info(f"[{i+1}/{len(papers_to_process)}] {paper.title[:60]}...")

        try:
            pdf_path = arxiv_client.download_pdf(paper)
            pdf_name = Path(pdf_path).name
            stats["papers_downloaded"] += 1

            doc = pdf_processor.process(pdf_path)

            # Add comprehensive metadata to each chunk
            for chunk in doc.chunks:
                chunk.metadata.update({
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "authors": paper.authors[:3],  # First 3 authors
                    "categories": paper.categories,
                    "published": paper.published,  # Publication date
                    "pdf_name": pdf_name,  # Original filename
                })

            num_chunks = vector_store.add_chunks(doc.chunks)
            stats["total_chunks"] += num_chunks
            stats["papers_processed"] += 1

            logger.info(f"  Added {num_chunks} chunks (total: {stats['total_chunks']})")

        except Exception as e:
            logger.error(f"  Failed: {e}")
            stats["papers_failed"].append({
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "error": str(e),
            })

        time.sleep(0.5)

    # Save stats
    stats["final_chunk_count"] = vector_store.count()
    stats_file = db_path / "build_stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("=" * 60)
    logger.info("Database build complete!")
    logger.info(f"  Papers processed: {stats['papers_processed']}/{stats['papers_found']}")
    logger.info(f"  Total chunks: {stats['final_chunk_count']}")
    logger.info(f"  Embedding: {embedding_provider} ({vector_store.embedding_model})")
    logger.info(f"  Location: {path}")
    logger.info("=" * 60)

    return stats


def get_ai_papers_db(
    path: str = DEFAULT_AI_DB_PATH,
    collection_name: str = DEFAULT_AI_COLLECTION,
    embedding_provider: str = "google",
    build_if_missing: bool = False,
    num_papers: int = 100,
) -> QdrantVectorStore:
    """Get AI papers database, optionally building it if missing.

    Args:
        path: Path to database directory
        collection_name: Collection name
        embedding_provider: "google" or "fastembed"
        build_if_missing: If True, build database if it doesn't exist
        num_papers: Number of papers to download if building

    Returns:
        QdrantVectorStore with AI papers

    Example:
        store = get_ai_papers_db(build_if_missing=True, num_papers=50)
        results = store.search("machine learning optimization")
    """
    db_path = Path(path)

    if db_path.exists():
        return load_ai_papers_db(path, collection_name, embedding_provider)

    if build_if_missing:
        logger.info(f"Database not found, building with {num_papers} papers...")
        build_ai_papers_db(
            num_papers=num_papers,
            path=path,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
        )
        return load_ai_papers_db(path, collection_name, embedding_provider)

    raise FileNotFoundError(
        f"AI papers database not found at {path}. "
        f"Set build_if_missing=True to create it automatically."
    )
