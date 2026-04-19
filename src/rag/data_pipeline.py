"""Data Ingestion Pipeline - Separate pipeline for building/updating the knowledge base.

This pipeline is for DATA INGESTION only (downloading papers, processing PDFs, updating vector store).
For QUERYING the knowledge base, use RAGPipeline instead.

Usage:
    # Build initial database
    data_pipeline = DataIngestionPipeline(
        collection_name="ai_papers",
        vector_store_path="./data/qdrant_ai"
    )

    # Search ArXiv and ingest papers
    stats = data_pipeline.ingest_arxiv_search("transformer models", max_results=20)

    # Add specific paper
    data_pipeline.ingest_arxiv_paper("2312.10997")

    # Add local PDF
    data_pipeline.ingest_pdf("./my_paper.pdf")

    # Check stats
    print(data_pipeline.stats())
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from .arxiv import ArxivClient
from .pdf_pipeline import ProcessedDocument, ProcessorType, get_processor
from .vector_store import QdrantVectorStore


@dataclass
class IngestionStats:
    """Statistics from ingestion operations."""

    papers_found: int = 0
    papers_downloaded: int = 0
    papers_processed: int = 0
    papers_failed: list[str] = field(default_factory=list)
    total_chunks: int = 0
    queries_used: list[str] = field(default_factory=list)


class DataIngestionPipeline:
    """Pipeline for building and updating the knowledge base.

    Handles:
    - Searching ArXiv for papers
    - Downloading PDFs
    - Processing with OCR
    - Generating embeddings
    - Storing in vector database

    This is SEPARATE from RAGPipeline which is for querying.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        vector_store_path: str = "./data/qdrant",
        vector_store_mode: str = "local",
        embedding_provider: str = "google",
        embedding_model: Optional[str] = None,
        processor_type: ProcessorType = ProcessorType.MISTRAL,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        download_dir: str = "./data/raw/papers",
    ):
        """Initialize data ingestion pipeline.

        Args:
            collection_name: Vector store collection name
            vector_store_path: Path for local vector store
            vector_store_mode: "local" or "memory"
            embedding_provider: "google" (default) or "fastembed"
            embedding_model: Specific embedding model (uses default if None)
            processor_type: MISTRAL (cloud OCR) or GLM_OCR (local)
            chunk_size: Text chunk size
            chunk_overlap: Overlap between chunks
            download_dir: Directory to download PDFs
        """
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        logger.info("Initializing Data Ingestion Pipeline...")

        # Initialize vector store
        vector_size = 768 if embedding_provider == "google" else 384
        self.vector_store = QdrantVectorStore(
            collection_name=collection_name,
            path=vector_store_path if vector_store_mode == "local" else None,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            vector_size=vector_size,
        )

        # Initialize PDF processor
        self.pdf_processor = get_processor(
            processor_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Initialize ArXiv client
        self.arxiv_client = ArxivClient(download_dir=download_dir)

        logger.info(
            f"Data pipeline ready: {collection_name} | "
            f"embeddings={embedding_provider} | processor={processor_type.value}"
        )

    def ingest_arxiv_search(
        self,
        query: str,
        max_results: int = 10,
        sort_by: str = "relevance",
        delay_seconds: float = 2.0,
    ) -> IngestionStats:
        """Search ArXiv and ingest multiple papers.

        Args:
            query: Search query (e.g., "transformer models", "RAG retrieval")
            max_results: Maximum number of papers to download
            sort_by: "relevance", "submitted", or "updated"
            delay_seconds: Delay between processing papers (avoid rate limits)

        Returns:
            IngestionStats with processing results
        """
        logger.info(f"Searching ArXiv: '{query}' (max {max_results} papers)")

        stats = IngestionStats(queries_used=[query])

        # Search for papers
        papers = self.arxiv_client.search(query, max_results=max_results, sort_by=sort_by)
        stats.papers_found = len(papers)

        if not papers:
            logger.warning(f"No papers found for query: {query}")
            return stats

        logger.info(f"Found {len(papers)} papers. Starting ingestion...")

        # Process each paper
        for i, paper in enumerate(papers, 1):
            try:
                logger.info(f"[{i}/{len(papers)}] Processing: {paper.title[:60]}...")

                # Download PDF
                pdf_path = self.arxiv_client.download_pdf(paper)
                stats.papers_downloaded += 1

                # Process PDF
                doc = self.pdf_processor.process(pdf_path)

                # Add metadata
                for chunk in doc.chunks:
                    chunk.metadata.update({
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "authors": ", ".join(paper.authors[:3]),  # First 3 authors
                        "categories": ", ".join(paper.categories),
                        "published": paper.published,
                    })

                # Store in vector database
                self.vector_store.add_chunks(doc.chunks)

                stats.papers_processed += 1
                stats.total_chunks += len(doc.chunks)

                logger.info(f"✓ Added {len(doc.chunks)} chunks from {paper.arxiv_id}")

                # Rate limiting
                if i < len(papers):
                    time.sleep(delay_seconds)

            except Exception as e:
                logger.error(f"✗ Failed to process {paper.arxiv_id}: {e}")
                stats.papers_failed.append(f"{paper.arxiv_id}: {str(e)}")
                continue

        # Summary
        logger.info(
            f"Ingestion complete: {stats.papers_processed}/{stats.papers_found} papers, "
            f"{stats.total_chunks} chunks added"
        )

        if stats.papers_failed:
            logger.warning(f"Failed papers: {len(stats.papers_failed)}")

        return stats

    def ingest_arxiv_paper(self, arxiv_id: str) -> ProcessedDocument:
        """Ingest a single paper from ArXiv by ID.

        Args:
            arxiv_id: ArXiv ID (e.g., "2312.10997")

        Returns:
            ProcessedDocument with metadata

        Raises:
            ValueError: If paper not found
        """
        logger.info(f"Ingesting ArXiv paper: {arxiv_id}")

        # Get paper metadata
        paper = self.arxiv_client.get_paper_by_id(arxiv_id)
        if not paper:
            raise ValueError(f"Paper not found: {arxiv_id}")

        # Download PDF
        pdf_path = self.arxiv_client.download_pdf(paper)

        # Process PDF
        doc = self.pdf_processor.process(pdf_path)

        # Add metadata to all chunks
        for chunk in doc.chunks:
            chunk.metadata.update({
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "authors": ", ".join(paper.authors[:3]),
                "categories": ", ".join(paper.categories),
                "published": paper.published,
            })

        # Store in vector database
        self.vector_store.add_chunks(doc.chunks)

        logger.info(f"✓ Added {len(doc.chunks)} chunks from {arxiv_id}")

        return doc

    def ingest_pdf(self, pdf_path: str, source_name: Optional[str] = None) -> ProcessedDocument:
        """Ingest a local PDF file.

        Args:
            pdf_path: Path to PDF file
            source_name: Optional source identifier (defaults to filename)

        Returns:
            ProcessedDocument
        """
        logger.info(f"Ingesting PDF: {pdf_path}")

        # Process PDF
        doc = self.pdf_processor.process(pdf_path)

        # Add metadata
        source = source_name or Path(pdf_path).stem
        for chunk in doc.chunks:
            chunk.metadata.update({
                "source": source,
                "pdf_path": pdf_path,
            })

        # Store in vector database
        self.vector_store.add_chunks(doc.chunks)

        logger.info(f"✓ Added {len(doc.chunks)} chunks from {pdf_path}")

        return doc

    def ingest_multiple_queries(
        self,
        queries: list[str],
        papers_per_query: int = 10,
        total_limit: Optional[int] = None,
        delay_seconds: float = 2.0,
    ) -> IngestionStats:
        """Search and ingest papers from multiple queries.

        Args:
            queries: List of search queries
            papers_per_query: Papers to fetch per query
            total_limit: Maximum total papers (None for no limit)
            delay_seconds: Delay between processing papers

        Returns:
            Combined IngestionStats from all queries
        """
        logger.info(f"Processing {len(queries)} queries...")

        combined_stats = IngestionStats()
        papers_processed = 0

        for query in queries:
            if total_limit and papers_processed >= total_limit:
                logger.info(f"Reached total limit of {total_limit} papers")
                break

            remaining = total_limit - papers_processed if total_limit else papers_per_query
            max_results = min(papers_per_query, remaining)

            stats = self.ingest_arxiv_search(
                query=query,
                max_results=max_results,
                delay_seconds=delay_seconds,
            )

            # Combine stats
            combined_stats.papers_found += stats.papers_found
            combined_stats.papers_downloaded += stats.papers_downloaded
            combined_stats.papers_processed += stats.papers_processed
            combined_stats.total_chunks += stats.total_chunks
            combined_stats.papers_failed.extend(stats.papers_failed)
            combined_stats.queries_used.append(query)

            papers_processed += stats.papers_processed

        logger.info(
            f"Multi-query ingestion complete: {combined_stats.papers_processed} papers, "
            f"{combined_stats.total_chunks} chunks"
        )

        return combined_stats

    def stats(self) -> dict:
        """Get current database statistics.

        Returns:
            Dictionary with collection info
        """
        return {
            "collection": self.collection_name,
            "chunks": self.vector_store.count(),
            "embedding_provider": self.vector_store.embedding_provider,
            "embedding_model": self.vector_store.embedding_model,
            "vector_size": self.vector_store.vector_size,
        }
