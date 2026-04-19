"""RAG Pipeline Module - Retrieval Augmented Generation for document Q&A.

Quick Start - Querying:
    from src.rag import RAGPipeline

    # Create pipeline
    rag = RAGPipeline(
        llm_provider="google",
        vector_store_mode="local",
        vector_store_path="./data/qdrant_ai",
        collection_name="ai_papers"
    )

    # Query
    response = rag.query("What is the main contribution?")
    print(response.answer)

Quick Start - Data Ingestion:
    from src.rag import DataIngestionPipeline

    # Build/update knowledge base
    data_pipeline = DataIngestionPipeline(
        collection_name="ai_papers",
        vector_store_path="./data/qdrant_ai"
    )

    # Search ArXiv and add papers
    stats = data_pipeline.ingest_arxiv_search("transformer models", max_results=20)

    # Add specific paper
    data_pipeline.ingest_arxiv_paper("2312.10997")

    # Add local PDF
    data_pipeline.ingest_pdf("./my_paper.pdf")

Components:
    - data_pipeline: Build/update knowledge base (separate from querying)
    - pipeline: RAG querying (retrieval + generation)
    - arxiv: Download papers from arXiv
    - pdf_pipeline: Process PDFs (MistralOCR or GLM-OCR)
    - vector_store: Qdrant-based similarity search
    - llm: Multi-provider LLM client
"""

from .arxiv import ArxivClient, Paper, download_paper, search_papers
from .data_pipeline import DataIngestionPipeline, IngestionStats
from .llm import LLMClient, LLMProvider, LLMResponse, create_llm, generate
from .pdf_pipeline import (
    DocumentChunk,
    GLMOCRProcessor,
    MistralOCRProcessor,
    PDFProcessor,
    ProcessedDocument,
    ProcessorType,
    get_processor,
    process_pdf,
)
from .pipeline import RAGPipeline, RAGResponse, create_rag_pipeline
from .vector_store import (
    QdrantVectorStore,
    SearchResult,
    build_ai_papers_db,
    create_vector_store,
    get_ai_papers_db,
    load_ai_papers_db,
)

__all__ = [
    # Data Ingestion Pipeline (separate from RAG querying)
    "DataIngestionPipeline",
    "IngestionStats",
    # RAG Query Pipeline
    "RAGPipeline",
    "RAGResponse",
    "create_rag_pipeline",
    # ArXiv
    "ArxivClient",
    "Paper",
    "search_papers",
    "download_paper",
    # PDF Processing
    "ProcessorType",
    "ProcessedDocument",
    "DocumentChunk",
    "PDFProcessor",
    "MistralOCRProcessor",
    "GLMOCRProcessor",
    "get_processor",
    "process_pdf",
    # Vector Store
    "QdrantVectorStore",
    "SearchResult",
    "create_vector_store",
    "load_ai_papers_db",
    "build_ai_papers_db",
    "get_ai_papers_db",
    # LLM
    "LLMClient",
    "LLMProvider",
    "LLMResponse",
    "create_llm",
    "generate",
]
