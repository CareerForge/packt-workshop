"""RAG Pipeline Module - Retrieval Augmented Generation for document Q&A.

Quick Start:
    from src.rag import RAGPipeline

    # Create pipeline
    rag = RAGPipeline(llm_provider="openai")

    # Ingest documents
    rag.ingest_pdf("document.pdf")
    rag.ingest_arxiv("2312.10997")

    # Query
    response = rag.query("What is the main contribution?")
    print(response.answer)

Components:
    - arxiv: Download papers from arXiv
    - pdf_pipeline: Process PDFs (MistralOCR or GLM-OCR)
    - vector_store: Qdrant-based similarity search
    - llm: Multi-provider LLM client
    - pipeline: Main RAG orchestration
"""

from .arxiv import ArxivClient, Paper, download_paper, search_papers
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
    create_vector_store,
    load_ai_papers_db,
    build_ai_papers_db,
    get_ai_papers_db,
)

__all__ = [
    # Main pipeline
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
