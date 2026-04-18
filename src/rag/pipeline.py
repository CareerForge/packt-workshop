"""RAG Pipeline - Orchestrates the full retrieval-augmented generation flow.

Components:
1. Document ingestion (PDF → chunks → embeddings → vector store)
2. Retrieval (query → similar chunks)
3. Generation (context + query → LLM → answer)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from .arxiv import ArxivClient, Paper
from .llm import LLMClient, LLMProvider, LLMResponse
from .pdf_pipeline import DocumentChunk, ProcessedDocument, ProcessorType, get_processor
from .vector_store import QdrantVectorStore, SearchResult


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""

    answer: str
    sources: list[SearchResult]
    llm_response: LLMResponse
    query: str


DEFAULT_SYSTEM_PROMPT = """You are a helpful research assistant. Answer questions based on the provided context.

Rules:
1. Only use information from the provided context
2. If the context doesn't contain enough information, say so
3. Cite specific parts of the context when relevant
4. Be concise but thorough"""

RAG_PROMPT_TEMPLATE = """Context:
{context}

---

Question: {question}

Please provide a comprehensive answer based on the context above."""


class RAGPipeline:
    """Complete RAG pipeline for document Q&A.

    Usage:
        # Initialize
        rag = RAGPipeline()

        # Ingest documents
        rag.ingest_pdf("paper.pdf")
        rag.ingest_arxiv("2312.10997")

        # Query
        response = rag.query("What is RAG?")
        print(response.answer)
    """

    def __init__(
        self,
        collection_name: str = "documents",
        vector_store_mode: str = "memory",
        vector_store_path: str = "./data/qdrant",
        llm_provider: str = "openai",
        llm_model: Optional[str] = None,
        pdf_processor: ProcessorType = ProcessorType.MISTRAL,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        retrieval_limit: int = 5,
    ):
        """Initialize RAG pipeline.

        Args:
            collection_name: Name for the vector collection
            vector_store_mode: "memory", "local", or "cloud"
            vector_store_path: Path for local vector store
            llm_provider: "openai", "anthropic", or "google"
            llm_model: Specific model (uses provider default if None)
            pdf_processor: MISTRAL (default) or GLM_OCR (local)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            retrieval_limit: Number of chunks to retrieve per query
        """
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_limit = retrieval_limit

        # Initialize components
        logger.info("Initializing RAG pipeline...")

        # Vector store
        self.vector_store = QdrantVectorStore(
            collection_name=collection_name,
            path=vector_store_path if vector_store_mode == "local" else None,
        )

        # PDF processor
        self.pdf_processor = get_processor(
            pdf_processor,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # LLM client
        self.llm = LLMClient(
            provider=LLMProvider(llm_provider),
            model=llm_model,
        )

        # ArXiv client
        self.arxiv = ArxivClient()

        # Track ingested documents
        self.documents: dict[str, ProcessedDocument] = {}

        logger.info(
            f"RAG pipeline ready: vector_store={vector_store_mode}, "
            f"llm={llm_provider}/{llm_model or 'default'}"
        )

    def ingest_pdf(self, pdf_path: str) -> ProcessedDocument:
        """Ingest a PDF document.

        Args:
            pdf_path: Path to PDF file

        Returns:
            ProcessedDocument with extracted content
        """
        logger.info(f"Ingesting PDF: {pdf_path}")

        # Process PDF
        doc = self.pdf_processor.process(pdf_path)

        # Add chunks to vector store
        self.vector_store.add_chunks(doc.chunks)

        # Track document
        self.documents[doc.doc_hash] = doc

        logger.info(f"Ingested {len(doc.chunks)} chunks from {pdf_path}")
        return doc

    def ingest_arxiv(self, arxiv_id: str) -> ProcessedDocument:
        """Ingest a paper from arXiv.

        Args:
            arxiv_id: arXiv ID (e.g., "2312.10997")

        Returns:
            ProcessedDocument with extracted content
        """
        logger.info(f"Ingesting arXiv paper: {arxiv_id}")

        # Get paper metadata
        paper = self.arxiv.get_paper_by_id(arxiv_id)
        if not paper:
            raise ValueError(f"Paper not found: {arxiv_id}")

        # Download PDF
        pdf_path = self.arxiv.download_pdf(paper)

        # Process and ingest
        doc = self.ingest_pdf(pdf_path)

        # Add paper metadata
        doc.metadata.update(
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "authors": paper.authors,
                "abstract": paper.abstract,
            }
        )

        return doc

    def ingest_text(self, text: str, source: str = "manual") -> int:
        """Ingest raw text.

        Args:
            text: Text content to ingest
            source: Source identifier

        Returns:
            Number of chunks added
        """
        # Simple chunking
        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        content=chunk_text,
                        chunk_id=f"{source}_{chunk_idx}",
                        metadata={"source": source},
                    )
                )
                chunk_idx += 1

            start = end - self.chunk_overlap

        return self.vector_store.add_chunks(chunks)

    def retrieve(self, query: str, limit: Optional[int] = None) -> list[SearchResult]:
        """Retrieve relevant context for a query.

        Args:
            query: Search query
            limit: Number of results (uses default if None)

        Returns:
            List of SearchResult objects
        """
        limit = limit or self.retrieval_limit
        return self.vector_store.search(query, limit=limit)

    def query(
        self,
        question: str,
        system_prompt: Optional[str] = None,
        retrieval_limit: Optional[int] = None,
        temperature: float = 0.7,
    ) -> RAGResponse:
        """Query the RAG pipeline.

        Args:
            question: User question
            system_prompt: Custom system prompt (uses default if None)
            retrieval_limit: Number of chunks to retrieve
            temperature: LLM temperature

        Returns:
            RAGResponse with answer and sources
        """
        logger.info(f"Query: {question[:100]}...")

        # Retrieve relevant context
        sources = self.retrieve(question, limit=retrieval_limit)

        if not sources:
            return RAGResponse(
                answer="I couldn't find any relevant information to answer this question.",
                sources=[],
                llm_response=LLMResponse(
                    content="", model=self.llm.model, provider=self.llm.provider
                ),
                query=question,
            )

        # Build context
        context = "\n\n---\n\n".join([s.content for s in sources])

        # Build prompt
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

        # Generate answer
        llm_response = self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            temperature=temperature,
        )

        logger.info(f"Generated answer ({llm_response.output_tokens} tokens)")

        return RAGResponse(
            answer=llm_response.content,
            sources=sources,
            llm_response=llm_response,
            query=question,
        )

    async def aquery(
        self,
        question: str,
        system_prompt: Optional[str] = None,
        retrieval_limit: Optional[int] = None,
        temperature: float = 0.7,
    ) -> RAGResponse:
        """Async version of query."""
        sources = self.retrieve(question, limit=retrieval_limit)

        if not sources:
            return RAGResponse(
                answer="I couldn't find any relevant information to answer this question.",
                sources=[],
                llm_response=LLMResponse(
                    content="", model=self.llm.model, provider=self.llm.provider
                ),
                query=question,
            )

        context = "\n\n---\n\n".join([s.content for s in sources])
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

        llm_response = await self.llm.agenerate(
            prompt=prompt,
            system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            temperature=temperature,
        )

        return RAGResponse(
            answer=llm_response.content,
            sources=sources,
            llm_response=llm_response,
            query=question,
        )

    def search_and_ingest_arxiv(
        self,
        search_query: str,
        max_papers: int = 5,
    ) -> list[ProcessedDocument]:
        """Search arXiv and ingest matching papers.

        Args:
            search_query: arXiv search query
            max_papers: Maximum papers to ingest

        Returns:
            List of ProcessedDocuments
        """
        logger.info(f"Searching arXiv: {search_query}")

        papers = self.arxiv.search(search_query, max_results=max_papers)
        docs = []

        for paper in papers:
            try:
                doc = self.ingest_arxiv(paper.arxiv_id)
                docs.append(doc)
            except Exception as e:
                logger.warning(f"Failed to ingest {paper.arxiv_id}: {e}")

        logger.info(f"Ingested {len(docs)} papers")
        return docs

    def stats(self) -> dict:
        """Get pipeline statistics."""
        return {
            "documents": len(self.documents),
            "chunks": self.vector_store.count(),
            "collection": self.collection_name,
            "llm_provider": self.llm.provider.value,
            "llm_model": self.llm.model,
        }


# Convenience function
def create_rag_pipeline(
    llm_provider: str = "openai",
    llm_model: Optional[str] = None,
    vector_store_mode: str = "memory",
) -> RAGPipeline:
    """Create a RAG pipeline with common defaults.

    Args:
        llm_provider: "openai", "anthropic", or "google"
        llm_model: Specific model name
        vector_store_mode: "memory" (ephemeral) or "local" (persistent)

    Returns:
        Configured RAGPipeline
    """
    return RAGPipeline(
        llm_provider=llm_provider,
        llm_model=llm_model,
        vector_store_mode=vector_store_mode,
    )
