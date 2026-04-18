"""PDF processing pipeline with multiple backend options.

Supports:
- MistralOCR (default): Best quality, handles tables/images, cloud API
- GLM-OCR (optional): Local OCR via Ollama, good for complex documents
"""

import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from loguru import logger


class ProcessorType(str, Enum):
    """PDF processor backend types."""

    MISTRAL = "mistral"  # Best quality, cloud API (default)
    GLM_OCR = "glm_ocr"  # Local OCR via Ollama, good for complex documents


@dataclass
class DocumentChunk:
    """A chunk of document content."""

    content: str
    metadata: dict = field(default_factory=dict)
    chunk_id: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None


@dataclass
class ProcessedDocument:
    """Result of processing a PDF."""

    source: str
    full_text: str
    markdown: str
    chunks: list[DocumentChunk]
    page_count: int
    doc_hash: str
    metadata: dict = field(default_factory=dict)


class PDFProcessor(ABC):
    """Abstract base class for PDF processors."""

    @abstractmethod
    def process(self, pdf_path: str) -> ProcessedDocument:
        """Process a PDF file and return structured content."""
        pass

    def _compute_hash(self, pdf_path: str) -> str:
        """Compute SHA256 hash of PDF file."""
        hasher = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def _chunk_text(self, text: str, source: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[DocumentChunk]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(text):
            end = start + chunk_size

            # Try to break at sentence boundary
            if end < len(text):
                for punct in [".", "!", "?", "\n\n"]:
                    last_punct = text[max(start, end - 100) : end].rfind(punct)
                    if last_punct != -1:
                        end = max(start, end - 100) + last_punct + 1
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        content=chunk_text,
                        chunk_id=f"{source}_{chunk_idx}",
                        metadata={"source": source, "chunk_index": chunk_idx},
                    )
                )
                chunk_idx += 1

            start = end - chunk_overlap

        return chunks


class MistralOCRProcessor(PDFProcessor):
    """PDF processor using Mistral OCR API.

    Best for:
    - Documents with tables and complex layouts
    - High-quality text extraction
    - Documents with embedded images

    Requires:
    - MISTRAL_API_KEY environment variable
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        include_images: bool = True,
    ):
        """Initialize Mistral OCR processor.

        Args:
            api_key: Mistral API key (uses env var if None)
            chunk_size: Target size for text chunks
            chunk_overlap: Overlap between chunks
            include_images: Whether to include base64 images in markdown
        """
        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            raise ValueError("MISTRAL_API_KEY not found. Set environment variable or pass api_key.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.include_images = include_images

    def _replace_images_in_markdown(self, markdown_str: str, images_dict: dict) -> str:
        """Replace image placeholders with base64 data."""
        for img_name, base64_str in images_dict.items():
            markdown_str = markdown_str.replace(
                f"![{img_name}]({img_name})", f"![{img_name}]({base64_str})"
            )
        return markdown_str

    def process(self, pdf_path: str) -> ProcessedDocument:
        """Process PDF using Mistral OCR.

        Args:
            pdf_path: Path to PDF file

        Returns:
            ProcessedDocument with extracted content
        """
        try:
            from mistralai.client import Mistral
            from mistralai.client.models import DocumentURLChunk
        except ImportError:
            raise ImportError("mistralai not installed. Run: pip install mistralai")

        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Processing with Mistral OCR: {pdf_path}")

        client = Mistral(api_key=self.api_key)

        # Upload file to Mistral
        with open(pdf_path, "rb") as f:
            uploaded_file = client.files.upload(
                file={
                    "file_name": path.stem,
                    "content": f.read(),
                },
                purpose="ocr",
            )

        # Get signed URL
        signed_url = client.files.get_signed_url(file_id=uploaded_file.id, expiry=1)

        # Process with OCR
        pdf_response = client.ocr.process(
            document=DocumentURLChunk(document_url=signed_url.url),
            model="mistral-ocr-latest",
            include_image_base64=self.include_images,
        )

        # Combine pages into markdown
        markdowns = []
        for page in pdf_response.pages:
            page_md = page.markdown
            if self.include_images:
                image_data = {img.id: img.image_base64 for img in page.images}
                page_md = self._replace_images_in_markdown(page_md, image_data)
            markdowns.append(page_md)

        markdown = "\n\n---\n\n".join(markdowns)
        page_count = len(pdf_response.pages)

        # Extract plain text (remove markdown formatting for chunking)
        import re
        full_text = re.sub(r"!\[.*?\]\(.*?\)", "", markdown)  # Remove images
        full_text = re.sub(r"#+\s*", "", full_text)
        full_text = re.sub(r"\*+", "", full_text)
        full_text = re.sub(r"`+", "", full_text)
        full_text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", full_text)
        full_text = re.sub(r"---", "", full_text)
        full_text = re.sub(r"\s+", " ", full_text).strip()

        # Create chunks
        chunks = self._chunk_text(full_text, path.stem, self.chunk_size, self.chunk_overlap)

        logger.info(f"Extracted {len(chunks)} chunks from {page_count} pages")

        return ProcessedDocument(
            source=str(path),
            full_text=full_text,
            markdown=markdown,
            chunks=chunks,
            page_count=page_count,
            doc_hash=self._compute_hash(pdf_path),
            metadata={"processor": "mistral", "filename": path.name},
        )


class GLMOCRProcessor(PDFProcessor):
    """PDF processor using GLM-OCR via Ollama.

    Best for:
    - Complex documents with tables, formulas
    - Scanned PDFs
    - Local processing without cloud APIs

    Requires:
    - Docker with Ollama running
    - GLM-OCR model pulled: `ollama pull glm-ocr`
    """

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "glm-ocr",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        max_dimension: int = 1024,
    ):
        """Initialize GLM-OCR processor.

        Args:
            ollama_host: Ollama server URL
            model: Model name (default: glm-ocr or glm-ocr-optimized)
            chunk_size: Target size for text chunks
            chunk_overlap: Overlap between chunks
            max_dimension: Max image dimension for processing
        """
        self.ollama_host = ollama_host
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_dimension = max_dimension

    def _pdf_to_images(self, pdf_path: str) -> list[str]:
        """Convert PDF pages to base64 images.

        Args:
            pdf_path: Path to PDF

        Returns:
            List of base64-encoded images
        """
        import base64
        from io import BytesIO

        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError("pdf2image not installed. Run: uv add pdf2image")

        from PIL import Image

        # Convert PDF to images at 150 DPI
        pil_images = convert_from_path(pdf_path, dpi=150)

        images = []
        for img in pil_images:
            # Resize if needed
            if max(img.size) > self.max_dimension:
                img.thumbnail((self.max_dimension, self.max_dimension), Image.Resampling.LANCZOS)

            # Convert to base64
            buffered = BytesIO()
            img.save(buffered, format="JPEG", quality=85)
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            images.append(img_b64)

        return images

    def _ocr_image(self, image_b64: str) -> str:
        """Run OCR on a single image using Ollama."""
        try:
            import ollama

            response = ollama.generate(
                model=self.model,
                prompt="Text recognition:",
                images=[image_b64],
                stream=False,
            )
            return response["response"]
        except Exception as e:
            logger.error(f"GLM-OCR failed: {e}")
            raise

    def process(self, pdf_path: str) -> ProcessedDocument:
        """Process PDF using GLM-OCR.

        Args:
            pdf_path: Path to PDF file

        Returns:
            ProcessedDocument with extracted content
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Processing with GLM-OCR: {pdf_path}")

        # Convert PDF to images
        images = self._pdf_to_images(pdf_path)
        page_count = len(images)

        # OCR each page
        page_texts = []
        for i, img in enumerate(images):
            logger.info(f"OCR page {i + 1}/{page_count}...")
            text = self._ocr_image(img)
            page_texts.append(text)

        # Combine results
        markdown = "\n\n---\n\n".join(page_texts)
        full_text = " ".join(page_texts)

        # Create chunks
        chunks = self._chunk_text(full_text, path.stem, self.chunk_size, self.chunk_overlap)

        return ProcessedDocument(
            source=str(path),
            full_text=full_text,
            markdown=markdown,
            chunks=chunks,
            page_count=page_count,
            doc_hash=self._compute_hash(pdf_path),
            metadata={"processor": "glm_ocr", "filename": path.name},
        )


def get_processor(
    processor_type: ProcessorType = ProcessorType.MISTRAL,
    **kwargs,
) -> PDFProcessor:
    """Factory function to get a PDF processor.

    Args:
        processor_type: Type of processor to use (MISTRAL or GLM_OCR)
        **kwargs: Additional arguments for the processor

    Returns:
        PDFProcessor instance
    """
    if processor_type == ProcessorType.MISTRAL:
        return MistralOCRProcessor(**kwargs)
    elif processor_type == ProcessorType.GLM_OCR:
        return GLMOCRProcessor(**kwargs)
    else:
        raise ValueError(f"Unknown processor type: {processor_type}")


# Convenience function
def process_pdf(
    pdf_path: str,
    processor_type: ProcessorType = ProcessorType.MISTRAL,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    **kwargs,
) -> ProcessedDocument:
    """Process a PDF file.

    Args:
        pdf_path: Path to PDF file
        processor_type: Which processor to use (default: MISTRAL)
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        **kwargs: Additional processor-specific arguments

    Returns:
        ProcessedDocument with extracted content

    Examples:
        # Default (Mistral OCR - best quality, cloud API)
        doc = process_pdf("paper.pdf")

        # Local OCR via Ollama (requires Docker/Ollama with glm-ocr model)
        doc = process_pdf("paper.pdf", processor_type=ProcessorType.GLM_OCR)
    """
    processor = get_processor(
        processor_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        **kwargs,
    )
    return processor.process(pdf_path)
