"""Simple arXiv client for downloading papers."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import arxiv
import requests
from loguru import logger


@dataclass
class Paper:
    """Represents an arXiv paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str
    pdf_url: str
    pdf_path: Optional[str] = None


class ArxivClient:
    """Simple client for searching and downloading arXiv papers."""

    def __init__(self, download_dir: str = "data/raw/papers"):
        """Initialize arXiv client.

        Args:
            download_dir: Directory to save downloaded PDFs
        """
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.client = arxiv.Client(
            page_size=100,
            delay_seconds=3,  # Required by arXiv API
            num_retries=3,
        )

    def search(
        self,
        query: str,
        max_results: int = 10,
        sort_by: str = "submitted",
    ) -> list[Paper]:
        """Search arXiv for papers.

        Args:
            query: Search query (e.g., "RAG retrieval augmented generation")
            max_results: Maximum number of results
            sort_by: Sort criterion ("submitted", "relevance", "updated")

        Returns:
            List of Paper objects
        """
        sort_map = {
            "submitted": arxiv.SortCriterion.SubmittedDate,
            "relevance": arxiv.SortCriterion.Relevance,
            "updated": arxiv.SortCriterion.LastUpdatedDate,
        }

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sort_map.get(sort_by, arxiv.SortCriterion.SubmittedDate),
        )

        papers = []
        for result in self.client.results(search):
            arxiv_id = result.entry_id.split("/")[-1]
            # Remove version suffix
            if "v" in arxiv_id:
                arxiv_id = arxiv_id.rsplit("v", 1)[0]

            paper = Paper(
                arxiv_id=arxiv_id,
                title=result.title.replace("\n", " "),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " "),
                categories=list(result.categories),
                published=result.published.isoformat(),
                pdf_url=result.pdf_url,
            )
            papers.append(paper)

        logger.info(f"Found {len(papers)} papers for query: '{query}'")
        return papers

    def download_pdf(self, paper: Paper) -> str:
        """Download PDF for a paper.

        Args:
            paper: Paper object

        Returns:
            Path to downloaded PDF
        """
        filename = f"{paper.arxiv_id.replace('.', '_').replace('/', '_')}.pdf"
        filepath = self.download_dir / filename

        if filepath.exists():
            logger.debug(f"PDF already exists: {filepath}")
            paper.pdf_path = str(filepath)
            return str(filepath)

        logger.info(f"Downloading: {paper.title[:50]}...")

        response = requests.get(paper.pdf_url, timeout=60)
        response.raise_for_status()

        filepath.write_bytes(response.content)
        paper.pdf_path = str(filepath)

        logger.info(f"Downloaded: {filepath}")
        return str(filepath)

    def get_paper_by_id(self, arxiv_id: str) -> Optional[Paper]:
        """Get a specific paper by arXiv ID.

        Args:
            arxiv_id: arXiv ID (e.g., "2312.10997" or "arxiv:2312.10997")

        Returns:
            Paper object or None
        """
        # Normalize ID
        arxiv_id = arxiv_id.replace("arxiv:", "").strip()

        search = arxiv.Search(id_list=[arxiv_id])

        try:
            result = next(self.client.results(search), None)
            if not result:
                return None

            return Paper(
                arxiv_id=arxiv_id,
                title=result.title.replace("\n", " "),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " "),
                categories=list(result.categories),
                published=result.published.isoformat(),
                pdf_url=result.pdf_url,
            )
        except Exception as e:
            logger.error(f"Failed to fetch paper {arxiv_id}: {e}")
            return None


# Convenience functions
def search_papers(query: str, max_results: int = 10) -> list[Paper]:
    """Search arXiv for papers."""
    client = ArxivClient()
    return client.search(query, max_results)


def download_paper(arxiv_id: str, download_dir: str = "data/raw/papers") -> Optional[str]:
    """Download a paper by arXiv ID."""
    client = ArxivClient(download_dir)
    paper = client.get_paper_by_id(arxiv_id)
    if paper:
        return client.download_pdf(paper)
    return None
