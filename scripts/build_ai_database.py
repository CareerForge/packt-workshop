#!/usr/bin/env python3
"""CLI wrapper to build/update AI papers database using DataIngestionPipeline.

Usage:
    # Build initial database with default AI queries
    uv run python scripts/build_ai_database.py --num-papers 50

    # Search specific topics
    uv run python scripts/build_ai_database.py --query "transformer models" --num-papers 20

    # Use local OCR instead of Mistral API
    uv run python scripts/build_ai_database.py --processor glm --num-papers 10
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag import DataIngestionPipeline
from src.rag.pdf_pipeline import ProcessorType

# Default AI research queries
DEFAULT_QUERIES = [
    "artificial intelligence deep learning",
    "large language models",
    "computer vision CNN",
    "natural language processing transformer",
    "reinforcement learning",
    "generative AI diffusion models",
    "retrieval augmented generation RAG",
    "multimodal learning",
    "neural architecture search",
    "few-shot learning meta-learning",
]


def main():
    parser = argparse.ArgumentParser(
        description="Build/update AI papers database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--num-papers",
        type=int,
        default=100,
        help="Total number of papers to download (default: 100)",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single search query (if not specified, uses default AI topics)",
    )
    parser.add_argument(
        "--papers-per-query",
        type=int,
        default=10,
        help="Papers per query when using default queries (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/qdrant_ai",
        help="Output directory (default: ./data/qdrant_ai)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="ai_papers",
        help="Collection name (default: ai_papers)",
    )
    parser.add_argument(
        "--processor",
        type=str,
        choices=["mistral", "glm"],
        default="mistral",
        help="PDF processor: mistral (cloud API) or glm (local OCR) (default: mistral)",
    )
    parser.add_argument(
        "--embedding",
        type=str,
        choices=["google", "fastembed"],
        default="google",
        help="Embedding provider: google (768-dim) or fastembed (384-dim) (default: google)",
    )

    args = parser.parse_args()

    # Initialize pipeline
    print(f"Initializing Data Ingestion Pipeline...")
    print(f"  Collection: {args.collection}")
    print(f"  Output: {args.output_dir}")
    print(f"  Embeddings: {args.embedding}")
    print(f"  Processor: {args.processor}")
    print()

    pipeline = DataIngestionPipeline(
        collection_name=args.collection,
        vector_store_path=args.output_dir,
        vector_store_mode="local",
        embedding_provider=args.embedding,
        processor_type=ProcessorType(args.processor.upper()),
    )

    # Ingest papers
    if args.query:
        # Single query mode
        print(f"Searching ArXiv: '{args.query}'")
        stats = pipeline.ingest_arxiv_search(
            query=args.query,
            max_results=args.num_papers,
            sort_by="relevance",
        )
    else:
        # Multiple queries mode
        print(f"Using {len(DEFAULT_QUERIES)} default AI research queries")
        print(f"Target: {args.num_papers} papers ({args.papers_per_query} per query)")
        print()
        stats = pipeline.ingest_multiple_queries(
            queries=DEFAULT_QUERIES,
            papers_per_query=args.papers_per_query,
            total_limit=args.num_papers,
        )

    # Print summary
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Papers found:     {stats.papers_found}")
    print(f"Papers processed: {stats.papers_processed}")
    print(f"Total chunks:     {stats.total_chunks}")
    print(f"Failed:           {len(stats.papers_failed)}")

    if stats.queries_used:
        print(f"\nQueries used: {len(stats.queries_used)}")
        for q in stats.queries_used[:5]:
            print(f"  - {q}")

    if stats.papers_failed:
        print(f"\nFailed papers:")
        for fail in stats.papers_failed[:5]:
            print(f"  - {fail}")

    # Database stats
    db_stats = pipeline.stats()
    print(f"\nDatabase: {db_stats['chunks']} total chunks in '{db_stats['collection']}'")
    print("=" * 60)

    # Exit with error if too many failures
    failure_rate = len(stats.papers_failed) / max(stats.papers_found, 1)
    if failure_rate > 0.5:
        print(f"\n⚠️  Warning: High failure rate: {failure_rate:.1%}")
        sys.exit(1)

    print("\n✓ Database ready!")
    sys.exit(0)


if __name__ == "__main__":
    main()
