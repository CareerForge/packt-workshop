#!/usr/bin/env python3
"""CLI wrapper to build AI papers database.

Uses the build_ai_papers_db() function from src.rag.vector_store.

Usage:
    uv run python scripts/build_ai_database.py
    uv run python scripts/build_ai_database.py --num-papers 50
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag import build_ai_papers_db


def main():
    parser = argparse.ArgumentParser(description="Build AI papers Qdrant database")
    parser.add_argument(
        "--num-papers",
        type=int,
        default=100,
        help="Number of papers to download (default: 100)",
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
        help="PDF processor (default: mistral)",
    )

    args = parser.parse_args()

    stats = build_ai_papers_db(
        num_papers=args.num_papers,
        path=args.output_dir,
        collection_name=args.collection,
        processor_type=args.processor,
    )

    # Exit with error if too many failures
    failure_rate = len(stats["papers_failed"]) / max(stats["papers_found"], 1)
    if failure_rate > 0.5:
        print(f"Warning: High failure rate: {failure_rate:.1%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
