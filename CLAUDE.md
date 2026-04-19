# CLAUDE.md

## Commands

```bash
# Install dependencies
uv sync

# Install with dev dependencies
uv sync --dev

# Run notebooks
uv run jupyter lab notebooks/

# Run tests
uv run pytest tests/

# Format code (line length: 100)
uv run black src/ tests/
uv run isort src/ tests/

# Type check
uv run mypy src/

# Build AI papers database (takes ~1 hour for 100 papers)
uv run python scripts/build_ai_database.py --num-papers 50

# Install pre-commit hooks (optional, for contributors)
uv run pre-commit install
```

## Required Environment Variables

```bash
MISTRAL_API_KEY=...     # For MistralOCR PDF processing (default)
GOOGLE_API_KEY=...      # For Gemini LLM + embeddings (recommended)
OPENAI_API_KEY=...      # For GPT-4o LLM (optional)
ANTHROPIC_API_KEY=...   # For Claude LLM (optional)
```

**IMPORTANT:** At least one LLM key is required. GOOGLE_API_KEY is recommended as it provides both LLM and embeddings. MISTRAL_API_KEY is required for PDF processing (default), or use GLM-OCR locally.

## Code Style

- Use type hints for all function signatures
- Line length: 100 characters (enforced by Black)
- Python version: 3.11+ (check pyproject.toml)
- Notebooks must be runnable in sequence (01 → 02 → 03 → 04)
- Import from `src.rag` in notebooks: `from src.rag import RAGPipeline, create_rag_pipeline`
- Use loguru for logging, not print() statements in production code

## Architecture Decisions

- **PDF Processing**: Two backends available via `ProcessorType` enum:
  - `MISTRAL` (default, best quality, requires API key)
  - `GLM_OCR` (local OCR, requires Docker + Ollama + `ollama pull glm-ocr`)
- **Embeddings**: Two providers via `embedding_provider` parameter:
  - `google` (default, 768-dim, requires GOOGLE_API_KEY, best quality)
  - `fastembed` (local, 384-dim, no API needed, slower but free)
- **Vector Store**: Qdrant with three modes:
  - `memory` (ephemeral, fast, for testing)
  - `local` (persistent disk storage, for development)
  - `cloud` (requires QDRANT_URL + QDRANT_API_KEY)
- **LLM Client**: Multi-provider via `create_llm(provider="openai"|"anthropic"|"google")`

## Common Gotchas

- ArXiv papers download to `data/raw/papers/` - ensure directory exists
- Qdrant `mode="memory"` for testing, `mode="local"` for persistence
- GLM-OCR requires: `docker run -d --name ollama-server -p 11434:11434 ollama/ollama` then `ollama pull glm-ocr`
- Building AI database takes ~1 hour for 100 papers (depends on API rate limits)
- Mistral OCR API has rate limits - use delays between requests
- Google Gemini embeddings are async - don't call in tight loops
- Data files (PDFs, models) are gitignored - see .gitignore for exclusions

## Workshop Structure

| Hour | Notebook | Focus | Status |
|------|----------|-------|--------|
| 1 | `01_rag_pipeline_demo.ipynb` | RAG pipeline with PDF → Qdrant → LLM | ✅ Implemented |
| 2 | `02_rag_evaluation.ipynb` | Hallucination detection, retrieval evaluation | 🚧 Planned |
| 3 | `03_finetuning_qlora.ipynb` | QLoRA fine-tuning on Llama 3.1 8B | 🚧 Planned |
| 4 | `04_comparison_eval.ipynb` | RAG vs fine-tuned model comparison | 🚧 Planned |

## Constraints for New Features

**DO NOT:**
- Add new dependencies without updating `pyproject.toml`
- Create notebooks that break the sequential run order (01 → 02 → 03 → 04)
- Commit large files (models, PDFs, databases) - add to .gitignore
- Hard-code API keys - always use environment variables or .env
- Break existing RAG pipeline API - it's used in notebooks
- Add features that require GPU if workshop is CPU-only

**DO:**
- Follow existing patterns in `src/rag/` for consistency
- Add tests to `tests/` for new functionality
- Document new environment variables in this file
- Use `loguru` for logging, not print()
- Keep chunk size/overlap configurable (don't hard-code)
