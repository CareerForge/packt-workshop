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

# Format code
uv run black src/ tests/
uv run isort src/ tests/

# Type check
uv run mypy src/
```

## Required Environment Variables

```bash
MISTRAL_API_KEY=...     # For MistralOCR PDF processing
OPENAI_API_KEY=...      # For GPT-4o LLM
ANTHROPIC_API_KEY=...   # For Claude LLM
GOOGLE_API_KEY=...      # For Gemini LLM
```

At least one LLM key is required. MISTRAL_API_KEY is required for PDF processing (default), or use GLM-OCR locally.

## Code Style

- Use type hints for all function signatures
- Notebooks must be runnable in sequence (01 → 02 → 03 → 04)
- Import from `src.rag` in notebooks: `from src.rag import RAGPipeline, create_rag_pipeline`

## Architecture Decisions

- **PDF Processing**: Two backends available via `ProcessorType` enum:
  - `MISTRAL` (default, best quality, requires API)
  - `GLM_OCR` (local OCR, requires Docker + Ollama)
- **Vector Store**: Qdrant with FastEmbed for local embeddings
- **LLM Client**: Multi-provider via `create_llm(provider="openai"|"anthropic"|"google")`

## Common Gotchas

- ArXiv papers download to `data/raw/papers/` - ensure directory exists
- Qdrant `mode="memory"` for testing, `mode="local"` for persistence
- GLM-OCR requires: `docker run -d --name ollama-server -p 11434:11434 ollama/ollama`

## Workshop Structure

| Hour | Notebook | Focus |
|------|----------|-------|
| 1 | `01_rag_pipeline_demo.ipynb` | RAG pipeline with PDF → Qdrant → LLM |
| 2 | `02_rag_evaluation.ipynb` | Hallucination detection, retrieval evaluation |
| 3 | `03_finetuning_qlora.ipynb` | QLoRA fine-tuning on Llama 3.1 8B |
| 4 | `04_comparison_eval.ipynb` | RAG vs fine-tuned model comparison |
