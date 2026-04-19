# RAG & LLM Fine-tuning Workshop

A hands-on 4-hour workshop covering Retrieval-Augmented Generation (RAG), model fine-tuning, and evaluation pipelines for production AI applications.

## Workshop Overview

| Hour | Topic | Deliverable |
|------|-------|-------------|
| 1 | Build a RAG pipeline | Working RAG system with PDF processing → Qdrant → multi-provider LLM |
| 2 | Evaluate RAG failures | Evaluation framework identifying hallucinations, retrieval misses, context fragmentation |
| 3 | Fine-tune a small model | QLoRA/LoRA fine-tuned Llama 3.1 8B on domain data |
| 4 | Head-to-head evaluation | Comparative analysis of RAG vs. fine-tuned model with custom metrics |

## Learning Objectives

By the end of this workshop, participants will be able to:

- Build an end-to-end RAG pipeline from scratch
- Implement evaluation metrics for retrieval and generation quality
- Fine-tune open-source LLMs using parameter-efficient methods (LoRA/QLoRA)
- Design and run comparative evaluations between different AI approaches
- Build portfolio-ready projects demonstrating practical AI engineering skills

## Use Cases

### Use Case 1: ArXiv Paper Q&A

Build a RAG system for querying academic papers, with optional instruction-following fine-tuning.

**Datasets:**
- ArXiv papers (domain-specific selection)

## Repository Structure

```
packt-workshop/
├── README.md
├── CLAUDE.md                         # AI assistant context
├── pyproject.toml                    # Project config and dependencies (uv)
├── .gitignore
├── .pre-commit-config.yaml           # Pre-commit hooks (black, isort, ruff)
│
├── notebooks/
│   ├── 01_rag_pipeline_demo.ipynb    # ✅ RAG pipeline with PDF → Qdrant → LLM
│   ├── 02_rag_evaluation.ipynb       # 🚧 (planned) Evaluation metrics
│   ├── 03_finetuning_qlora.ipynb     # 🚧 (planned) QLoRA fine-tuning
│   └── 04_comparison_eval.ipynb      # 🚧 (planned) Comparative analysis
│
├── src/
│   ├── __init__.py
│   ├── rag/                          # Core RAG pipeline (2000+ lines)
│   │   ├── __init__.py               # Exports: RAGPipeline, create_rag_pipeline, etc.
│   │   ├── arxiv.py                  # ArXiv paper search and download
│   │   ├── llm.py                    # Multi-provider LLM client (OpenAI, Anthropic, Google)
│   │   ├── pdf_pipeline.py           # PDF processing (MistralOCR, GLM-OCR)
│   │   ├── pipeline.py               # Complete RAG pipeline orchestration
│   │   └── vector_store.py           # Qdrant vector store with Google/FastEmbed
│   ├── evaluation/                   # 🚧 Metrics and evaluation (planned)
│   └── observability/                # 🚧 Logging and monitoring (planned)
│
├── scripts/
│   └── build_ai_database.py          # CLI tool to build AI papers database
│
├── data/
│   ├── raw/papers/                   # Downloaded ArXiv PDFs (gitignored)
│   └── qdrant_ai/                    # Pre-built vector database (gitignored)
│
└── tests/
    ├── __init__.py
    └── test_rag_pipeline.py          # RAG pipeline unit tests
```

## Key Components Covered

1. **PDF Processing** - MistralOCR (cloud, best quality) or GLM-OCR (local, requires Docker)
2. **Embeddings** - Google Gemini (768-dim, recommended) or FastEmbed (384-dim, local)
3. **Vector Store** - Qdrant with memory/local/cloud modes
4. **LLM Integration** - Multi-provider support (OpenAI GPT-4o, Anthropic Claude, Google Gemini)
5. **ArXiv Integration** - Built-in paper search and download
6. **RAG Pipeline** - Complete orchestration with `RAGPipeline` class and helper functions

## Prerequisites

- Python 3.10+
- Basic understanding of transformers and LLMs
- GPU access recommended (Colab, RunPod, or local)

## API Keys Required

Set these environment variables (or use a `.env` file):

```bash
MISTRAL_API_KEY=...     # For MistralOCR PDF processing (default)
OPENAI_API_KEY=...      # For GPT-4o LLM
ANTHROPIC_API_KEY=...   # For Claude LLM
GOOGLE_API_KEY=...      # For Gemini LLM
```

At least one LLM key is required. For PDF processing, use MistralOCR (API) or GLM-OCR (local with Docker).

## Getting Started

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/CareerForge/packt-workshop.git
cd packt-workshop

# Install dependencies with uv
uv sync

# Or install with dev dependencies (includes pytest, black, isort, mypy)
uv sync --dev

# (Optional) Set up pre-commit hooks
uv run pre-commit install
```

### 2. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Required for embeddings and LLM (recommended)
GOOGLE_API_KEY=your_google_api_key_here

# Required for PDF processing (default method)
MISTRAL_API_KEY=your_mistral_api_key_here

# Optional: Additional LLM providers
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

### 3. Build or Download Pre-Built Database

**Option A: Use Pre-Built Database** (Recommended for workshop)
- Download from [TBD] and extract to `data/qdrant_ai/`

**Option B: Build Your Own Database**
```bash
# Build database with 50 papers (~30 minutes)
uv run python scripts/build_ai_database.py --num-papers 50

# Or build full 100 papers database (~1 hour)
uv run python scripts/build_ai_database.py --num-papers 100
```

### 4. Run Notebooks

```bash
# Launch Jupyter Lab
uv run jupyter lab notebooks/

# Run notebooks in order: 01 → 02 → 03 → 04
```

### 5. Run Tests

```bash
# Run all tests
uv run pytest tests/

# Run with verbose output
uv run pytest -v tests/

# Run specific test file
uv run pytest tests/test_rag_pipeline.py
```

## Troubleshooting

### Common Issues

**Issue: `MISTRAL_API_KEY not found`**
- Solution: Create a `.env` file with `MISTRAL_API_KEY=...` or use GLM-OCR locally

**Issue: `GOOGLE_API_KEY not found`**
- Solution: Get API key from [Google AI Studio](https://aistudio.google.com/apikey)
- Alternative: Use FastEmbed (no API key needed) with `embedding_provider="fastembed"`

**Issue: GLM-OCR not working**
- Solution: Start Ollama server and pull model:
  ```bash
  docker run -d --name ollama-server -p 11434:11434 ollama/ollama
  docker exec -it ollama-server ollama pull glm-ocr
  ```

**Issue: Notebook can't import from `src.rag`**
- Solution: Run notebooks with `uv run jupyter lab` (not plain `jupyter lab`)

**Issue: Qdrant collection not found**
- Solution: Build the AI database first with `scripts/build_ai_database.py`

**Issue: Out of memory during fine-tuning**
- Solution: Use QLoRA with smaller batch size, or use cloud GPU (Colab Pro, RunPod)

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run formatters: `uv run black src/ tests/ && uv run isort src/ tests/`
4. Run tests: `uv run pytest tests/`
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

See `CLAUDE.md` for architectural constraints and development guidelines.

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contributors

- Packt Workshop Team
- [CareerForge](https://github.com/CareerForge)
