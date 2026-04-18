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
├── CLAUDE.md                    # AI assistant context
├── pyproject.toml               # Project config and dependencies (uv)
├── .gitignore
│
├── notebooks/
│   ├── 01_rag_pipeline_demo.ipynb   # RAG pipeline with PDF → Qdrant → LLM
│   ├── 02_rag_evaluation.ipynb      # (planned)
│   ├── 03_finetuning_qlora.ipynb    # (planned)
│   └── 04_comparison_eval.ipynb     # (planned)
│
├── src/
│   ├── __init__.py
│   ├── rag/                     # Core RAG pipeline components
│   │   ├── arxiv.py             # ArXiv paper search and download
│   │   ├── llm.py               # Multi-provider LLM client (OpenAI, Anthropic, Google)
│   │   ├── pdf_pipeline.py      # PDF processing (MistralOCR, GLM-OCR)
│   │   ├── pipeline.py          # Complete RAG pipeline orchestration
│   │   └── vector_store.py      # Qdrant vector store integration
│   ├── chunking/                # Text chunking strategies (planned)
│   ├── embedding/               # Embedding models (planned)
│   └── evaluation/              # Metrics and evaluation (planned)
│
├── data/
│   └── raw/papers/              # Downloaded ArXiv papers
│
└── tests/
    └── __init__.py
```

## Key Components Covered

1. **PDF Processing** - MistralOCR (best quality), GLM-OCR (local)
2. **Vector Store** - Qdrant with FastEmbed for local embeddings
3. **LLM Integration** - Multi-provider support (OpenAI, Anthropic, Google)
4. **ArXiv Integration** - Built-in paper search and download
5. **RAG Pipeline** - Complete orchestration with `create_rag_pipeline()`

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

```bash
# Clone the repository
git clone https://github.com/CareerForge/packt-workshop.git
cd packt-workshop

# Install dependencies with uv
uv sync

# Or install with dev dependencies
uv sync --dev

# Run notebooks
uv run jupyter lab notebooks/

# Run tests
uv run pytest tests/
```

## License

MIT License - See [LICENSE](LICENSE) for details.

## Contributors

- Packt Workshop Team
