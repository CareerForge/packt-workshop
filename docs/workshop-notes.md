# Workshop Planning Notes

## Constraints

- **Duration:** 4 hours
- **Format:** Hands-on (attracts larger audience)
- **Deliverables:** Two portfolio-ready projects

---

## Core Ideas

### 1. Post-training: Fine-tuning/RL a Language Model
- Step-by-step guide
- Evaluation framework

### 2. Retrieval: From RAG to Agentic Retrieval to Agent Memory
- Progressive complexity
- Real-world applications

### 3. Building Eval and Observability Pipeline
- Production AI applications
- Monitoring and debugging

---

## Hour-by-Hour Breakdown

### Hour 1: Build a Naive RAG Pipeline
- Text preprocessing (OCR, PDF parsing)
- Chunking strategies
- Embedding generation
- Vector indexing
- Retrieval implementation
- Generation with context

### Hour 2: Evaluate RAG Failures
- **Hallucination cases** - Model generates facts not in context
- **Retrieval misses** - Relevant documents not retrieved
- **Context fragmentation** - Important info split across chunks
- Building evaluation metrics
- Debugging retrieval quality

### Hour 3: Fine-tune a Small Model
- Model: Llama 3.1 8B
- Method: QLoRA/LoRA (parameter-efficient)
- Domain-specific training data
- Training loop and monitoring

### Hour 4: Head-to-Head Evaluation
- RAG vs Fine-tuned model comparison
- Domain-specific Q&A tasks
- Custom evaluation metrics
- Analysis and conclusions

---

## Use Case 1: FDA Drug Label Compliance

### Goal
Build a retrieval pipeline to audit if drug labels are compliant with FDA drug regulations. Then fine-tune the model on a drug label dataset to help it reason over complicated regulations.

### Reference Study
https://pmc.ncbi.nlm.nih.gov/articles/PMC12917324/

Potential to expand on this study and publish findings.

### Datasets
- **PMC Study Data:** https://pmc.ncbi.nlm.nih.gov/articles/instance/12917324/bin/PSP4-15-e70201-s001.zip
- **FDA Label Search:** https://www.fda.gov/science-research/bioinformatics-tools/fdalabel-full-text-search-drug-product-labeling
- **RAG Mini BioASQ:** https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq/viewer/text-corpus

### QA Benchmarks
- **PubMedQA:** https://pubmedqa.github.io/ - Biomedical research Q&A
- **MedRAG:** https://github.com/teddy-xionggz/medrag - RAG toolkit for medical QA

---

## Use Case 2: ArXiv Paper Q&A

### RAG Component
- Ask questions on arxiv papers
- Document parsing for academic PDFs
- Citation-aware chunking

### Fine-tuning Component
- **Instruction Following:** https://huggingface.co/datasets/tatsu-lab/alpaca
- Domain-specific model adaptation

---

## Technical Components to Showcase

| Component | Description |
|-----------|-------------|
| Text Preprocessing | OCR, PDF parsing, document processing |
| Chunking | Semantic chunking, overlap strategies |
| Embedding & Indexing | Vector representations, FAISS/ChromaDB |
| Candidate Generation | Similarity search, hybrid retrieval |
| Retrieval | Re-ranking, filtering |
| Guardrails | Input/output validation, safety checks |
| Evaluation | Metrics, benchmarks, A/B testing |
| Monitoring | Logging, tracing, debugging |

---

## Milestones

### Milestone 1: Dataset Viability
- [ ] Find suitable problem/dataset
- [ ] Code initial pipeline
- [ ] Test viability against learning objectives

### Milestone 2: RAG Pipeline
- [ ] Document preprocessing working
- [ ] Chunking strategy implemented
- [ ] Embedding and indexing complete
- [ ] Retrieval quality validated

### Milestone 3: Evaluation Framework
- [ ] Hallucination detection metrics
- [ ] Retrieval quality metrics
- [ ] End-to-end evaluation pipeline

### Milestone 4: Fine-tuning Pipeline
- [ ] Data preparation for fine-tuning
- [ ] QLoRA training setup
- [ ] Model evaluation

### Milestone 5: Comparison Study
- [ ] Head-to-head evaluation framework
- [ ] Results analysis
- [ ] Documentation for portfolio

---

## Resources

### GitHub Repository
https://github.com/CareerForge/packt-workshop

### Key Libraries
- `transformers` - Model loading and inference
- `peft` - Parameter-efficient fine-tuning
- `sentence-transformers` - Embeddings
- `faiss` / `chromadb` - Vector stores
- `langchain` / `llamaindex` - RAG frameworks (optional)
- `ragas` - RAG evaluation

---

## Open Questions

1. Which use case to prioritize as primary?
2. Cloud compute requirements for fine-tuning?
3. Pre-built vs from-scratch RAG implementation?
4. Notebook-only or include CLI tools?
