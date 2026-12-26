
# TechDoc AI
### Bilingual Industrial Document Intelligence Assistant

TechDoc AI is a Retrieval-Augmented Generation (RAG) system designed to extract, retrieve, and answer questions about technical information contained in industrial PDF manuals.

It supports Arabic and English queries and focuses on accurate, evidence-based answers with document-level traceability.

The system combines PDF processing, structured table extraction, multilingual embeddings, hybrid retrieval, structured constraint matching, and evidence-grounded answer generation.

---

## Application Demo

The following examples demonstrate TechDoc AI answering industrial questions in English and Arabic.

### English Document QA

Natural-language question answering for industrial pump maintenance, with safety instructions grounded in the technical manual.

![English document question answering for industrial pump maintenance](docs/images/english-pump-maintenance-qa.webp)

### Arabic Structured Lookup

Arabic technical question answering with structured motor data retrieval, returning the requested stator part number with supporting evidence.

![Arabic technical question answering with structured motor data retrieval](docs/images/arabic-motor-lookup.webp)

## Key Features

- **Bilingual question answering:** Supports Arabic and English technical queries.
- **PDF document processing:** Extracts text and identifies structured information from industrial manuals.
- **Structured table extraction:** Converts technical tables into structured records while preserving their source references.
- **Multilingual semantic retrieval:** Uses multilingual embeddings to retrieve relevant document content.
- **Hybrid search:** Combines dense vector retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Structured constraint matching:** Matches technical specifications such as horsepower, voltage, phase, RPM, model numbers, and component names.
- **Evidence-grounded generation:** Generates answers using retrieved and validated evidence.
- **Answer validation:** Checks technical values and source traceability.
- **Abstention:** Avoids presenting unsupported answers when evidence is insufficient or the query is ambiguous.

## System Architecture

The system follows a modular document intelligence and RAG pipeline.

```text
Industrial PDF Manuals
          |
          v
   Document Ingestion
          |
          v
  PDF Text and Layout
      Processing
          |
          v
  Structured Extraction
   - Tables
   - Parts Lists
   - Motor Configurations
          |
          v
   Content Construction
          |
          v
       Chunking
          |
          v
  Multilingual Embeddings
          |
          v
      FAISS Index
          |
          |
User Query (Arabic / English)
          |
          v
   Constraint Extraction
          |
          v
      Hybrid Retrieval
     /              \
 FAISS Search      BM25 Search
     \              /
          v
    RRF Fusion
          |
          v
 Structured Constraint
       Matching
          |
          v
     Evidence Builder
          |
          v
    Answer Generation
          |
          v
    Answer Validation
          |
          v
   Response Formatting
          |
          v
 Answer + Source References
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Package Management | uv |
| PDF Processing | PyMuPDF |
| Data Processing | Pandas |
| Embedding Model | `intfloat/multilingual-e5-base` |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Retrieval Fusion | Reciprocal Rank Fusion |
| LLM Framework | LangChain |
| Local LLM | Ollama |
| Language Model | `qwen2.5:1.5b` |
| Testing | Pytest |

## Document Processing

The project uses industrial PDF manuals containing technical descriptions, specifications, parts lists, and configuration tables.

The current document collection contains:

- 12 industrial PDF manuals.
- 1,381 PDF pages.
- 1,371 pages with extractable text.
- 1,071 embedded image instances.

The ingestion pipeline includes:

1. PDF text extraction.
2. Language detection.
3. Document classification.
4. Layout analysis.
5. Table region detection.
6. Table grid reconstruction.
7. Cell text assignment.
8. Table validation.
9. Structured record construction.
10. Document content construction.

### Structured Data Extraction

A major focus is preserving relationships between values in technical tables.

For example, motor configuration records contain fields such as:

- Model number.
- Horsepower.
- Voltage.
- Phase.
- RPM.
- Stator part number.
- Ring and spacer part number.
- Terminal box part number.
- Rotor and shaft part number.

The current structured dataset includes:

| Record Type | Records |
|---|---:|
| Parts list records | 39 |
| Motor configuration records | 120 |
| **Total** | **159** |

These records preserve source references, including document, page, table, and row information.

## Retrieval Pipeline

TechDoc AI uses hybrid retrieval to combine semantic understanding with exact technical keyword matching.

### 1. Dense Retrieval

The `intfloat/multilingual-e5-base` embedding model converts document chunks and user queries into 768-dimensional multilingual embeddings.

Arabic and English queries are supported using the model's recommended `query:` and `passage:` prefixes.

The embeddings are stored in a FAISS index using normalized vectors and inner-product similarity.

### 2. BM25 Retrieval

BM25 provides keyword-based retrieval, which is particularly useful for technical identifiers, model numbers, part numbers, and numerical specifications.

### 3. Reciprocal Rank Fusion

The dense and keyword retrieval results are combined using Reciprocal Rank Fusion (RRF).

### 4. Structured Constraint Matching

For motor configuration questions, the system checks structured records against extracted query constraints.

Supported constraints include:

- Horsepower.
- Voltage.
- Phase.
- RPM.
- Model number.
- Component type.

This helps prevent answers from combining specifications belonging to different motor configurations.

## RAG Answer Generation

The RAG pipeline consists of the following stages:

1. Extract technical constraints from the query.
2. Retrieve relevant document content.
3. Match structured records against the constraints.
4. Build evidence from confirmed matches.
5. Generate an answer using the local language model.
6. Validate the generated answer.
7. Format the response with source references.

For recognized component part-number questions, the system uses deterministic field selection rather than relying on the language model to choose between similar component fields.

When evidence is insufficient, the system can request clarification or abstain from answering.

## Example Query

**Arabic question:**

> ما رقم الجزء الخاص بالعضو الساكن لمحرك قدرته 100 حصان ويعمل بجهد 460 فولت؟

**English equivalent:**

> What is the stator part number for a 100 HP motor operating at 460 volts?

The system extracts the technical constraints, searches the structured motor configuration records, and returns the requested part number when a matching record is found.

The response includes source information such as the document, page, table, and row.

*The example illustrates the intended query workflow; it does not imply that every possible configuration exists in the current document collection.*

## Evaluation

The current end-to-end evaluation uses a manually prepared benchmark containing 14 questions:

- 12 answerable questions.
- 2 ambiguous questions.
- Arabic and English queries.
- Technical part-number and motor-configuration questions.

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Overall pass rate | 100% |
| Answer accuracy | 100% |
| Citation accuracy | 100% |
| Language accuracy | 92.86% |
| Ambiguous question accuracy | 100% |
| Validation rate | 100% |

These results apply to the current 14-question benchmark, not to a large-scale or production evaluation.

The benchmark currently focuses on structured motor configuration tables from the Pentair manual. Broader evaluation across more documents, table types, and independently authored questions is still needed.

### Retrieval Benchmark

A separate template-generated benchmark contains 240 Arabic and English questions covering 120 motor configuration records.

| Retrieval Method | Recall@5 | Recall@10 | MRR | Top-1 Accuracy |
|---|---:|---:|---:|---:|
| FAISS | 95.42% | 100% | 75.96% | 61.25% |
| BM25 | 100% | 100% | 100% | 100% |
| Hybrid RRF | 100% | 100% | 97.29% | 95% |

These are results from the generated retrieval benchmark and should be interpreted separately from the smaller end-to-end evaluation.

## Project Structure

```text
TechDoc-AI/
│
├── data/
│   ├── raw/
│   │   └── Industrial PDF manuals
│   ├── processed/
│   │   └── Extracted documents and FAISS index
│   └── evaluation/
│       └── Evaluation datasets and reports
│
├── src/
│   └── techdoc_ai/
│       ├── api/
│       ├── evaluation/
│       ├── ingestion/
│       ├── llm/
│       ├── rag/
│       ├── retrieval/
│       └── workflows/
│
├── tests/
│
├── notebooks/
│
├── app/
│
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Installation

### Requirements

- Python 3.11 or later.
- [uv](https://docs.astral.sh/uv/).
- [Ollama](https://ollama.com/).

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/TechDoc-AI.git
cd TechDoc-AI
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Download the local language model

```bash
ollama pull qwen2.5:1.5b
```

Make sure Ollama is running before executing workflows that use the language model.

## Testing

Run the test suite using:

```bash
uv run pytest
```

Individual test modules can also be executed:

```bash
uv run pytest tests/test_rag_pipeline.py -v
```

## Current Development Status

The core document ingestion, structured extraction, embedding, retrieval, and RAG implementation has been completed and evaluated on the current benchmark.

Further development will focus on:

- Expanding evaluation across additional manuals.
- Improving Arabic response consistency.
- Evaluating more complex technical tables.
- Building a user-facing application.
- Improving robustness and performance.

## Author

**Abdullah Sabrah**

AI Engineer | Machine Learning | Deep Learning

GitHub: [abdo-sabrah](https://github.com/abdo-sabrah)
