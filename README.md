# RAG Research Paper Analyzer

A Retrieval-Augmented Generation (RAG) web application for analyzing PDF research papers using **LangChain**, **ChromaDB**, **Google Gemini**, **Streamlit**, and **Docker**. Upload any research paper PDF to preview it side-by-side, extract structured bibliographic metadata with source evidence and reasoning, and ask source-grounded questions with exact page citations.

---

## Key Features

- **PDF Ingestion & Live Preview**: Loads uploaded PDFs with `PyPDFLoader`, splits text into overlapping chunks via `RecursiveCharacterTextSplitter`, and renders an embedded PDF preview alongside the analysis UI.
- **Vector Embeddings with UUID Deduplication**: Generates deterministic `uuid.uuid5` IDs from chunk content to prevent duplicate entries and processes embeddings in rate-limit-safe batches using `models/gemini-embedding-001`.
- **Pydantic Structured Metadata Extraction**: Extracts `paper_title`, `paper_summary`, `publication_year`, and `paper_authors` using Pydantic schemas (`AnswerWithSources` and `ExtractedInfoWithSources`)—returning the answer, direct source text, and reasoning in a downloadable CSV table.
- **Source-Grounded Q&A**: Provides a free-form *"Ask the Paper"* chat interface that answers strictly from retrieved ChromaDB chunks with `[Page N]` citations and automatic 3-model fallback (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemini-4-hydrogen`).
- **Persistent Local ChromaDB Storage**: Persists vector collections in a local `db/` directory and reuses existing collections on reload to avoid redundant embedding API calls.
- **Dockerized Deployment**: Packages the Streamlit app and dependencies into a reproducible Python 3.11 container with health checks and persistent volume mounting.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend & UI** | Streamlit (`1.67.0`) |
| **LLM & Embeddings** | Google Gemini (`langchain-google-genai`, `google-genai`, `gemini-embedding-001`) |
| **RAG Orchestration** | LangChain (`langchain`, `langchain-community`, `langchain-core`, `langchain-text-splitters`) |
| **Vector Database** | ChromaDB (`chromadb`) |
| **Structured Outputs** | Pydantic v2 (`pydantic`) |
| **PDF Parsing & Data** | `pypdf`, `pandas` |
| **Environment & Containerization** | `python-dotenv`, Docker (`python:3.11`) |

---

## Project Structure

```text
rag_llms/
├── app/
│   ├── .dockerignore           # Excludes local caches, db/, and .env from Docker build context
│   ├── dockerfile              # Python 3.11 Docker image definition for Streamlit
│   ├── functions.py            # PDF parsing, ChromaDB indexing, structured extraction & Q&A chains
│   ├── requirements.txt        # Pinned Python dependencies
│   └── streamlit_app.py        # Streamlit web interface and PDF preview
├── v1_baseline/
│   ├── functions_v1.py         # Initial baseline RAG helper functions
│   └── streamlit_app_v1.py     # Initial baseline Streamlit UI
├── data_extraction_LLMS.ipynb  # Exploratory notebook for RAG prototyping
├── .env.example                # Safe environment variable template
├── .gitignore                  # Excludes secrets, virtualenvs, local vector DBs, and caches
└── README.md                   # Project documentation
```

---

## Local Docker Setup

### 1. Configure Environment Variables

Copy the example environment file to `.env` in the project root (`rag_llms/`) and add your Google Gemini API key:

```bash
cp .env.example .env
```

Edit `.env` so it contains:

```env
GEMINIAI_API_KEY=your_gemini_api_key_here
```

> **Important `.env` Formatting Reminder:**
> - Do **not** add spaces around `=` (use `KEY=value`, not `KEY = value`).
> - Do **not** wrap the API key in single or double quotes (`"` or `'`), as Docker's `--env-file` passes quotes literally into the container environment.

### 2. Build the Docker Image

From the project root, navigate into `app/` and build using `app/dockerfile`:

```bash
cd app
docker build -f dockerfile -t rag-research-analyzer .
```

*(Alternatively, from the repository root: `docker build -f app/dockerfile -t rag-research-analyzer ./app`, then `cd app` before running.)*

### 3. Run the Container

From inside `app/`, start the container with port mapping, the root `.env` file, and persistent ChromaDB storage:

```bash
docker run --rm -p 8501:8501 --env-file ../.env -v "${PWD}/db:/app/db" rag-research-analyzer
```

### 4. Access the Application

Open your browser and navigate to:

```text
http://localhost:8501
```
