# CampusHelp AI

A Retrieval-Augmented Generation (RAG) application that answers student questions using the NITK Academic & Hostel Rulebook. The project combines keyword search, semantic search, and hybrid retrieval with a Hugging Face Large Language Model.

## Project Overview

CampusHelp AI retrieves relevant information from a local handbook before generating an answer. This helps reduce hallucinations by grounding responses in retrieved document content.

The application provides four search modes:

- **No RAG:** Sends the question directly to the LLM without document retrieval.
- **Keyword Search:** Uses BM25 to retrieve chunks based on matching keywords.
- **Semantic Search:** Uses sentence embeddings and ChromaDB to retrieve contextually relevant chunks.
- **Hybrid Search:** Combines keyword and semantic rankings using Reciprocal Rank Fusion (RRF).

## Technologies Used

| Component            | Technology                             |
| -------------------- | -------------------------------------- |
| Programming Language | Python                                 |
| Frontend             | Streamlit                              |
| Backend              | FastAPI                                |
| LLM                  | Qwen/Qwen2.5-7B-Instruct-1M            |
| LLM Integration      | Hugging Face InferenceClient           |
| Embedding Model      | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database      | ChromaDB                               |
| Keyword Retrieval    | BM25Okapi                              |
| Hybrid Retrieval     | Reciprocal Rank Fusion (RRF)           |
| Document Processing  | PyPDF                                  |
| Text Splitting       | RecursiveCharacterTextSplitter         |

## Project Structure

```text
campushelp_ai/
│
├── app.py
├── backend.py
├── retriever.py
├── evaluation.py
├── campus_handbook.pdf
├── lab_log.md
├── requirements.txt
└── .env.example
```

A local `.env` file must be created from `.env.example` before using the Hugging Face API. It should not be uploaded to GitHub.

## How It Works

### 1. Document Processing and Indexing

The handbook is loaded from the local PDF document and divided into smaller chunks using RecursiveCharacterTextSplitter.

Configuration:

- Chunk size: 500 characters
- Chunk overlap: 50 characters

Each chunk receives a unique identifier, such as `chunk_0`, `chunk_1`, and so on.

The same chunks are indexed using two retrieval approaches:

- BM25Okapi for keyword-based retrieval.
- ChromaDB with all-MiniLM-L6-v2 embeddings for semantic retrieval.

### 2. Retrieval Methods

**Keyword Search**

Uses BM25Okapi to identify chunks containing relevant keywords from the user's question.

**Semantic Search**

Converts the question into an embedding and retrieves semantically similar chunks from ChromaDB.

**Hybrid Search**

Combines the rankings of keyword and semantic search using Reciprocal Rank Fusion.

The RRF formula used is:

```text
RRF Score(chunk) =
1 / (60 + keyword_rank)
+
1 / (60 + semantic_rank)
```

The highest-scoring chunks are returned as the Top-3 results.

### 3. Backend API

The FastAPI backend exposes a POST endpoint:

```text
POST /ask
```

Example request:

```json
{
  "query": "What is the minimum attendance required?",
  "search_mode": "hybrid"
}
```

Supported search modes:

```text
keyword
semantic
hybrid
none
```

The backend retrieves the Top-3 chunks when retrieval is enabled and passes them to the LLM with a grounding instruction.

The model is instructed to answer only from the provided context, cite the relevant Chunk IDs, and respond with:

```text
I could not find this information in the campus handbook.
```

when the answer is not available in the retrieved context.

Example response structure:

```json
{
  "answer": "The minimum required attendance is 75 percent. [chunk_12]",
  "sources": [
    {
      "id": "chunk_12",
      "text": "Relevant handbook content..."
    }
  ]
}
```

### 4. Frontend

The Streamlit application provides:

- Search mode selection.
- Question input.
- Ask button.
- Generated answer display.
- Expandable **View Retrieved Sources** section.

Users can switch between all four search modes through the interface.

## Setup and Installation

### 1. Clone or download the repository

Open the project folder in Visual Studio Code.

### 2. Install dependencies

From the project directory, run:

```bash
pip install -r requirements.txt
```

### 3. Configure Hugging Face

Create a copy of `.env.example` named `.env`.

Add your Hugging Face access token:

```env
HF_TOKEN=your_huggingface_token
HF_MODEL=Qwen/Qwen2.5-7B-Instruct-1M
HF_ENDPOINT_URL=
MAX_NEW_TOKENS=512
HANDBOOK_PATH=campus_handbook.pdf
CHROMA_PATH=chroma_db
```

If the selected model is not available through a Hugging Face Inference Provider, configure `HF_ENDPOINT_URL` with the URL of a deployed Hugging Face Inference Endpoint.

**Never commit your `.env` file or expose your Hugging Face token.**

### 4. Start the FastAPI backend

```bash
uvicorn backend:app --reload
```

Backend address:

```text
http://localhost:8000
```

Swagger API documentation:

```text
http://localhost:8000/docs
```

### 5. Start the Streamlit frontend

In a separate terminal:

```bash
streamlit run app.py
```

The application will be available at the local URL displayed by Streamlit, normally:

```text
http://localhost:8501
```

## Evaluation

The `evaluation.py` script contains four questions covering the required question types:

1. Exact-match question.
2. Conceptual or paraphrased question.
3. Mixed question.
4. Standard factual question.

To run the retrieval comparison:

```bash
python evaluation.py
```

The script prints the Top-3 retrieved chunks from Keyword, Semantic, and Hybrid Search for each question.

The actual retrieval results should be used to complete the comparison table in `lab_log.md`.

## Current Project Status and Remaining Work

The core application structure and implementation files are included. However, some assignment deliverables are still incomplete and require local execution.

### Completed in the project files

- [x] Handbook loading and text extraction.
- [x] Recursive text chunking with 500-character chunks and 50-character overlap.
- [x] Hugging Face sentence-transformer embedding integration.
- [x] ChromaDB vector indexing.
- [x] BM25 keyword retrieval.
- [x] Semantic retrieval.
- [x] Hybrid retrieval using RRF.
- [x] FastAPI `/ask` endpoint.
- [x] Four search modes.
- [x] Hugging Face LLM integration.
- [x] Streamlit frontend.
- [x] Retrieved source display.
- [x] Evaluation script with four question types.
- [x] Three reading-reflection takeaways in the Lab Log.

### Still pending

- [ ] Install dependencies and run the complete project locally.
- [ ] Execute the indexing and retrieval pipeline and verify the actual results.
- [ ] Run all four Stage 2 questions using Keyword, Semantic and Hybrid Search.
- [ ] Complete the good/okay/bad comparison table and identify the actual winner for each question in `lab_log.md`.
- [ ] Configure a working Hugging Face Inference Provider or dedicated endpoint for the selected Qwen model.
- [ ] Test all four API modes using FastAPI Swagger.
- [ ] Perform the live No RAG versus Hybrid Search comparison using all four questions.
- [ ] Test the application with an unanswerable question.
- [ ] Capture the two required screenshots:
  1. No RAG versus Hybrid Search on the same question.
  2. Expanded View Retrieved Sources panel.
- [ ] Complete the empirical analysis in `lab_log.md` using actual test outputs.

**Note:** No experimental results or screenshots have been fabricated. The pending items require local execution and genuine test observations.

## Important Disclaimer

The supplied NITK Academic & Hostel Rulebook is a learning edition prepared for this assignment. It is not an official NITK publication. Some hostel details, including the entry time, are explicitly illustrative.

The application is intended for educational and RAG experimentation purposes. Students should refer to official NITK notices and regulations for actual academic and hostel decisions.

## References

- Gao et al. (2023/2024), *Retrieval-Augmented Generation for Large Language Models: A Survey*, arXiv:2312.10997.
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- Cormack, Clarke and Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.

---

**Project:** CampusHelp AI  
**Assignment:** Project Vectorforge - Retrieval-Augmented Generation (RAG)