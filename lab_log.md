# CampusHelp AI Lab Log

## Retrieval experiment

The four questions below cover the four required question types. Run `python evaluation.py` after installing the dependencies to print the Top-3 results from Keyword, Semantic and Hybrid search. The ratings and winner must be completed from those observed results; no retrieval output is claimed before that run.

| Question | Keyword | Semantic | Hybrid | Winner | Observation |
|---|---|---|---|---|---|
| Q1: What is Form F1.3 used for? | Pending | Pending | Pending | Pending | Exact form-code match |
| Q2: I need to be away from classes for ten days because of a medical issue. Who should I apply to and what supporting information is needed? | Pending | Pending | Pending | Pending | Paraphrases the leave rule |
| Q3: If I receive an FA grade because my attendance is below 75 percent, which form is used to register for the course again and who approves it? | Pending | Pending | Pending | Pending | Combines a grade code with a re-registration question |
| Q4: What time must students be inside their hostel every day? | Pending | Pending | Pending | Pending | Direct factual question; the handbook marks this time as illustrative |

## Live generation stress test

Use the same question in No RAG and Hybrid Search, and repeat for the four questions above plus the unanswerable question: "Who won the 2026 Cricket World Cup?" Record the actual answers and whether each mode stayed within the handbook. This section and the two required screenshots remain pending because live inference requires a Hugging Face token and an available Inference Provider or deployed endpoint for the selected model. Configure `HF_ENDPOINT_URL` in `.env` when using a dedicated endpoint. No model outputs or screenshots have been fabricated.

## Reflection on Gao et al., Section II

- **Indexing:** Section II describes extracting documents, splitting them into chunks, embedding the chunks and storing them in a vector database. CampusHelp AI applies this by extracting the supplied PDF, splitting it into 500-character chunks with 50-character overlap, embedding them with `all-MiniLM-L6-v2` and storing them in ChromaDB.
- **Retrieval:** The survey describes encoding a query with the same embedding model and retrieving the most relevant Top-K chunks. CampusHelp AI compares this semantic approach with BM25 keyword matching and combines both rankings with RRF.
- **Generation:** Section II explains that the original question and retrieved passages are assembled into a prompt for the LLM. CampusHelp AI sends the Top-3 retrieved chunks and their IDs to the generator and instructs it to answer only from that context and cite the IDs.

## Important source limitation

The supplied NITK handbook identifies itself as a learning edition and says it is not an official NITK publication. Its hostel entry time is explicitly illustrative. Answers from this application must not be treated as official or current Institute policy.

## Test status

- Index construction and retrieval execution: pending local dependency installation and model download.
- FastAPI `/ask` live inference: pending Hugging Face token and model endpoint availability.
- Streamlit screenshots: pending local live test.
