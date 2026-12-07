import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field

from retriever import hybrid_search, keyword_search, semantic_search

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct-1M")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_ENDPOINT_URL = os.getenv("HF_ENDPOINT_URL", "").strip()
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))

app = FastAPI(title="CampusHelp AI", description="RAG API for the NITK Academic and Hostel Rulebook", version="1.0.0")

class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"

class Source(BaseModel):
    id: str
    text: str

class AskResponse(BaseModel):
    answer: str
    sources: list[Source]

def get_inference_client():
    if not HF_TOKEN:
        raise HTTPException(status_code=503, detail="HF_TOKEN is not configured. Add your Hugging Face token to the local .env file.")
    if HF_ENDPOINT_URL:
        return InferenceClient(base_url=HF_ENDPOINT_URL, token=HF_TOKEN)
    return InferenceClient(model=HF_MODEL, token=HF_TOKEN)

def retrieve_sources(query, search_mode):
    if search_mode == "keyword":
        return keyword_search(query, k=3)
    if search_mode == "semantic":
        return semantic_search(query, k=3)
    if search_mode == "hybrid":
        return hybrid_search(query, k=3)
    return []

def make_messages(query, search_mode, sources):
    if search_mode == "none":
        system_message = "You are CampusHelp AI. Answer the student's question directly without retrieving or using the campus handbook."
    else:
        context = "\n\n".join(f"[{source['id']}]\n{source['text']}" for source in sources)
        system_message = (
            "You are CampusHelp AI. Answer the student's question using ONLY the provided context. "
            "Cite the Chunk ID(s) used. If the answer is not in the context, reply: "
            "'I could not find this information in the campus handbook.'\n\n"
            f"Provided context:\n{context}"
        )
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": query}
    ]

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="The query must not be blank.")
    sources = retrieve_sources(query, request.search_mode)
    client = get_inference_client()
    try:
        result = client.chat_completion(
            messages=make_messages(query, request.search_mode, sources),
            max_tokens=MAX_NEW_TOKENS,
            temperature=0.2
        )
        answer = result.choices[0].message.content
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("The Hugging Face response did not contain answer text.")
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Hugging Face inference failed: {error}") from error
    response_sources = [Source(id=source["id"], text=source["text"]) for source in sources]
    return AskResponse(answer=answer.strip(), sources=response_sources)
