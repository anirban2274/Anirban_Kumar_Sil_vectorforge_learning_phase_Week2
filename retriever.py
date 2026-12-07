import os
import re
from pathlib import Path

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
HANDBOOK_PATH = Path(os.getenv("HANDBOOK_PATH", str(BASE_DIR / "campus_handbook.pdf"))).expanduser()
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))).expanduser()
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "campus_handbook"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def tokenize(text):
    return re.findall(r"\w+", text.lower())

class CampusRetriever:
    def __init__(self):
        self.handbook_text = self._load_handbook()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        self.chunk_texts = [chunk.strip() for chunk in splitter.split_text(self.handbook_text) if chunk.strip()]
        if not self.chunk_texts:
            raise ValueError("The handbook did not produce any searchable chunks.")
        self.chunk_ids = [f"chunk_{index}" for index in range(len(self.chunk_texts))]
        self.bm25 = BM25Okapi([tokenize(chunk) for chunk in self.chunk_texts])
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self.collection = self._build_vector_index()
        print(f"Total chunks created: {len(self.chunk_texts)}")

    def _load_handbook(self):
        if not HANDBOOK_PATH.is_file():
            raise FileNotFoundError(f"Handbook not found: {HANDBOOK_PATH}")
        suffix = HANDBOOK_PATH.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(HANDBOOK_PATH))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages)
        elif suffix == ".txt":
            text = HANDBOOK_PATH.read_text(encoding="utf-8")
        else:
            raise ValueError("The handbook must be a PDF or TXT file.")
        if not text.strip():
            raise ValueError("No readable text was extracted from the handbook.")
        return text

    def _build_vector_index(self):
        existing = {item if isinstance(item, str) else item.name for item in self.client.list_collections()}
        if COLLECTION_NAME in existing:
            self.client.delete_collection(COLLECTION_NAME)
        collection = self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        embeddings = self.encoder.encode(
            self.chunk_texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        collection.add(
            ids=self.chunk_ids,
            documents=self.chunk_texts,
            metadatas=[{"chunk_index": index, "source": HANDBOOK_PATH.name} for index in range(len(self.chunk_texts))],
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist()
        )
        return collection

    def keyword_search(self, query, k=3):
        if not tokenize(query) or k < 1:
            return []
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        indices = np.argsort(-scores, kind="stable")[:min(k, len(self.chunk_texts))]
        return [
            {"id": self.chunk_ids[int(index)], "text": self.chunk_texts[int(index)], "score": float(scores[index])}
            for index in indices
        ]

    def semantic_search(self, query, k=3):
        if not tokenize(query) or k < 1:
            return []
        count = min(k, self.collection.count())
        if count == 0:
            return []
        query_embedding = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]
        results = self.collection.query(
            query_embeddings=[np.asarray(query_embedding, dtype=np.float32).tolist()],
            n_results=count,
            include=["documents", "distances"]
        )
        identifiers = results["ids"][0]
        documents = results["documents"][0]
        distances = results["distances"][0]
        return [
            {"id": identifier, "text": document, "score": float(1.0 - distance)}
            for identifier, document, distance in zip(identifiers, documents, distances)
        ]

    def hybrid_search(self, query, k=3):
        keyword_results = self.keyword_search(query, k=k)
        semantic_results = self.semantic_search(query, k=k)
        scores = {}
        chunk_text_by_id = {}
        for rank, result in enumerate(keyword_results, start=1):
            scores[result["id"]] = scores.get(result["id"], 0.0) + 1.0 / (60 + rank)
            chunk_text_by_id[result["id"]] = result["text"]
        for rank, result in enumerate(semantic_results, start=1):
            scores[result["id"]] = scores.get(result["id"], 0.0) + 1.0 / (60 + rank)
            chunk_text_by_id[result["id"]] = result["text"]
        ordered_ids = sorted(scores, key=scores.get, reverse=True)[:k]
        return [
            {"id": identifier, "text": chunk_text_by_id[identifier], "score": float(scores[identifier])}
            for identifier in ordered_ids
        ]

retriever = CampusRetriever()

def keyword_search(query, k=3):
    return retriever.keyword_search(query, k=k)

def semantic_search(query, k=3):
    return retriever.semantic_search(query, k=k)

def hybrid_search(query, k=3):
    return retriever.hybrid_search(query, k=k)
