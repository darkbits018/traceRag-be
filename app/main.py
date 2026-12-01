from __future__ import annotations

import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "data" / "documents"
UPLOADS.mkdir(parents=True, exist_ok=True)
KB_ROOT = ROOT / "data" / "knowledge_bases"
KB_ROOT.mkdir(parents=True, exist_ok=True)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
embedding_model: SentenceTransformer | None = None


class QuestionRequest(BaseModel):
    question: str
    kb: str = "default"


class CreateKnowledgeBaseRequest(BaseModel):
    name: str


app = FastAPI(title="TraceRAG API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5200", "http://127.0.0.1:5200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", value.lower())


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "knowledge-base"


def kb_dir_for(kb: str) -> Path:
    if not kb or kb == "default":
        return UPLOADS
    safe_id = slugify(kb)
    return KB_ROOT / safe_id


def kb_display_name(kb_id: str) -> str:
    if kb_id == "default":
        return "Default"
    meta_file = KB_ROOT / kb_id / ".kb_name"
    if meta_file.exists():
        return meta_file.read_text(encoding="utf-8", errors="ignore").strip() or kb_id
    return kb_id.replace("-", " ").title()


def read_documents(kb: str = "default") -> list[dict[str, str]]:
    directory = kb_dir_for(kb)
    if not directory.exists():
        return []
    documents = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".markdown"}:
            documents.append(
                {
                    "name": path.name,
                    "text": path.read_text(encoding="utf-8", errors="ignore"),
                }
            )
    return documents


def chunks_for(documents: list[dict[str, str]]) -> list[dict[str, object]]:
    chunks = []
    for document in documents:
        paragraphs = [
            item.strip()
            for item in re.split(r"\n\s*\n", document["text"])
            if item.strip()
        ]
        for index, paragraph in enumerate(paragraphs):
            words = tokens(paragraph)
            if words:
                chunks.append(
                    {
                        "document": document["name"],
                        "section": f"Passage {index + 1}",
                        "text": paragraph,
                        "tokens": words,
                    }
                )
    return chunks


def list_knowledge_bases() -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    default_docs = read_documents("default")
    items.append(
        {
            "id": "default",
            "name": "Default",
            "documents": [doc["name"] for doc in default_docs],
            "chunk_count": len(chunks_for(default_docs)),
        }
    )
    for path in sorted(KB_ROOT.iterdir()):
        if path.is_dir():
            kb_id = path.name
            docs = read_documents(kb_id)
            items.append(
                {
                    "id": kb_id,
                    "name": kb_display_name(kb_id),
                    "documents": [doc["name"] for doc in docs],
                    "chunk_count": len(chunks_for(docs)),
                }
            )
    return items


def embed(texts: list[str]) -> tuple[list[list[float]], int, float]:
    global embedding_model
    started = time.perf_counter()
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vectors = embedding_model.encode(texts, normalize_embeddings=True).tolist()
    return (
        vectors,
        len(vectors[0]) if vectors else 0,
        round((time.perf_counter() - started) * 1000, 1),
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "tracerag-be"}


@app.get("/api/workspace")
def workspace(kb: str = Query(default="default")) -> dict[str, object]:
    documents = read_documents(kb)
    return {
        "name": "TraceRAG workspace",
        "kb": kb,
        "documents": [item["name"] for item in documents],
        "chunk_count": len(chunks_for(documents)),
        "knowledge_bases": list_knowledge_bases(),
    }


@app.get("/api/knowledge-bases")
def get_knowledge_bases() -> dict[str, object]:
    return {"knowledge_bases": list_knowledge_bases()}


@app.post("/api/knowledge-bases")
def create_knowledge_base(request: CreateKnowledgeBaseRequest) -> dict[str, object]:
    raw_name = request.name.strip()
    if not raw_name:
        return {"ok": False, "message": "Knowledge base name cannot be empty."}
    kb_id = slugify(raw_name)
    if kb_id == "default":
        return {"ok": False, "message": "Default knowledge base already exists."}
    target = KB_ROOT / kb_id
    target.mkdir(parents=True, exist_ok=True)
    (target / ".kb_name").write_text(raw_name, encoding="utf-8")
    return {
        "ok": True,
        "knowledge_base": {
            "id": kb_id,
            "name": raw_name,
            "documents": [],
            "chunk_count": 0,
        },
        "knowledge_bases": list_knowledge_bases(),
    }


@app.delete("/api/knowledge-bases/{kb_id}")
def delete_knowledge_base(kb_id: str) -> dict[str, object]:
    safe_id = slugify(kb_id)
    if safe_id == "default":
        return {"ok": False, "message": "Cannot delete the Default knowledge base."}
    target = KB_ROOT / safe_id
    if not target.exists() or not target.is_dir():
        return {"ok": False, "message": "Knowledge base not found."}
    shutil.rmtree(target)
    return {
        "ok": True,
        "deleted": safe_id,
        "knowledge_bases": list_knowledge_bases(),
    }


@app.post("/api/documents")
async def upload_document(
    file: UploadFile = File(...),
    kb: str = Query(default="default"),
) -> dict[str, object]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".txt", ".md", ".markdown"}:
        return {"ok": False, "message": "For now, upload .txt, .md, or .markdown files."}
    target_dir = kb_dir_for(kb)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "document.txt").name
    (target_dir / safe_name).write_bytes(await file.read())
    return {
        "ok": True,
        "kb": kb,
        "filename": safe_name,
        "chunk_count": len(chunks_for(read_documents(kb))),
        "knowledge_bases": list_knowledge_bases(),
    }


@app.post("/api/trace")
def trace(request: QuestionRequest) -> dict[str, object]:
    started = time.perf_counter()
    question = request.question.strip()
    kb = request.kb or "default"
    documents = read_documents(kb)
    chunks = chunks_for(documents)
    query_vector, dimensions, embedding_ms = embed(
        [question] + [str(chunk["text"]) for chunk in chunks]
    )
    query_embedding = query_vector[0]
    scored = []
    for index, chunk in enumerate(chunks, start=1):
        score = sum(
            left * right for left, right in zip(query_embedding, query_vector[index])
        )
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [item[1] for item in scored[:4]]
    latency = max(1, round((time.perf_counter() - started) * 1000))
    if not selected:
        return {
            "question": question,
            "kb": kb,
            "answer": f"I couldn't find a passage in the '{kb_display_name(kb)}' knowledge base that answers that question.",
            "source": None,
            "metrics": {
                "latency_ms": latency,
                "embedding_ms": embedding_ms,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "embedding_dimensions": dimensions,
                "chunks_used": 0,
                "grounding_confidence": 0,
            },
            "trace": [
                {"kind": "query", "message": f"Received: {question}"},
                {
                    "kind": "embedding",
                    "message": f"Encoded the question with {EMBEDDING_MODEL_NAME} ({dimensions} dimensions) in {embedding_ms} ms.",
                },
                {
                    "kind": "search",
                    "message": f"Compared the vector with {len(chunks)} indexed passages in '{kb_display_name(kb)}'.",
                },
                {
                    "kind": "done",
                    "message": "No matching evidence found, so the system did not invent an answer.",
                },
            ],
        }
    best_score, best = scored[0]
    confidence = min(0.99, max(0.01, round(best_score, 2)))
    answer = str(best["text"]).replace("\n", " ").strip()
    return {
        "question": question,
        "kb": kb,
        "answer": answer,
        "source": {
            "name": best["document"],
            "section": best["section"],
            "score": confidence,
            "text": best["text"],
        },
        "metrics": {
            "latency_ms": latency,
            "embedding_ms": embedding_ms,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_dimensions": dimensions,
            "chunks_used": len(selected),
            "grounding_confidence": confidence,
        },
        "trace": [
            {"kind": "query", "message": f"Received: {question}"},
            {
                "kind": "embedding",
                "message": f"Encoded the question and {len(chunks)} passages with {EMBEDDING_MODEL_NAME} ({dimensions} dimensions) in {embedding_ms} ms.",
            },
            {
                "kind": "search",
                "message": f"Compared vectors in '{kb_display_name(kb)}' and selected {len(selected)} nearest passages.",
            },
            {
                "kind": "context",
                "message": f"Selected {len(selected)} passages from {best['document']}.",
            },
            {
                "kind": "done",
                "message": "Returned the highest-scoring passage as the grounded answer.",
            },
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
