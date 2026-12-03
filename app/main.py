from __future__ import annotations

import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

UPLOADS = ROOT / "data" / "documents"
UPLOADS.mkdir(parents=True, exist_ok=True)
KB_ROOT = ROOT / "data" / "knowledge_bases"
KB_ROOT.mkdir(parents=True, exist_ok=True)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_MODELS = [
    {"id": "all-MiniLM-L6-v2", "label": "MiniLM-L6 (384d · Fast)", "dimensions": 384},
    {"id": "BAAI/bge-small-en-v1.5", "label": "BGE-Small (384d · Retrieval)", "dimensions": 384},
    {"id": "all-mpnet-base-v2", "label": "MPNet-Base (768d · Accurate)", "dimensions": 768},
]
LLM_PROVIDERS = [
    {"id": "extractive", "label": "None (Extractive)", "default_model": "extractive"},
    {"id": "gemini", "label": "Google Gemini", "default_model": "gemini-2.5-flash"},
    {"id": "openai", "label": "OpenAI", "default_model": "gpt-4o-mini"},
    {"id": "ollama", "label": "Ollama (Local)", "default_model": "llama3.2"},
]

loaded_embedding_models: dict[str, SentenceTransformer] = {}


class QuestionRequest(BaseModel):
    question: str
    kb: str = "default"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_provider: str = "extractive"
    llm_model: str = ""
    api_key: str = ""


class CreateKnowledgeBaseRequest(BaseModel):
    name: str


app = FastAPI(title="TraceRAG API", version="0.4.0")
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
    return KB_ROOT / slugify(kb)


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


def embed(
    texts: list[str], model_name: str = DEFAULT_EMBEDDING_MODEL
) -> tuple[list[list[float]], int, float]:
    chosen = model_name.strip() or DEFAULT_EMBEDDING_MODEL
    started = time.perf_counter()
    if not texts:
        return [], 0, 0.0
    if chosen not in loaded_embedding_models:
        loaded_embedding_models[chosen] = SentenceTransformer(chosen)
    vectors = loaded_embedding_models[chosen].encode(
        texts, normalize_embeddings=True
    ).tolist()
    return (
        vectors,
        len(vectors[0]) if vectors else 0,
        round((time.perf_counter() - started) * 1000, 1),
    )


def store_path_for(kb: str) -> Path:
    return kb_dir_for(kb) / "vector_store.json"


def load_vector_store(kb: str) -> tuple[str, list[dict[str, object]]]:
    store_path = store_path_for(kb)
    if not store_path.exists():
        return DEFAULT_EMBEDDING_MODEL, []
    try:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return DEFAULT_EMBEDDING_MODEL, data
        if isinstance(data, dict):
            return str(data.get("embedding_model") or DEFAULT_EMBEDDING_MODEL), list(
                data.get("records") or []
            )
    except Exception:
        pass
    return DEFAULT_EMBEDDING_MODEL, []


def save_vector_store(
    kb: str, records: list[dict[str, object]], embedding_model_name: str
) -> None:
    target_dir = kb_dir_for(kb)
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedding_model": embedding_model_name,
        "records": records,
    }
    store_path_for(kb).write_text(json.dumps(payload), encoding="utf-8")


def ingest_knowledge_base(
    kb: str, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
) -> dict[str, object]:
    """4-stage ingestion: Load -> Chunk -> Embed -> Store."""
    chosen = embedding_model_name.strip() or DEFAULT_EMBEDDING_MODEL
    documents = read_documents(kb)
    chunks = chunks_for(documents)
    texts = [str(chunk["text"]) for chunk in chunks]
    vectors, dimensions, embedding_ms = embed(texts, chosen)
    records: list[dict[str, object]] = []
    for chunk, vector in zip(chunks, vectors):
        records.append(
            {
                "document": chunk["document"],
                "section": chunk["section"],
                "text": chunk["text"],
                "embedding": vector,
            }
        )
    save_vector_store(kb, records, chosen)
    return {
        "chunks_stored": len(records),
        "dimensions": dimensions,
        "embedding_ms": embedding_ms,
        "embedding_model": chosen,
        "stages": ["load", "chunk", "embed", "store"],
    }


def generate_llm_answer(
    question: str,
    passages: list[dict[str, object]],
    provider: str,
    model_name: str,
    api_key: str,
) -> tuple[str, str]:
    """Synthesize a grounded answer using the chosen LLM provider."""
    context_block = "\n\n".join(
        f"[{item['document']} · {item['section']}]\n{item['text']}"
        for item in passages
    )
    prompt = (
        "Answer the user's question using ONLY the provided context passages. "
        "Be concise and factual. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
    )

    if provider == "gemini":
        key = api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
        chosen_model = model_name.strip() or "gemini-2.5-flash"
        if not key:
            raise ValueError("Missing GEMINI_API_KEY (set in .env or enter in model settings).")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{chosen_model}:generateContent?key={key}"
        )
        res = httpx.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=30.0,
        )
        res.raise_for_status()
        data = res.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text, chosen_model

    if provider == "openai":
        key = api_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
        chosen_model = model_name.strip() or "gpt-4o-mini"
        if not key:
            raise ValueError("Missing OPENAI_API_KEY (set in .env or enter in model settings).")
        res = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": chosen_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=30.0,
        )
        res.raise_for_status()
        data = res.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text, chosen_model

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        chosen_model = model_name.strip() or "llama3.2"
        res = httpx.post(
            f"{base_url}/api/generate",
            json={"model": chosen_model, "prompt": prompt, "stream": False},
            timeout=45.0,
        )
        res.raise_for_status()
        data = res.json()
        return str(data.get("response", "")).strip(), chosen_model

    raise ValueError(f"Unsupported LLM provider: {provider}")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "tracerag-be"}


@app.get("/api/models")
def get_models() -> dict[str, object]:
    return {
        "embedding_models": EMBEDDING_MODELS,
        "llm_providers": LLM_PROVIDERS,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "openai_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
    }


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
    embedding_model: str = Query(default=DEFAULT_EMBEDDING_MODEL),
) -> dict[str, object]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".txt", ".md", ".markdown"}:
        return {"ok": False, "message": "For now, upload .txt, .md, or .markdown files."}
    target_dir = kb_dir_for(kb)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "document.txt").name
    (target_dir / safe_name).write_bytes(await file.read())
    ingestion = ingest_knowledge_base(kb, embedding_model)
    return {
        "ok": True,
        "kb": kb,
        "filename": safe_name,
        "chunk_count": ingestion["chunks_stored"],
        "ingestion": ingestion,
        "knowledge_bases": list_knowledge_bases(),
    }


@app.delete("/api/documents/{filename}")
def delete_document(
    filename: str,
    kb: str = Query(default="default"),
) -> dict[str, object]:
    safe_name = Path(filename).name
    target_file = kb_dir_for(kb) / safe_name
    if not target_file.exists() or not target_file.is_file():
        return {"ok": False, "message": "Document not found."}
    target_file.unlink()
    stored_model, records = load_vector_store(kb)
    filtered = [item for item in records if item.get("document") != safe_name]
    save_vector_store(kb, filtered, stored_model)
    return {
        "ok": True,
        "kb": kb,
        "deleted": safe_name,
        "chunk_count": len(filtered),
        "knowledge_bases": list_knowledge_bases(),
    }


@app.post("/api/trace")
def trace(request: QuestionRequest) -> dict[str, object]:
    started = time.perf_counter()
    question = request.question.strip()
    kb = request.kb or "default"
    chosen_embed = request.embedding_model.strip() or DEFAULT_EMBEDDING_MODEL
    llm_provider = (request.llm_provider or "extractive").strip().lower()

    stored_model, records = load_vector_store(kb)
    reindexed = False
    if (not records and read_documents(kb)) or (records and stored_model != chosen_embed):
        ingest_knowledge_base(kb, chosen_embed)
        _, records = load_vector_store(kb)
        reindexed = True

    query_vectors, dimensions, embedding_ms = embed([question], chosen_embed)
    query_embedding = query_vectors[0] if query_vectors else []
    scored = []
    for record in records:
        vec = record.get("embedding") or []
        score = sum(left * right for left, right in zip(query_embedding, vec))
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [item[1] for item in scored[:4]]

    if not selected:
        latency = max(1, round((time.perf_counter() - started) * 1000))
        return {
            "question": question,
            "kb": kb,
            "answer": f"I couldn't find a passage in the '{kb_display_name(kb)}' knowledge base that answers that question.",
            "source": None,
            "metrics": {
                "latency_ms": latency,
                "embedding_ms": embedding_ms,
                "embedding_model": chosen_embed,
                "embedding_dimensions": dimensions,
                "llm_model": "extractive",
                "chunks_used": 0,
                "grounding_confidence": 0,
            },
            "trace": [
                {"kind": "query", "message": f"Received: {question}"},
                {
                    "kind": "embedding",
                    "message": f"Encoded the question with {chosen_embed} ({dimensions} dimensions) in {embedding_ms} ms.",
                },
                {
                    "kind": "search",
                    "message": f"Searched {len(records)} stored vectors in '{kb_display_name(kb)}'.",
                },
                {
                    "kind": "done",
                    "message": "No matching evidence found, so the system did not invent an answer.",
                },
            ],
        }

    best_score, best = scored[0]
    confidence = min(0.99, max(0.01, round(best_score, 2)))
    llm_used = "extractive"
    trace_events = [
        {"kind": "query", "message": f"Received: {question}"},
        {
            "kind": "embedding",
            "message": (
                f"Re-indexed '{kb_display_name(kb)}' with {chosen_embed} and encoded question ({dimensions}d) in {embedding_ms} ms."
                if reindexed
                else f"Encoded question with {chosen_embed} ({dimensions}d) in {embedding_ms} ms."
            ),
        },
        {
            "kind": "search",
            "message": f"Searched {len(records)} stored vectors in '{kb_display_name(kb)}' and selected {len(selected)} nearest passages.",
        },
        {
            "kind": "context",
            "message": f"Assembled top {len(selected)} passages (best: {best['document']}).",
        },
    ]

    if llm_provider != "extractive":
        try:
            answer, llm_used = generate_llm_answer(
                question, selected, llm_provider, request.llm_model, request.api_key
            )
            trace_events.append(
                {
                    "kind": "done",
                    "message": f"Generated grounded answer using {llm_provider} ({llm_used}).",
                }
            )
        except Exception as exc:
            answer = (
                f"LLM synthesis failed ({exc}). Returning top retrieved passage instead:\n\n"
                + str(best["text"]).replace("\n", " ").strip()
            )
            llm_used = f"{llm_provider} (fallback)"
            trace_events.append(
                {
                    "kind": "done",
                    "message": f"LLM fallback: {exc}",
                }
            )
    else:
        answer = str(best["text"]).replace("\n", " ").strip()
        trace_events.append(
            {
                "kind": "done",
                "message": "Returned the highest-scoring passage directly (Extractive mode).",
            }
        )

    latency = max(1, round((time.perf_counter() - started) * 1000))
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
            "embedding_model": chosen_embed,
            "embedding_dimensions": dimensions,
            "llm_model": llm_used,
            "chunks_used": len(selected),
            "grounding_confidence": confidence,
        },
        "trace": trace_events,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
