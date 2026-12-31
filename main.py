import base64
import datetime
from functools import lru_cache
import logging
import os
from pathlib import Path
import tempfile
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import Groq, NotFoundError
import httpx
import inngest
import inngest.fast_api
import pydantic

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc

load_dotenv()


@lru_cache(maxsize=1)
def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set")
    return Groq(api_key=api_key, http_client=httpx.Client(timeout=60.0))


inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=os.getenv("INNGEST_PRODUCTION", "false").lower() == "true",
    serializer=inngest.PydanticSerializer(),
)



def _upsert_chunks(chunks: list[str], source_id: str) -> RAGUpsertResult:
    vecs = embed_texts(chunks)
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
        for i in range(len(chunks))
    ]
    payloads = [
        {"source": source_id, "text": chunks[i]}
        for i in range(len(chunks))
    ]
    QdrantStorage().upsert(ids, vecs, payloads)
    return RAGUpsertResult(ingested=len(chunks))


def _search_rag(question: str, top_k: int = 5) -> RAGSearchResult:
    query_vec = embed_texts([question])[0]
    found = QdrantStorage().search(query_vec, top_k)
    return RAGSearchResult(
        contexts=found["contexts"],
        sources=found["sources"],
    )


def _ask_llm(user_content: str) -> str:
    groq_client = _get_groq_client()
    preferred_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    candidates = [preferred_model]
    if "llama-3.1-8b-instant" not in candidates:
        candidates.append("llama-3.1-8b-instant")

    messages = [
        {
            "role": "system",
            "content": "You answer questions using only the provided context.",
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]

    last_not_found: NotFoundError | None = None
    for model_name in candidates:
        try:
            response = groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except NotFoundError as exc:
            last_not_found = exc

    # Last-resort fallback: pick first active text model from the account's model list
    available = [
        m.id
        for m in groq_client.models.list().data
        if not any(tag in m.id.lower() for tag in ("whisper", "guard", "tts", "playai"))
    ]
    for model_name in available:
        try:
            response = groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except NotFoundError as exc:
            last_not_found = exc

    if last_not_found is not None:
        raise last_not_found
    raise RuntimeError("No accessible Groq chat model found for this API key")


def _build_query_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    return (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    throttle=inngest.Throttle(limit=2, period=datetime.timedelta(minutes=1)),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=datetime.timedelta(hours=4),
        key="event.data.source_id",
    ),
)
async def rag_ingest_pdf(ctx: inngest.Context):

    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)

        chunks = load_and_chunk_pdf(pdf_path)

        return RAGChunkAndSrc(
            chunks=chunks,
            source_id=source_id
        )

    chunks_and_src = await ctx.step.run(
        "load-and-chunk",
        lambda: _load(ctx),
        output_type=RAGChunkAndSrc
    )

    ingested = await ctx.step.run(
        "embed-and-upsert",
        lambda: _upsert_chunks(chunks_and_src.chunks, chunks_and_src.source_id or ""),
        output_type=RAGUpsertResult
    )

    return ingested.model_dump()




@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run(
        "embed-and-search",
        lambda: _search_rag(question, top_k),
        output_type=RAGSearchResult
    )

    if not found.contexts:
        return {
            "answer": "No relevant document context found. Please upload and ingest a PDF first.",
            "sources": [],
            "num_contexts": 0,
        }

    user_content = _build_query_prompt(question, found.contexts)

    answer = await ctx.step.run(
        "generate-answer",
        lambda: _ask_llm(user_content)
    )

    return {
        "answer": answer,
        "sources": found.sources,
        "num_contexts": len(found.contexts)
    }


class IngestRequest(pydantic.BaseModel):
    filename: str
    content_base64: str


class QueryRequest(pydantic.BaseModel):
    question: str
    top_k: int = 5


app = FastAPI()


@app.post("/ingest", response_model=RAGUpsertResult)
def ingest_pdf_endpoint(req: IngestRequest) -> RAGUpsertResult:
    try:
        pdf_bytes = base64.b64decode(req.content_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 PDF payload") from exc

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty")

    source_id = Path(req.filename).name or "uploaded.pdf"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)

        chunks = load_and_chunk_pdf(tmp_path)
        return _upsert_chunks(chunks, source_id)
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/query", response_model=RAGQueryResult)
def query_pdf_endpoint(req: QueryRequest) -> RAGQueryResult:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    found = _search_rag(question, req.top_k)
    if not found.contexts:
        return RAGQueryResult(
            answer="No relevant document context found. Please upload and ingest a PDF first.",
            sources=[],
            num_contexts=0,
        )

    answer = _ask_llm(_build_query_prompt(question, found.contexts))
    return RAGQueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.contexts),
    )

inngest.fast_api.serve(
    app,
    inngest_client,
    [rag_ingest_pdf, rag_query_pdf_ai],
    serve_path="/api/inngest"
)


@app.get("/")
def health():
    return {"status": "RAG API running"}


if __name__ == "__main__":
    import uvicorn
    import os

    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port
    )
