"""질문을 받아 문서를 검색하고 답변하는 API 서버."""
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query as QueryParam, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

import config
from rag import (
    Embedder,
    Store,
    build_messages,
    search_query,
    unique_sources,
)

NOT_FOUND = "참고 자료에서 관련 정보를 찾지 못했습니다. 질문을 더 구체적으로 해 주세요."
BUSY = "다른 질문을 처리하고 있습니다. 잠시 후 다시 시도해 주세요."
# 앞선 질문을 기다리는 최대 시간(초)
QUEUE_TIMEOUT = 60


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=config.MAX_TURN_CHARS
        ),
    ]


class Query(BaseModel):
    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=config.MAX_QUERY_CHARS
        ),
    ]
    history: list[Turn] = Field(default_factory=list, max_length=config.MAX_HISTORY)


class Source(BaseModel):
    source: str
    page: int
    excerpt: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]


class Passage(BaseModel):
    source: str
    page: int
    text: str
    score: float


class SearchResult(BaseModel):
    passages: list[Passage]


def retrieve(body: Query, request: Request):
    history = [turn.model_dump() for turn in body.history]
    docs = request.app.state.store.search(search_query(body.query, history))
    return history, docs


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def resolve_pdf(source: str) -> Path:
    """data/ 안의 PDF만 엽니다."""
    if source != Path(source).name or source.startswith("."):
        raise HTTPException(400, "잘못된 문서 이름입니다.")
    folder = Path(config.DATA_DIR).resolve()
    path = (folder / source).resolve()
    try:
        relative = path.relative_to(folder)
    except ValueError:
        raise HTTPException(404, "문서를 찾지 못했습니다.") from None
    if len(relative.parts) != 1 or path.suffix.lower() != ".pdf" or not path.is_file():
        raise HTTPException(404, "문서를 찾지 못했습니다.")
    return path


@asynccontextmanager
async def lifespan(app):
    from llm import Generator

    store = Store(Embedder())
    if store.count() == 0:
        raise RuntimeError("벡터 DB가 비어 있습니다. python ingest.py를 먼저 실행하세요.")
    app.state.store = store
    app.state.generate = Generator()
    yield


app = FastAPI(title="mysql-rag", lifespan=lifespan)
# GPU 메모리가 넘치지 않도록 한 번에 한 질문만 처리합니다.
gpu_lock = threading.Lock()


@app.get("/health")
def health(request: Request):
    store = getattr(request.app.state, "store", None)
    return {
        "status": "ok" if store is not None else "starting",
        "chunks": store.count() if store is not None else 0,
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
    }


@app.get("/documents")
def documents(request: Request):
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(503, "아직 준비되지 않았습니다.")
    return {"documents": store.sources()}


@app.get("/page")
def page_image(
    source: Annotated[str, QueryParam(min_length=1, max_length=200)],
    page: Annotated[int, QueryParam(ge=1)],
):
    """PDF의 해당 페이지를 PNG로 돌려줍니다. page는 파일 기준 번호입니다."""
    path = resolve_pdf(source)
    import pymupdf

    with pymupdf.open(path) as pdf:
        if page > pdf.page_count:
            raise HTTPException(404, "페이지가 없습니다.")
        image = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
        return Response(
            content=image.tobytes("png"),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=86400"},
        )


@app.post("/search")
def search(body: Query, request: Request) -> SearchResult:
    if not gpu_lock.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(503, BUSY)
    try:
        _, docs = retrieve(body, request)
    finally:
        gpu_lock.release()
    return SearchResult(passages=[
        Passage(source=doc["source"], page=doc["page"], text=doc["text"], score=doc["score"])
        for doc in docs
    ])


@app.post("/ask")
def ask(body: Query, request: Request) -> Answer:
    if not gpu_lock.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(503, BUSY)
    try:
        history, docs = retrieve(body, request)
        if not docs:
            return Answer(answer=NOT_FOUND, sources=[])
        answer = request.app.state.generate(build_messages(body.query, docs, history))
    finally:
        gpu_lock.release()
    return Answer(answer=answer, sources=unique_sources(docs))


def stream_events(body: Query, request: Request):
    history, docs = retrieve(body, request)
    sources = unique_sources(docs)
    yield sse({"type": "sources", "sources": sources})
    if not docs:
        yield sse({"type": "delta", "text": NOT_FOUND})
        yield sse({"type": "done", "answer": NOT_FOUND})
        return
    messages = build_messages(body.query, docs, history)
    generate = request.app.state.generate
    stream = getattr(generate, "stream", None)
    pieces = stream(messages) if stream is not None else [generate(messages)]
    parts = []
    for piece in pieces:
        if not piece:
            continue
        parts.append(piece)
        yield sse({"type": "delta", "text": piece})
    yield sse({"type": "done", "answer": "".join(parts).strip()})


@app.post("/ask/stream")
def ask_stream(body: Query, request: Request):
    if not gpu_lock.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(503, BUSY)

    def events():
        try:
            yield from stream_events(body, request)
        finally:
            gpu_lock.release()

    return StreamingResponse(events(), media_type="text/event-stream; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
