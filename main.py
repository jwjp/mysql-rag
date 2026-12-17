"""질문을 받아 문서를 검색하고 답변하는 API 서버."""
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints

import config
from rag import Embedder, Store, build_messages, unique_sources

NOT_FOUND = "참고 자료에서 관련 정보를 찾지 못했습니다. 질문을 더 구체적으로 해 주세요."
# 앞선 질문을 기다리는 최대 시간(초)
QUEUE_TIMEOUT = 60


class Query(BaseModel):
    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=config.MAX_QUERY_CHARS
        ),
    ]


class Source(BaseModel):
    source: str
    page: int


class Answer(BaseModel):
    answer: str
    sources: list[Source]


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


@app.post("/ask")
def ask(body: Query, request: Request) -> Answer:
    if not gpu_lock.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(503, "다른 질문을 처리하고 있습니다. 잠시 후 다시 시도해 주세요.")
    try:
        docs = request.app.state.store.search(body.query)
        if not docs:
            return Answer(answer=NOT_FOUND, sources=[])
        answer = request.app.state.generate(build_messages(body.query, docs))
    finally:
        gpu_lock.release()
    return Answer(answer=answer, sources=unique_sources(docs))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
