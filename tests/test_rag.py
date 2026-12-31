import json

import chromadb
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
import main
from download import commit_download
from eval.evaluate import failure_note, first_hit
from ingest import prune_missing
from rag import (
    Store,
    build_messages,
    error_phrases,
    exact_phrases,
    excerpt,
    expand_query,
    is_useful,
    search_query,
    split_pages,
    unique_sources,
)

WORDS = ["innodb", "replication", "deadlock", "index"]


class FakeEmbedder:
    """단어 포함 여부로 벡터를 만드는 테스트용 임베딩."""

    def __init__(self):
        self.embedded = 0

    def __call__(self, texts):
        self.embedded += len(texts)
        return [[0.01] + [float(w in t.lower()) for w in WORDS] for t in texts]


@pytest.fixture
def store(tmp_path):
    return Store(FakeEmbedder(), path=str(tmp_path / "db"))


def chunks(*texts, source="a.pdf"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return split_pages(source, list(enumerate(texts, 1)), splitter)


INNODB = "InnoDB is a general-purpose storage engine."
DEADLOCK = "Deadlock found when trying to get lock."


def test_table_of_contents_is_skipped():
    toc = "\n".join(f"1.{i} Title {'. ' * 30}{i}" for i in range(5))
    assert not is_useful(toc)
    assert not is_useful("3421")
    assert is_useful("SELECT ... FOR UPDATE locks the rows that it reads.")


def test_reingest_adds_nothing(store):
    assert store.sync("a.pdf", chunks(INNODB, DEADLOCK)) == (2, 0)
    embedded = store.embed.embedded
    assert store.sync("a.pdf", chunks(INNODB, DEADLOCK)) == (0, 0)
    assert store.count() == 2
    assert store.embed.embedded == embedded


def test_changed_document_replaces_only_its_own_chunks(store):
    store.sync("a.pdf", chunks(INNODB, DEADLOCK))
    store.sync("b.pdf", chunks(INNODB, source="b.pdf"))
    assert store.sync("a.pdf", chunks(INNODB)) == (0, 1)
    assert store.count() == 2


def test_failed_batch_is_reported_and_resumable(store):
    embed, calls = store.embed, []

    def fail_on_second(texts):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return embed(texts)

    store.embed = fail_on_second
    with pytest.raises(RuntimeError):
        store.sync("a.pdf", chunks(INNODB, DEADLOCK), batch_size=1)
    store.embed = embed
    assert store.sync("a.pdf", chunks(INNODB, DEADLOCK), batch_size=1) == (1, 0)


def test_search_returns_source_and_page(store):
    store.sync("a.pdf", chunks(INNODB, DEADLOCK))
    found = store.search("deadlock", k=1)[0]
    assert (found["source"], found["page"], found["text"]) == ("a.pdf", 2, DEADLOCK)


def test_search_includes_the_following_pages(store):
    store.sync("a.pdf", chunks("A deadlock starts the section.", "never waits for the lock."))
    found = store.search("deadlock", k=1)[0]
    assert found["page"] == 1
    assert "never waits" in found["text"]


def test_search_joins_the_rest_of_the_same_page(store):
    page = "ALPHA stays in the first piece. " + ("padding " * 180) + "A deadlock closes the page."
    store.sync("a.pdf", split_pages("a.pdf", [(7, page)], RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=0
    )))
    found = store.search("deadlock", k=1)[0]
    assert found["page"] == 7
    assert "deadlock" in found["text"].lower()
    assert "ALPHA stays" in found["text"]


@pytest.mark.parametrize("query, expected", [
    ("ERROR 1213은 어떤 오류인가요?", ["Error number: 1213;"]),
    ("오류 코드 my-010262", ["Error number: MY-010262;"]),
    ("ER_DUP_ENTRY는 왜 나나요?", ["Symbol: ER_DUP_ENTRY;"]),
    ("8.0.16에서 포트 3306을 쓰려면?", []),
])
def test_error_phrases(query, expected):
    assert error_phrases(query) == expected


def test_error_number_is_found_exactly_first(store):
    entry = "Error number: 1213; Symbol: ER_LOCK_DEADLOCK; SQLSTATE: 40001"
    store.sync("a.pdf", chunks("Error handling and index", INNODB, entry))
    found = store.search("InnoDB error 1213", k=2)
    assert found[0]["text"] == entry
    assert found[1]["text"].startswith(INNODB)
    assert entry in found[1]["text"]


def test_changed_embedding_model_is_rejected(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    Store(FakeEmbedder(), client=client)
    monkeypatch.setattr(config, "EMBED_MODEL", "other/model")
    with pytest.raises(RuntimeError, match="ingest.py"):
        Store(FakeEmbedder(), client=client)


def test_prompt_keeps_sql_formatting():
    sql = "SELECT *\n    FROM t\n\n    WHERE id = 1;"
    user = build_messages("질문", [{"text": sql, "source": "a.pdf", "page": 1}])[1]["content"]
    assert sql in user


def test_sources_keep_order_and_distinct_excerpts():
    docs = [
        {"source": "a", "page": 3, "text": "first"},
        {"source": "a", "page": 1, "text": "second"},
        {"source": "a", "page": 3, "text": "first"},
        {"source": "a", "page": 3, "text": "third"},
    ]
    assert unique_sources(docs) == [
        {"source": "a", "page": 3, "excerpt": "first"},
        {"source": "a", "page": 1, "excerpt": "second"},
        {"source": "a", "page": 3, "excerpt": "third"},
    ]


def test_first_hit_needs_every_phrase_in_one_chunk():
    docs = [{"text": "Error 1213"}, {"text": "error 1213:\nDeadlock  found"}]
    assert first_hit(docs, ["1213", "deadlock found"]) == 2
    assert first_hit(docs, ["1205"]) is None


@pytest.fixture
def api(store):
    # lifespan(모델 로드)을 실행하지 않도록 with 없이 사용합니다.
    main.app.state.store = store
    main.app.state.generate = lambda messages: "SELECT 1;\n\n    -- 들여쓰기 유지"
    return TestClient(main.app)


def test_ask_returns_answer_with_sources(api, store):
    store.sync("a.pdf", chunks(INNODB))
    response = api.post("/ask", json={"query": "InnoDB?"})
    assert response.json() == {
        "answer": "SELECT 1;\n\n    -- 들여쓰기 유지",
        "sources": [{"source": "a.pdf", "page": 1, "excerpt": INNODB}],
    }


@pytest.mark.parametrize("query", ["", "   ", "x" * (config.MAX_QUERY_CHARS + 1)])
def test_ask_rejects_bad_length(api, query):
    assert api.post("/ask", json={"query": query}).status_code == 422


def test_ask_is_busy_then_recovers_after_failure(api, store, monkeypatch):
    store.sync("a.pdf", chunks(INNODB))
    monkeypatch.setattr(main, "QUEUE_TIMEOUT", 0.01)
    with main.gpu_lock:
        assert api.post("/ask", json={"query": "InnoDB?"}).status_code == 503

    def broken(messages):
        raise RuntimeError("out of memory")

    main.app.state.generate = broken
    with pytest.raises(RuntimeError):
        api.post("/ask", json={"query": "InnoDB?"})
    assert not main.gpu_lock.locked()


def sse_events(response):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.split("\n\n")
        if line.startswith("data: ")
    ]


def test_excerpt_keeps_line_breaks_and_trims():
    assert excerpt("SELECT *\n  FROM t", limit=100) == "SELECT *\n  FROM t"
    assert excerpt("a   b\n  c") == "a b\n  c"
    assert excerpt("a" * 10, limit=4) == "aaaa…"


def test_expand_query_adds_english_once():
    assert expand_query("What is a gap lock?") == "What is a gap lock?"
    assert expand_query("교착 상태란?") == "교착 상태란?\ndeadlock"
    expanded = expand_query("InnoDB의 기본 트랜잭션 격리 수준은?")
    assert "isolation level" in expanded
    assert expanded.lower().count("isolation") == 1
    timed = expand_query("실행 계획과 실제 실행 시간을 함께 보려면?")
    assert "EXPLAIN ANALYZE" in timed
    assert timed.lower().count("explain") == 1
    assert "invisible index" in expand_query("옵티마이저가 사용하지 않게 하려면?")


def test_exact_phrases_cover_variables_and_sql():
    assert exact_phrases("innodb_flush_log_at_trx_commit 은?") == [
        "innodb_flush_log_at_trx_commit"
    ]
    assert "max_connections" in exact_phrases("@@global.max_connections")
    assert "JSON_TABLE" in exact_phrases("`JSON_TABLE`로 펼치기")
    assert "EXPLAIN ANALYZE" in exact_phrases("Run EXPLAIN ANALYZE")
    assert exact_phrases("8.0.16에서 포트 3306") == []


def test_followup_keeps_previous_question_and_exact_error_does_not():
    history = [
        {"role": "user", "content": "격리 수준이 뭐야?"},
        {"role": "assistant", "content": "REPEATABLE READ"},
    ]
    assert search_query("그럼 어떻게 바꾸나요?", history) == "격리 수준이 뭐야?\n그럼 어떻게 바꾸나요?"
    assert search_query("ERROR 1213은?", history) == "ERROR 1213은?"
    assert search_query("InnoDB의 기본 트랜잭션 격리 수준은 무엇인가요?", history) == (
        "InnoDB의 기본 트랜잭션 격리 수준은 무엇인가요?"
    )


def test_korean_term_finds_english_chunk(store):
    store.sync("a.pdf", chunks("index usage", "A deadlock is a cycle of locks."))
    found = store.search("교착 상태가 무엇인가요?", k=1)
    assert "deadlock" in found[0]["text"].lower()


def test_identifier_is_found_exactly_first(store):
    entry = "innodb_flush_log_at_trx_commit of 1 is required for full ACID compliance."
    store.sync("a.pdf", chunks("index replication innodb", entry))
    found = store.search("innodb_flush_log_at_trx_commit 값을 1로 두면?", k=2)
    assert found[0]["text"] == entry


def test_prompt_cites_sources_and_keeps_recent_history():
    history = [{"role": "user", "content": str(i)} for i in range(20)]
    history.append({"role": "system", "content": "무시"})
    messages = build_messages(
        "질문",
        [{"text": "SELECT 1", "source": "a.pdf", "page": 1}],
        history,
    )
    assert "[1]" in messages[0]["content"]
    # 마지막 8턴 중 system은 빠지므로 사용자 13..19와 이번 질문만 남습니다.
    assert [item["content"] for item in messages if item["role"] == "user"][:-1] == [
        str(i) for i in range(13, 20)
    ]
    assert all("무시" not in item["content"] for item in messages)
    assert "SELECT 1" in messages[-1]["content"]
    long = "가" * (config.MAX_TURN_CHARS + 50)
    trimmed = build_messages("q", [{"text": "x" * 20, "source": "a", "page": 1}], [
        {"role": "user", "content": long}
    ])
    assert len(trimmed[1]["content"]) == config.MAX_TURN_CHARS


def test_failure_note_distinguishes_missing_and_split_phrases():
    split = [{"text": "Error 1213"}, {"text": "Deadlock found"}]
    assert failure_note(split, ["1213", "deadlock found"]) == "한 청크에 모이지 않음"
    assert failure_note(split, ["1205"]) == "없음: 1205"
    assert failure_note([{"text": "error 1213 deadlock found"}], ["1213", "deadlock found"]) == ""


def test_sources_track_pages_and_prune(store):
    store.sync("a.pdf", chunks(INNODB, DEADLOCK))
    store.sync("b.pdf", chunks(INNODB, source="b.pdf"))
    assert store.sources() == [
        {"source": "a.pdf", "pages": 2},
        {"source": "b.pdf", "pages": 1},
    ]
    assert prune_missing(store, {"b.pdf"}) == ["a.pdf"]
    assert store.sources() == [{"source": "b.pdf", "pages": 1}]
    assert prune_missing(store, {"b.pdf"}) == []


def test_commit_download_rejects_non_pdf(tmp_path):
    partial = tmp_path / "a.part"
    partial.write_bytes(b"<html>nope")
    with pytest.raises(RuntimeError, match="PDF"):
        commit_download(partial, tmp_path / "a.pdf")
    assert not partial.exists()
    assert not (tmp_path / "a.pdf").exists()


def test_commit_download_keeps_pdf(tmp_path):
    partial = tmp_path / "a.part"
    partial.write_bytes(b"%PDF-1.7\n")
    target = tmp_path / "a.pdf"
    commit_download(partial, target)
    assert target.read_bytes().startswith(b"%PDF-")
    assert not partial.exists()


def test_ask_when_nothing_matches(api):
    response = api.post("/ask", json={"query": "문서가 비어 있습니다"})
    assert response.status_code == 200
    assert response.json() == {"answer": main.NOT_FOUND, "sources": []}


def test_ask_passes_history_into_the_prompt(api, store):
    seen = {}

    def generate(messages):
        seen["messages"] = messages
        return "기본값은 REPEATABLE READ 입니다. [1]"

    main.app.state.generate = generate
    store.sync("a.pdf", chunks(INNODB))
    response = api.post("/ask", json={
        "query": "그럼 기본값은?",
        "history": [
            {"role": "user", "content": "격리 수준이 뭐야?"},
            {"role": "assistant", "content": "문서에 있습니다."},
        ],
    })
    assert response.status_code == 200
    assert [item["role"] for item in seen["messages"]] == ["system", "user", "assistant", "user"]
    assert "격리 수준이 뭐야?" in seen["messages"][1]["content"]
    assert "그럼 기본값은?" in seen["messages"][-1]["content"]


@pytest.mark.parametrize("history", [
    [{"role": "system", "content": "지시"}],
    [{"role": "user", "content": "이전"} for _ in range(config.MAX_HISTORY + 1)],
])
def test_ask_rejects_bad_history(api, history):
    assert api.post("/ask", json={"query": "질문", "history": history}).status_code == 422


def test_search_returns_score_and_is_busy(api, store, monkeypatch):
    store.sync("a.pdf", chunks(INNODB, DEADLOCK))
    response = api.post("/search", json={"query": "deadlock"})
    body = response.json()
    assert response.status_code == 200
    assert body["passages"][0]["text"] == DEADLOCK
    assert 0 <= body["passages"][0]["score"] <= 1
    monkeypatch.setattr(main, "QUEUE_TIMEOUT", 0.01)
    with main.gpu_lock:
        assert api.post("/search", json={"query": "deadlock"}).status_code == 503
    assert not main.gpu_lock.locked()


def test_health_and_documents(api, store):
    store.sync("a.pdf", chunks(INNODB))
    health = api.get("/health").json()
    assert health["status"] == "ok"
    assert health["chunks"] == 1
    assert health["embed_model"] == config.EMBED_MODEL
    assert api.get("/documents").json() == {
        "documents": [{"source": "a.pdf", "pages": 1}]
    }


def test_ask_stream_emits_sources_then_text(api, store):
    class Parts:
        def stream(self, messages):
            yield "SELECT"
            yield " 1"
        def __call__(self, messages):
            raise AssertionError("stream이 있을 때는 한 번에 생성하지 않습니다.")

    main.app.state.generate = Parts()
    store.sync("a.pdf", chunks(INNODB))
    response = api.post("/ask/stream", json={"query": "InnoDB?"})
    assert response.status_code == 200
    events = sse_events(response)
    assert events[0]["type"] == "sources"
    assert events[0]["sources"][0]["excerpt"] == INNODB
    assert "".join(event["text"] for event in events if event["type"] == "delta") == "SELECT 1"
    assert events[-1] == {"type": "done", "answer": "SELECT 1"}
    assert not main.gpu_lock.locked()


def test_stream_not_found_is_utf8(api):
    response = api.post("/ask/stream", json={"query": "아무 문서도 없는 질문"})
    assert response.status_code == 200
    assert "찾지 못했" in response.text
    assert sse_events(response)[-1]["answer"] == main.NOT_FOUND


def test_stream_is_busy_then_releases_after_failure(api, store, monkeypatch):
    store.sync("a.pdf", chunks(INNODB))
    monkeypatch.setattr(main, "QUEUE_TIMEOUT", 0.01)
    with main.gpu_lock:
        assert api.post("/ask/stream", json={"query": "InnoDB?"}).status_code == 503

    def broken(messages):
        raise RuntimeError("out of memory")

    main.app.state.generate = broken
    with pytest.raises(RuntimeError):
        api.post("/ask/stream", json={"query": "InnoDB?"})
    assert not main.gpu_lock.locked()


def test_page_png_and_rejects_escape(api, tmp_path, monkeypatch):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "InnoDB")
    document.save(folder / "guide.pdf")
    document.close()
    monkeypatch.setattr(config, "DATA_DIR", str(folder))

    ok = api.get("/page", params={"source": "guide.pdf", "page": 1})
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("image/png")
    assert ok.content.startswith(b"\x89PNG")
    assert api.get("/page", params={"source": "guide.pdf", "page": 3}).status_code == 404
    assert api.get("/page", params={"source": "../guide.pdf", "page": 1}).status_code == 400
    assert api.get("/page", params={"source": "missing.pdf", "page": 1}).status_code == 404
