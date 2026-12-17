import chromadb
import pytest
from fastapi.testclient import TestClient
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
import main
from eval.evaluate import first_hit
from rag import Store, build_messages, error_phrases, is_useful, split_pages, unique_sources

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
    assert [d["text"] for d in found] == [entry, INNODB]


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


def test_sources_are_unique_and_ordered():
    docs = [{"source": "a", "page": p} for p in (3, 1, 3)]
    assert unique_sources(docs) == [{"source": "a", "page": 3}, {"source": "a", "page": 1}]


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
        "sources": [{"source": "a.pdf", "page": 1}],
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
