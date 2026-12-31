"""문서 분할, 저장, 검색, 프롬프트 구성."""
import hashlib
import re

import chromadb

import config

SYSTEM_PROMPT = (
    "당신은 MySQL 8.0 데이터베이스 전문가입니다. 제공된 참고 자료만 근거로 명확하게 답변하세요. "
    "이전 대화는 질문이 이어질 때만 이해하고, 사실 정보는 이번 참고 자료에서만 확인하세요. "
    "참고 자료에 답이 없으면 추측하지 말고 자료에서 찾지 못했다고 말하세요. "
    "SQL 구문, 오류 코드, 변수 이름은 참고 자료의 표기를 그대로 사용하세요. "
    "근거가 된 자료의 번호(예: [1])를 문장 안에 표시하세요. "
    "질문과 같은 언어로 답변하세요."
)

# 목차의 점선(". . . ." 또는 "....")
_LEADER = re.compile(r"(?:\.\s?){8,}")

# 질문에 나온 오류 번호(1213, MY-010262)와 심볼(ER_DUP_ENTRY)
_ERROR_NUMBER = re.compile(
    r"(?:error|errno|오류|에러)\s*(?:code|number|코드|번호)?\s*[:#]?\s*((?:MY-)?\d{4,6})(?!\d)",
    re.IGNORECASE,
)
_ERROR_SYMBOL = re.compile(r"(?<![A-Z0-9_])[EC]R_[A-Z0-9_]+")
# innodb_lock_wait_timeout, JSON_TABLE, `sql_mode`
_SNAKE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_SYS_VAR = re.compile(r"@@(?:[A-Za-z_]+\.)?([A-Za-z_][A-Za-z0-9_]*)")
_TICK = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
# EXPLAIN ANALYZE, SKIP LOCKED처럼 문서에 대문자로 적힌 구
_CAPS = re.compile(r"\b[A-Z][A-Z0-9_]{2,}(?:\s+[A-Z][A-Z0-9_]{2,})+\b")
_FOLLOWUP = re.compile(
    r"^(?:그럼|그러면|근데|그리고|그건|그것은|그게|그거|이것|이게|이거|"
    r"그 (?:값|설정|옵션|변수|오류|에러)|방금|위에서|앞에서|더 자세히|좀 더|좀더|"
    r"so\b|then\b|what about\b|how about\b)",
    re.IGNORECASE,
)
_EXACT_LIMIT = 6
# 너무 흔해서 정확 검색을 오염시키는 단어. 밑줄이 있는 변수 이름은 남깁니다.
_SQL_WORDS = frozenset({
    "select", "from", "where", "insert", "update", "delete", "create", "drop",
    "alter", "table", "index", "into", "values", "set", "and", "or", "not",
    "null", "join", "left", "right", "inner", "outer", "on", "as", "by",
    "order", "group", "limit", "offset", "having", "union", "all", "distinct",
    "primary", "key", "foreign", "references", "constraint", "default",
    "database", "schema", "view", "trigger", "procedure", "function", "begin",
    "end", "commit", "rollback", "grant", "revoke", "user", "password",
    "identified", "replace", "ignore", "if", "exists", "with", "recursive",
})

# 한국어 질문으로 영어 문서를 찾을 때 임베딩에만 덧붙입니다. 긴 표현을 먼저 적용합니다.
_TERM_HINTS = tuple(sorted((
    ("트랜잭션 격리 수준", "transaction isolation level"),
    ("인증 플러그인", "authentication plugin"),
    ("바이너리 로그", "binary log"),
    ("이진 로그", "binary log"),
    ("스토리지 엔진", "storage engine"),
    ("저장 엔진", "storage engine"),
    ("시스템 변수", "system variable"),
    ("윈도우 함수", "window function"),
    ("실행 계획", "EXPLAIN"),
    ("실제 실행 시간", "EXPLAIN ANALYZE"),
    ("옵티마이저가 사용하지", "invisible index"),
    ("쿼리 캐시", "query cache"),
    ("버퍼 풀", "buffer pool"),
    ("문자 집합", "character set"),
    ("정렬 규칙", "collation"),
    ("외래 키", "foreign key"),
    ("기본 키", "primary key"),
    ("이중 쓰기", "doublewrite buffer"),
    ("갭 잠금", "gap lock"),
    ("갭 락", "gap lock"),
    ("넥스트 키", "next-key lock"),
    ("전문 검색", "fulltext"),
    ("제약 조건", "constraint"),
    ("고립 수준", "isolation level"),
    ("격리 수준", "isolation level"),
    ("격리수준", "isolation level"),
    ("교착 상태", "deadlock"),
    ("잠금 대기", "lock wait timeout"),
    ("문자셋", "character set"),
    ("콜레이션", "collation"),
    ("옵티마이저", "optimizer"),
    ("트랜잭션", "transaction"),
    ("데드락", "deadlock"),
    ("비밀번호", "password"),
    ("파티션", "partition"),
    ("인덱스", "index"),
    ("리두 로그", "redo log"),
    ("언두 로그", "undo log"),
    ("교착", "deadlock"),
    ("복제", "replication"),
    ("권한", "privilege"),
    ("백업", "backup"),
    ("재귀", "recursive"),
    ("롤백", "rollback"),
    ("커밋", "commit"),
    ("잠금", "lock"),
    ("격리", "isolation"),
    ("클론", "clone"),
    ("패킷", "packet"),
    ("만료", "expiration"),
    ("언두", "undo"),
    ("리두", "redo"),
    ("락", "lock"),
), key=lambda item: len(item[0]), reverse=True))


def error_phrases(query):
    """오류 문서에서 해당 항목을 정확히 찾을 문구를 만듭니다."""
    numbers = [f"Error number: {n.upper()};" for n in _ERROR_NUMBER.findall(query)]
    symbols = [f"Symbol: {s};" for s in _ERROR_SYMBOL.findall(query)]
    return list(dict.fromkeys(numbers + symbols))


def _keep_identifier(name):
    if not 4 <= len(name) <= 80:
        return False
    return not (name.lower() in _SQL_WORDS and "_" not in name)


def _identifiers(query):
    raw = _SYS_VAR.findall(query) + _SNAKE.findall(query) + _TICK.findall(query)
    found = []
    for name in raw:
        if not _keep_identifier(name):
            continue
        # 시스템 변수는 소문자입니다. JSON_TABLE처럼 전체가 대문자인 이름은 그대로 둡니다.
        forms = [name]
        if "_" in name and not name.isupper():
            forms.append(name.lower())
        for form in forms:
            if form not in found:
                found.append(form)
    return found


def _phrases_in(query):
    found = []
    for phrase in error_phrases(query) + _identifiers(query) + _CAPS.findall(query):
        phrase = " ".join(phrase.split())
        if phrase and phrase not in found:
            found.append(phrase)
    return found


def exact_phrases(query):
    """문서에서 그대로 찾을 문구. 여러 줄이면 마지막 줄(이번 질문)을 먼저 봅니다."""
    parts = [part.strip() for part in query.split("\n") if part.strip()] or [query]
    found = []
    for part in reversed(parts):
        for phrase in _phrases_in(part):
            if phrase not in found:
                found.append(phrase)
            if len(found) == _EXACT_LIMIT:
                return found
    return found


def expand_query(query):
    """임베딩용 문자열. 한국어 용어가 있으면 대응되는 영어 문서 용어를 조금 붙입니다."""
    hints = []
    lowered = query.lower()
    for korean, english in _TERM_HINTS:
        if korean not in query or english.lower() in lowered:
            continue
        if any(english.lower() in hint.lower() or hint.lower() in english.lower() for hint in hints):
            continue
        hints.append(english)
        if len(hints) == 6:
            break
    if not hints:
        return query
    return f"{query}\n{' '.join(hints)}"


def search_query(question, history=None):
    """이어지는 질문이면 직전 사용자 질문을 검색어 앞에 붙입니다."""
    text = question.strip()
    previous = [
        turn["content"].strip()
        for turn in (history or [])
        if turn.get("role") == "user" and turn.get("content") and turn["content"].strip()
    ]
    if previous and _FOLLOWUP.match(text) and not exact_phrases(text):
        return f"{previous[-1]}\n{text}"
    return text


def is_useful(text):
    """너무 짧은 조각과 목차를 걸러냅니다."""
    return len(text.strip()) >= 20 and len(_LEADER.findall(text)) < 3


def excerpt(text, limit=None):
    """출처로 보여 줄 짧은 본문. 줄바꿈과 들여쓰기는 유지하고, PDF 정렬 간격만 줄입니다."""
    limit = config.EXCERPT_CHARS if limit is None else limit
    lines = []
    for raw in (text or "").strip().splitlines():
        indent = re.match(r"[ \t]*", raw).group(0)
        body = re.sub(r"[ \t]{2,}", " ", raw[len(indent):]).strip()
        if not body:
            if lines and lines[-1] == "":
                continue
            lines.append("")
            continue
        lines.append(indent.replace("\t", "    ") + body)
    cleaned = "\n".join(lines).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "…"


def split_pages(source, pages, splitter):
    """(페이지 번호, 본문) 목록을 청크로 나눕니다. ID는 내용으로 정해 재실행해도 같습니다."""
    chunks = []
    for page, text in pages:
        for index, piece in enumerate(splitter.split_text(text)):
            if not is_useful(piece):
                continue
            key = f"{source}\0{page}\0{index}\0{piece}"
            chunks.append({
                "id": hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:32],
                "text": piece,
                "metadata": {"source": source, "page": page, "index": index},
            })
    return chunks


class Embedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(config.EMBED_MODEL, revision=config.EMBED_REVISION)
        limit = self.model.max_seq_length or config.EMBED_MAX_TOKENS
        self.model.max_seq_length = min(limit, config.EMBED_MAX_TOKENS)

    def __call__(self, texts):
        return self.model.encode(
            texts, batch_size=config.EMBED_BATCH_SIZE, normalize_embeddings=True
        ).tolist()


class Store:
    def __init__(self, embed, path=None, client=None):
        self.embed = embed
        self.client = client or chromadb.PersistentClient(path=path or config.DB_DIR)
        self.collection = self.client.get_or_create_collection(
            config.COLLECTION,
            metadata={"embed_model": config.EMBED_MODEL},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        saved = (self.collection.metadata or {}).get("embed_model")
        if saved != config.EMBED_MODEL:
            raise RuntimeError(
                f"DB는 '{saved}' 모델로 만들어졌습니다. "
                f"'{config.DB_DIR}' 폴더를 지우고 ingest.py를 다시 실행하세요."
            )

    def count(self):
        return self.collection.count()

    def sources(self):
        """DB에 들어 있는 문서와, 그 문서에서 본 마지막 페이지 번호."""
        data = self.collection.get(include=["metadatas"])
        pages = {}
        for meta in data["metadatas"]:
            if not meta or "source" not in meta:
                continue
            name = meta["source"]
            pages[name] = max(pages.get(name, 0), int(meta.get("page") or 0))
        return [{"source": name, "pages": page} for name, page in sorted(pages.items())]

    def delete_source(self, source):
        self.collection.delete(where={"source": source})

    def sync(self, source, chunks, batch_size=256, progress=lambda n: None):
        """한 문서를 DB와 맞춥니다. 새 청크만 임베딩하고, 사라진 청크는 지웁니다."""
        wanted = {c["id"]: c for c in chunks}
        existing = set(self.collection.get(where={"source": source}, include=[])["ids"])
        new = [c for key, c in wanted.items() if key not in existing]
        progress(len(wanted) - len(new))
        for i in range(0, len(new), batch_size):
            batch = new[i:i + batch_size]
            texts = [c["text"] for c in batch]
            self.collection.add(
                ids=[c["id"] for c in batch],
                documents=texts,
                metadatas=[c["metadata"] for c in batch],
                embeddings=self.embed(texts),
            )
            progress(len(batch))
        # 추가가 모두 끝난 뒤에 지워, 중간에 실패해도 기존 자료가 남게 합니다.
        stale = list(existing - wanted.keys())
        for i in range(0, len(stale), 1000):
            self.collection.delete(ids=stale[i:i + 1000])
        return len(new), len(stale)

    def search(self, query, k=None):
        """의미로 검색하되, 오류 번호·변수 이름·SQL 구가 있으면 그 조각을 앞에 둡니다."""
        k = k or config.TOP_K
        if k <= 0 or self.count() == 0:
            return []
        vector = self.embed([expand_query(query)])
        docs = []
        for phrase in exact_phrases(query):
            # 항목이 청크 경계에 걸치면 겹친 두 조각에 나뉘어 있습니다.
            docs += self._query(vector, 2, where_document={"$contains": phrase})
        docs += self._query(vector, max(k * 4, k))
        ordered = list({d["id"]: d for d in docs}.values())
        return self._expand_pages(ordered, k)

    def _page_parts(self, source, page):
        found = self.collection.get(
            where={"$and": [{"source": source}, {"page": int(page)}]},
            include=["documents", "metadatas"],
        )
        parts = []
        for text, meta in zip(found.get("documents") or [], found.get("metadatas") or []):
            if not text or not meta or meta.get("index") is None:
                continue
            parts.append((int(meta["index"]), text))
        parts.sort()
        return parts

    def _page_context(self, doc):
        """같은 페이지의 나머지와 이어지는 두 페이지를 붙입니다.

        설명은 페이지 경계에서 자주 끊기고, 인덱스는 청크를 다시 만들지 않습니다.
        """
        original = doc["text"]
        index = doc.get("index")
        if index is None:
            return original
        source = doc["source"]
        page = int(doc["page"])
        others = []
        for extra in range(3):
            for part_index, text in self._page_parts(source, page + extra):
                if extra == 0 and part_index == int(index):
                    continue
                others.append(text)
        if not others:
            return original
        return original + "\n" + "\n".join(others)

    def _expand_pages(self, docs, k):
        seen = set()
        expanded = []
        for doc in docs:
            key = (doc["source"], doc["page"])
            if key in seen:
                continue
            seen.add(key)
            expanded.append({**doc, "text": self._page_context(doc)})
            if len(expanded) == k:
                break
        return expanded

    def _query(self, vector, k, **filters):
        if k <= 0:
            return []
        found = self.collection.query(
            query_embeddings=vector,
            n_results=k,
            include=["documents", "metadatas", "distances"],
            **filters,
        )
        distances = found.get("distances") or [[]]
        rows = []
        for key, text, meta, distance in zip(
            found["ids"][0], found["documents"][0], found["metadatas"][0], distances[0]
        ):
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            rows.append({
                "id": key,
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "index": meta.get("index"),
                "score": round(score, 4),
            })
        return rows


def build_messages(question, docs, history=None):
    context = "\n\n".join(
        f"[{i}] {d['source']} p.{d['page']}\n{d['text']}" for i, d in enumerate(docs, 1)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-config.MAX_HISTORY:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        messages.append({"role": role, "content": content[:config.MAX_TURN_CHARS]})
    messages.append({"role": "user", "content": f"참고 자료:\n{context}\n\n질문: {question}"})
    return messages


def unique_sources(docs):
    """검색된 순서를 유지하며 같은 발췌는 한 번만 돌려줍니다."""
    seen = set()
    sources = []
    for doc in docs:
        text = excerpt(doc.get("text", ""))
        key = (doc["source"], doc["page"], text)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": doc["source"], "page": doc["page"], "excerpt": text})
    return sources
