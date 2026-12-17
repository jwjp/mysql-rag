"""문서 분할, 저장, 검색, 프롬프트 구성."""
import hashlib
import re

import chromadb

import config

SYSTEM_PROMPT = (
    "당신은 MySQL 8.0 데이터베이스 전문가입니다. 제공된 참고 자료만 근거로 명확하게 답변하세요. "
    "참고 자료에 답이 없으면 추측하지 말고 자료에서 찾지 못했다고 말하세요. "
    "SQL 구문, 오류 코드, 변수 이름은 참고 자료의 표기를 그대로 사용하세요. "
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


def error_phrases(query):
    """오류 문서에서 해당 항목을 정확히 찾을 문구를 만듭니다."""
    numbers = [f"Error number: {n.upper()};" for n in _ERROR_NUMBER.findall(query)]
    symbols = [f"Symbol: {s};" for s in _ERROR_SYMBOL.findall(query)]
    return list(dict.fromkeys(numbers + symbols))


def is_useful(text):
    """너무 짧은 조각과 목차를 걸러냅니다."""
    return len(text.strip()) >= 20 and len(_LEADER.findall(text)) < 3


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
                "metadata": {"source": source, "page": page},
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
        """의미로 검색하되, 오류 번호나 심볼이 있으면 정확히 일치하는 항목을 앞에 둡니다."""
        k = k or config.TOP_K
        vector = self.embed([query])
        docs = []
        for phrase in error_phrases(query):
            # 항목이 청크 경계에 걸치면 겹친 두 조각에 나뉘어 있습니다.
            docs += self._query(vector, 2, where_document={"$contains": phrase})
        docs += self._query(vector, k)
        return list({d["id"]: d for d in docs}.values())[:k]

    def _query(self, vector, k, **filters):
        found = self.collection.query(
            query_embeddings=vector, n_results=k, include=["documents", "metadatas"], **filters
        )
        return [
            {"id": key, "text": text, "source": meta["source"], "page": meta["page"]}
            for key, text, meta in zip(
                found["ids"][0], found["documents"][0], found["metadatas"][0]
            )
        ]


def build_messages(question, docs):
    context = "\n\n".join(
        f"[{i}] {d['source']} p.{d['page']}\n{d['text']}" for i, d in enumerate(docs, 1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"참고 자료:\n{context}\n\n질문: {question}"},
    ]


def unique_sources(docs):
    """검색된 순서를 유지하며 같은 페이지는 한 번만 표시합니다."""
    pages = dict.fromkeys((d["source"], d["page"]) for d in docs)
    return [{"source": source, "page": page} for source, page in pages]
