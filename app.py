"""Streamlit 채팅 화면. API 서버(main.py)가 먼저 실행되어 있어야 합니다."""
import json
import os
import uuid

import requests

import config


def api_base():
    raw = os.getenv("API_URL", "http://127.0.0.1:8000/ask").rstrip("/")
    return raw[:-4] if raw.endswith("/ask") else raw


API_BASE = api_base()
TIMEOUT = (5, 300)

# 빈 화면의 짧은 단추. 값은 실제로 보내는 질문입니다.
SUGGESTIONS = {
    "격리 수준": "InnoDB의 기본 트랜잭션 격리 수준은 무엇인가요?",
    "ERROR 1213": "ERROR 1213은 어떤 오류인가요?",
    "로그 플러시": "innodb_flush_log_at_trx_commit 값을 1로 두면 어떻게 동작하나요?",
    "root 비밀번호": "root 비밀번호를 잊어버렸을 때 어떻게 재설정하나요?",
}


def history_payload(messages):
    payload = []
    for message in messages:
        content = (message.get("content") or "").strip()[:config.MAX_TURN_CHARS]
        role = message.get("role")
        if role in ("user", "assistant") and content:
            payload.append({"role": role, "content": content})
    return payload[-config.MAX_HISTORY:]


def iter_sse(response):
    response.encoding = "utf-8"
    buffer = ""
    for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
        if not chunk:
            continue
        buffer += chunk
        while "\n\n" in buffer:
            block, buffer = buffer.split("\n\n", 1)
            data = "\n".join(
                line[6:] for line in block.splitlines() if line.startswith("data: ")
            )
            if data:
                yield json.loads(data)


def ask(question, history):
    """(텍스트, 출처, 오류)를 순서대로 yield합니다. 오류가 없으면 세 번째 값은 None입니다."""
    body = {"query": question, "history": history}
    try:
        with requests.post(
            f"{API_BASE}/ask/stream", json=body, stream=True, timeout=TIMEOUT
        ) as response:
            if response.status_code == 503:
                detail = "다른 질문을 처리하고 있습니다. 잠시 후 다시 시도해 주세요."
                try:
                    detail = response.json().get("detail", detail)
                except ValueError:
                    pass
                yield "", [], detail
                return
            response.raise_for_status()
            answer, sources = [], []
            for event in iter_sse(response):
                kind = event.get("type")
                if kind == "sources":
                    sources = event.get("sources") or []
                elif kind == "delta":
                    answer.append(event.get("text") or "")
                    yield "".join(answer), sources, None
                elif kind == "error":
                    yield "", [], event.get("detail") or "답변 생성에 실패했습니다."
                    return
                elif kind == "done":
                    final = (event.get("answer") or "".join(answer)).strip()
                    yield final, sources, None if final else "답변이 비어 있습니다."
                    return
            final = "".join(answer).strip()
            yield final, sources, None if final else "답변이 비어 있습니다."
    except requests.ConnectTimeout:
        yield "", [], "API 서버에 연결할 수 없습니다. main.py가 실행 중인지 확인해 주세요."
    except requests.Timeout:
        yield "", [], "답변 시간이 초과되었습니다. 다시 시도해 주세요."
    except requests.ConnectionError:
        yield "", [], "API 서버에 연결할 수 없습니다. main.py가 실행 중인지 확인해 주세요."
    except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError) as error:
        yield "", [], f"오류가 발생했습니다: {error}"


def main():
    import streamlit as st

    def page_image(source, page):
        cache = st.session_state.setdefault("page_cache", {})
        key = (API_BASE, source, page)
        if key not in cache:
            response = requests.get(
                f"{API_BASE}/page", params={"source": source, "page": page}, timeout=60
            )
            response.raise_for_status()
            cache[key] = response.content
        return cache[key]

    def show_sources(sources, message_id):
        for source_index, source in enumerate(sources):
            label = f"{source['source']} · PDF {source['page']}쪽"
            with st.expander(label):
                if source.get("excerpt"):
                    st.text(source["excerpt"])
                if st.button(
                    "페이지 보기",
                    icon=":material/description:",
                    key=f"page-{message_id}-{source_index}",
                ):
                    st.session_state["preview"] = (message_id, source_index)
                preview = st.session_state.get("preview")
                if preview == (message_id, source_index):
                    try:
                        st.image(
                            page_image(source["source"], source["page"]),
                            width="stretch",
                            alt=f"{source['source']} {source['page']}쪽 원문",
                        )
                    except requests.RequestException as error:
                        st.caption(f"페이지를 불러오지 못했습니다: {error}")

    def show(message):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"], message["id"])

    def clear_chat():
        st.session_state["messages"] = []
        st.session_state.pop("preview", None)
        st.session_state.pop("page_cache", None)
        st.session_state.pop("suggestions", None)

    def sidebar():
        with st.sidebar:
            st.subheader("자료")
            try:
                info = requests.get(f"{API_BASE}/health", timeout=3).json()
                if info.get("chunks", 0) == 0:
                    st.warning("검색할 문서가 없습니다. python ingest.py를 실행하세요.")
                else:
                    st.caption(f"검색 가능한 조각 {info['chunks']:,}개")
                st.caption(info.get("llm_model", ""))
                docs = requests.get(f"{API_BASE}/documents", timeout=10)
                docs.raise_for_status()
                for doc in docs.json().get("documents", []):
                    st.caption(f"{doc['source']} · p.{doc['pages']}까지")
            except (requests.RequestException, ValueError):
                st.error(
                    "API 서버에 연결할 수 없습니다. "
                    "다른 터미널에서 python main.py를 실행하세요."
                )
            st.button(
                "대화 지우기",
                icon=":material/delete:",
                width="stretch",
                on_click=clear_chat,
            )

    st.set_page_config(page_title="MySQL 8.0 문서 챗봇")
    st.title("MySQL 8.0 문서 챗봇")
    st.caption("공식 문서에서 찾은 내용만 근거로 답합니다. 이어서 물으면 앞 대화를 함께 봅니다.")
    sidebar()

    history = st.session_state.setdefault("messages", [])
    for message in history:
        show(message)

    prompt = st.chat_input(
        placeholder="MySQL 8.0에 대해 물어보세요",
        max_chars=config.MAX_QUERY_CHARS,
        submit_mode="disable",
        key="chat",
    )
    if not history:
        suggestions = st.empty()
        with suggestions.container():
            picked = st.pills("예시 질문", list(SUGGESTIONS), key="suggestions")
        if not prompt and picked:
            prompt = SUGGESTIONS[picked]
        if prompt:
            suggestions.empty()

    if not prompt:
        return

    prior = history_payload(history)
    user_message = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    history.append(user_message)
    show(user_message)
    failed = None
    sources = []
    answer = ""

    def pieces():
        nonlocal failed, sources, answer
        previous = ""
        for partial, found, error in ask(prompt, prior):
            sources = found
            failed = error
            if error:
                return
            answer = partial.strip()
            chunk = partial[len(previous):] if partial.startswith(previous) else ""
            previous = partial
            if chunk:
                yield chunk

    with st.chat_message("assistant"):
        with st.status("문서를 찾는 중", type="compact") as status:
            streamed = st.write_stream(pieces(), cursor=":primary[▍]")
            if failed:
                status.update(label="답변 실패", state="error")
            else:
                status.update(label="문서에서 찾음", state="complete")
        if failed or not (answer or streamed or "").strip():
            st.error(failed or "답변을 만들지 못했습니다.")
            return
        answer = (answer or streamed).strip()
        assistant = {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
        history.append(assistant)
        show_sources(sources, assistant["id"])


if __name__ == "__main__":
    main()
