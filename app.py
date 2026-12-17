"""Streamlit 채팅 화면. API 서버(main.py)가 먼저 실행되어 있어야 합니다."""
import os

import requests
import streamlit as st

from config import MAX_QUERY_CHARS

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")
TIMEOUT = 300


def ask(question):
    """(답변, 출처, 성공 여부)를 돌려줍니다."""
    try:
        response = requests.post(API_URL, json={"query": question}, timeout=TIMEOUT)
        if response.status_code == 503:
            return response.json()["detail"], [], False
        response.raise_for_status()
        data = response.json()
        return data["answer"], data["sources"], True
    except requests.Timeout:
        return "답변 시간이 초과되었습니다. 다시 시도해 주세요.", [], False
    except requests.ConnectionError:
        return "API 서버에 연결할 수 없습니다. main.py가 실행 중인지 확인해 주세요.", [], False
    except (requests.RequestException, ValueError, KeyError) as error:
        return f"오류가 발생했습니다: {error}", [], False


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("출처: " + ", ".join(
                f"{s['source']} p.{s['page']}" for s in message["sources"]
            ))


st.set_page_config(page_title="MySQL 8.0 문서 챗봇")
st.title("MySQL 8.0 문서 챗봇")

history = st.session_state.setdefault("messages", [])
for item in history:
    show(item)

if question := st.chat_input("MySQL 8.0에 대해 물어보세요", max_chars=MAX_QUERY_CHARS):
    user_message = {"role": "user", "content": question}
    history.append(user_message)
    show(user_message)
    with st.spinner("문서를 찾아 답변하는 중..."):
        answer, sources, ok = ask(question)
    if ok:
        reply = {"role": "assistant", "content": answer, "sources": sources}
        history.append(reply)
        show(reply)
    else:
        st.error(answer)
