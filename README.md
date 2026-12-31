# mysql-rag

MySQL 8.0 공식 문서를 검색해 답하는 로컬 RAG 챗봇입니다. 질문은 외부 API로 보내지 않고 내 GPU에서 처리하며, 답변과 함께 근거가 된 문서와 페이지를 보여 줍니다.

```
PDF → ingest.py → db/ (Chroma) → main.py (FastAPI /ask) ← app.py (Streamlit)
```

- 답변 모델: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (4비트)
- 임베딩 모델: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (한국어 질문으로 영어 문서 검색)

## 설치

Python 3.13 이상과 VRAM 8GB 이상의 NVIDIA GPU를 권장합니다. GPU가 없어도 실행되지만 매우 느립니다.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python checktorch.py
```

`cu132`는 예시입니다. [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 내 드라이버에 맞는 값을 고르세요. `checktorch.py`의 마지막 줄이 `True`면 GPU를 쓸 수 있습니다.

## 실행

```
python download.py          # MySQL 공식 사이트에서 PDF 받기 (약 58MB)
python ingest.py            # 벡터 DB 만들기
python main.py              # API 서버 (http://127.0.0.1:8000)
streamlit run app.py        # 채팅 화면 (다른 터미널에서)
```

- `data/`에 다른 PDF를 넣어도 됩니다. `ingest.py`를 다시 실행하면 바뀐 부분만 반영하고, 중단된 작업은 이어서 처리합니다.
- `data/`에서 PDF를 지운 뒤 `python ingest.py --prune`을 실행하면 그 문서만 DB에서 빠집니다. DB를 통째로 다시 만들려면 `db/` 폴더를 지우세요.
- 채팅 화면은 직전 대화를 함께 보내 이어지는 질문을 이해합니다. 출처를 펼치면 근거 문장과 그 PDF 페이지를 볼 수 있습니다.
- API에는 인증이 없으므로 `127.0.0.1`에서만 사용하세요.

## API

```
POST /ask
{"query": "InnoDB의 기본 격리 수준은?", "history": []}

{"answer": "... [1]", "sources": [{"source": "mysql-8.0-en.pdf", "page": 3143, "excerpt": "..."}]}
```

`history`는 생략할 수 있습니다. 직전 대화(사용자와 답변)를 최대 8개 넣으면 이어지는 질문으로 검색합니다.

| 메서드 | 경로 | 설명 |
|---|---|---|
| `POST` | `/ask` | 답변과 출처 |
| `POST` | `/ask/stream` | 같은 결과를 서버센트 이벤트로 전송 (`sources`, `delta`, `done`) |
| `POST` | `/search` | 답변 없이 찾은 조각과 유사도 |
| `GET` | `/health` | 준비 여부, 조각 수, 모델 이름 |
| `GET` | `/documents` | DB에 들어 있는 PDF |
| `GET` | `/page?source=mysql-8.0-en.pdf&page=3143` | 그 페이지의 PNG |

질문은 1000자까지입니다. 한 번에 하나씩 처리하며, 60초 넘게 기다리면 503을 돌려줍니다. `page`는 PDF 파일의 페이지 순서로, 본문에 인쇄된 번호와 다릅니다. 오류 번호, 변수 이름, 대문자로 적힌 SQL 구는 문서에서 그대로 찾고, 한국어 질문의 자주 쓰는 용어는 임베딩할 때 영어 문서 용어를 덧붙입니다. 찾은 조각 뒤에는 같은 페이지의 나머지와 이어지는 두 페이지를 붙여, 문장이 조각이나 페이지 경계에서 갈라져도 이어 봅니다.

## 설정

환경 변수로 바꿉니다. 나머지 값은 `config.py`에 있습니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `LLM_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | 답변 모델 |
| `EMBED_MODEL` | `BAAI/bge-m3` | 임베딩 모델. 바꾸면 `db/`를 지우고 다시 만들어야 합니다 |
| `EMBED_BATCH_SIZE` | `32` | GPU 메모리가 부족하면 줄이세요 |
| `TOP_K` | `5` | 답변에 쓸 문서 조각 수 |
| `MAX_NEW_TOKENS` | `1024` | 답변 최대 길이 |
| `ADAPTER_PATH` | 없음 | 파인튜닝한 어댑터 폴더 |

## 평가

```
python -m eval.evaluate             # 검색 평가
python -m eval.evaluate --answers   # 답변도 만들어 eval/answers.md에 저장
```

`eval/questions.jsonl`의 질문 24개로, 정답 문구가 든 문서 조각이 상위 5개 안에 있는지 확인합니다. 실패하면 그 문구가 상위 결과에 없는지, 여러 조각에 나뉘었는지를 함께 출력합니다.

| 검색 방식 | 적중률@5 | MRR |
|---|---|---|
| 이전 임베딩 (MiniLM, 128토큰 제한) | 6/24 (25%) | 0.14 |
| bge-m3 | 19/24 (79%) | 0.59 |
| bge-m3 + 오류 번호 정확 검색 | 21/24 (88%) | 0.69 |
| 전체 문서, 용어 힌트, 이어지는 페이지 (현재) | 24/24 (100%) | 0.85 |

앞의 세 줄은 2026-12-17에 전체 25,839개 조각 중 1,594개로 비교한 값입니다. 마지막 줄은 2026-12-31에 같은 질문 24개를 전체 25,839개 조각에서 검색한 값입니다.

## 파인튜닝 (선택)

검색 평가와 답변을 먼저 확인하고, 말투나 답변 형식을 바꿔야 할 때만 사용하세요. 사실 정보는 문서 검색이 담당합니다. 들어 있는 `data/finetune_data.jsonl`은 형식을 보여 주는 예시 3건이므로, 수백 건 이상으로 바꿔야 효과를 기대할 수 있습니다.

```
pip install -r requirements-dev.txt
python finetune.py                  # adapter/ 폴더에 저장
$env:ADAPTER_PATH = "adapter"; python main.py
```

## 테스트

```
pip install -r requirements-dev.txt
python -m pytest
```

모델을 내려받지 않고 실행됩니다.

## 라이선스

코드는 [LICENSE](LICENSE)(Unlicense)를 따릅니다. MySQL 문서는 Oracle의 저작물이며 재배포가 제한되어 저장소에 포함하지 않습니다.
