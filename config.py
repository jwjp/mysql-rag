"""모든 스크립트가 함께 쓰는 설정. 환경 변수로 바꿀 수 있습니다."""
import os

# 답변 모델. 기본값은 8GB VRAM에서 4비트로 실행할 수 있는 크기입니다.
DEFAULT_LLM = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_LLM_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_LLM)
LLM_REVISION = os.getenv("LLM_REVISION") or (
    DEFAULT_LLM_REVISION if LLM_MODEL == DEFAULT_LLM else None
)
# finetune.py로 만든 어댑터 경로. 비워 두면 기본 모델만 사용합니다.
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "")

# 임베딩 모델. 바꾸면 ingest.py를 다시 실행해야 합니다.
DEFAULT_EMBED = "BAAI/bge-m3"
DEFAULT_EMBED_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
EMBED_MODEL = os.getenv("EMBED_MODEL", DEFAULT_EMBED)
EMBED_REVISION = os.getenv("EMBED_REVISION") or (
    DEFAULT_EMBED_REVISION if EMBED_MODEL == DEFAULT_EMBED else None
)
EMBED_MAX_TOKENS = 1024  # 1000자 청크가 잘리지 않는 길이
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

DATA_DIR = os.getenv("DATA_DIR", "data")
DB_DIR = os.getenv("DB_DIR", "db")
COLLECTION = "mysql_docs"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = int(os.getenv("TOP_K", "5"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "1024"))
MAX_QUERY_CHARS = 1000
# 이어지는 질문으로 주고받는 이전 대화의 상한
MAX_HISTORY = 8
MAX_TURN_CHARS = 8000
# 답변 아래에 보여 주는 근거 본문의 길이
EXCERPT_CHARS = 800
