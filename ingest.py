"""data/ 폴더의 PDF를 벡터 DB에 저장합니다. 다시 실행하면 바뀐 부분만 반영합니다."""
import argparse
import sys
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

import config
from rag import Embedder, Store, split_pages


def prune_missing(store, names):
    """names에 없는 문서를 DB에서 지우고, 지운 문서 이름을 돌려줍니다."""
    removed = []
    for item in store.sources():
        if item["source"] not in names:
            store.delete_source(item["source"])
            removed.append(item["source"])
    return removed


def read_pages(path):
    with pymupdf.open(path) as pdf:
        return [(number, page.get_text()) for number, page in enumerate(pdf, 1)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="data/의 PDF를 벡터 DB에 반영합니다.")
    parser.add_argument(
        "--prune", action="store_true", help="data/에 없는 PDF의 조각을 DB에서 지웁니다."
    )
    args = parser.parse_args(argv)
    files = sorted(p for p in Path(config.DATA_DIR).glob("*") if p.suffix.lower() == ".pdf")
    if not files and not args.prune:
        print(f"'{config.DATA_DIR}' 폴더에 PDF가 없습니다. python download.py를 먼저 실행하세요.")
        return 1

    store = Store(Embedder())
    if args.prune:
        for name in prune_missing(store, {path.name for path in files}):
            print(f"{name}: 삭제")
    if not files:
        print(f"DB 청크 수: {store.count()}")
        return 0
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    failed = []
    for path in files:
        print(f"{path.name}: 읽는 중")
        try:
            chunks = split_pages(path.name, read_pages(path), splitter)
            if not chunks:
                raise ValueError("텍스트를 찾지 못했습니다.")
            with tqdm(total=len({c["id"] for c in chunks}), unit="chunk") as bar:
                added, removed = store.sync(path.name, chunks, progress=bar.update)
            print(f"{path.name}: 추가 {added}, 삭제 {removed}, 전체 {len(chunks)}")
        except Exception as error:
            print(f"{path.name}: 실패 - {error}")
            failed.append(path.name)

    print(f"DB 청크 수: {store.count()}")
    if failed:
        print(f"실패한 파일: {', '.join(failed)} (다시 실행하면 이어서 처리합니다)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
