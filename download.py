"""MySQL 공식 사이트에서 PDF 문서를 data/ 폴더로 내려받습니다."""
from pathlib import Path

import requests
from tqdm import tqdm

import config

BASE_URL = "https://downloads.mysql.com/docs/"
FILES = {
    "mysql-8.0-en.pdf": "refman-8.0-en.pdf",
    "mysql-8.0-relnotes-en.pdf": "mysql-8.0-relnotes-en.pdf",
    "mysql-errors-8.0-en.pdf": "mysql-errors-8.0-en.pdf",
}


def download(url, target):
    partial = target.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0))
        with open(partial, "wb") as out, tqdm(
            total=size or None, unit="B", unit_scale=True, desc=target.name
        ) as bar:
            for block in response.iter_content(1 << 20):
                out.write(block)
                bar.update(len(block))
    # 끝까지 받은 파일만 정식 이름으로 바꿉니다.
    partial.replace(target)


def main():
    folder = Path(config.DATA_DIR)
    folder.mkdir(exist_ok=True)
    for name, remote in FILES.items():
        target = folder / name
        if target.exists():
            print(f"{name}: 이미 있음 (새로 받으려면 파일을 지우세요)")
        else:
            download(BASE_URL + remote, target)


if __name__ == "__main__":
    main()
