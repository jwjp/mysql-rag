"""검색 품질 평가. 정답 문구가 모두 든 청크가 상위 K개 안에 있으면 성공입니다.

실행: python -m eval.evaluate          검색만 평가
      python -m eval.evaluate --answers 답변도 생성해 eval/answers.md에 저장
"""
import argparse
import json
import re
from pathlib import Path

import config
from rag import Embedder, Store, build_messages

FOLDER = Path(__file__).parent


def normalize(text):
    return re.sub(r"\s+", " ", text).lower()


def first_hit(docs, expect):
    """정답 청크의 순위(1부터). 없으면 None."""
    wanted = [normalize(e) for e in expect]
    for rank, doc in enumerate(docs, 1):
        text = normalize(doc["text"])
        if all(w in text for w in wanted):
            return rank
    return None


def load_cases():
    lines = (FOLDER / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="답변도 생성")
    args = parser.parse_args()

    store, cases = Store(Embedder()), load_cases()
    if store.count() == 0:
        raise SystemExit("벡터 DB가 비어 있습니다. python ingest.py를 먼저 실행하세요.")
    results = [(case, store.search(case["question"])) for case in cases]
    ranks = [first_hit(docs, case["expect"]) for case, docs in results]
    for (case, _), rank in zip(results, ranks):
        print(f"{'실패' if rank is None else f'{rank}위'}  {case['question']}")
    hits = [r for r in ranks if r]
    print(f"\n적중률@{config.TOP_K}: {len(hits)}/{len(cases)} ({len(hits) / len(cases):.0%})")
    print(f"MRR: {sum(1 / r for r in hits) / len(cases):.2f}")

    if args.answers:
        from llm import Generator

        generate = Generator()
        with open(FOLDER / "answers.md", "w", encoding="utf-8") as out:
            for case, docs in results:
                answer = generate(build_messages(case["question"], docs))
                out.write(f"## {case['question']}\n\n{answer}\n\n")
        print("답변 저장: eval/answers.md")


if __name__ == "__main__":
    main()
