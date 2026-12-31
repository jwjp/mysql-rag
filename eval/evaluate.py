"""검색 품질 평가. 정답 문구가 모두 든 청크가 상위 K개 안에 있으면 성공입니다.

실행: python -m eval.evaluate          검색만 평가
      python -m eval.evaluate --answers 답변도 생성해 eval/answers.md에 저장
"""
import argparse
import json
import re
from pathlib import Path

import config
from rag import Embedder, Store, build_messages, unique_sources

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


def failure_note(docs, expect):
    """적중하지 못한 이유를 한 줄로 돌려줍니다. 적중하면 빈 문자열입니다."""
    if first_hit(docs, expect):
        return ""
    blob = "\n".join(normalize(doc["text"]) for doc in docs)
    missing = [phrase for phrase in expect if normalize(phrase) not in blob]
    if missing:
        return "없음: " + ", ".join(missing)
    return "한 청크에 모이지 않음"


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
    for (case, docs), rank in zip(results, ranks):
        label = f"{rank}위" if rank else f"실패 ({failure_note(docs, case['expect'])})"
        print(f"{label}  {case['question']}")
    hits = [r for r in ranks if r]
    print(f"\n적중률@{config.TOP_K}: {len(hits)}/{len(cases)} ({len(hits) / len(cases):.0%})")
    print(f"MRR: {sum(1 / r for r in hits) / len(cases):.2f}")

    if args.answers:
        from llm import Generator

        generate = Generator()
        with open(FOLDER / "answers.md", "w", encoding="utf-8") as out:
            for (case, docs), rank in zip(results, ranks):
                answer = generate(build_messages(case["question"], docs))
                note = "" if rank else f"\n\n검색: {failure_note(docs, case['expect'])}"
                cited = ", ".join(
                    f"{item['source']} p.{item['page']}" for item in unique_sources(docs)
                )
                out.write(f"## {case['question']}\n\n{answer}{note}\n\n출처: {cited}\n\n")
        print("답변 저장: eval/answers.md")


if __name__ == "__main__":
    main()
