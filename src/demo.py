from .loader import load_news_docs
from .embedder import EmbeddingModel
from .retriever import compute_recency_scores, retrieve_baseline, retrieve_recency, retrieve_agent


def pretty_print(results, title: str):
    print(f"\n===== {title} =====")
    for r in results:
        d = r.doc
        print(
            f"[score={r.score:.4f} | sim={r.sim:.4f} | recency={r.recency_score:.3f}] "
            f"{d.timestamp} | {d.event_id} | v{d.version} | {d.title}"
        )


def main():
    # 1) 문서 로딩
    docs = load_news_docs()
    if not docs:
        print("⚠️ data/news_raw 폴더에 아직 뉴스 .txt 파일이 없습니다.")
        print("   파일명을 {event}__{timestamp}__v{version}.txt 형식으로 넣어주세요.")
        return

    print(f"Loaded {len(docs)} docs.")

    # 2) 임베딩
    embedder = EmbeddingModel()
    doc_embs = embedder.embed_passages(docs)

    # 3) recency score 계산
    recency_scores = compute_recency_scores(docs)

    # 4) 쿼리 입력
    query = input("\n검색할 쿼리를 입력하세요: ")

    query_emb = embedder.embed_query(query)

    # 5) 세 가지 방식 비교
    base_results = retrieve_baseline(query_emb, doc_embs, docs)
    recency_results = retrieve_recency(query_emb, doc_embs, docs, recency_scores)
    agent_results = retrieve_agent(query, query_emb, doc_embs, docs, recency_scores)

    pretty_print(base_results, "Baseline (순수 유사도)")
    pretty_print(recency_results, "Recency (유사도 + 시간 가중)")
    pretty_print(agent_results, "Agent (쿼리 기반 선택)")


if __name__ == "__main__":
    main()

