from dataclasses import dataclass
from typing import List, Dict, Optional, Callable

import numpy as np

from .config import TOP_K
from .loader import NewsDoc, load_news_docs
from .embedder import EmbeddingModel
from .retriever import (
    RankedResult,
    compute_recency_scores,
    retrieve_baseline,
    retrieve_recency,
    retrieve_agent,
    retrieve_query_aware_rerank,
)


@dataclass
class EvalQuery:
    query: str
    event_id: str  # 정답이 속한 사건 그룹


# 평가용 쿼리 세트 (최신성 쿼리 + 일반 쿼리 혼합)
EVAL_QUERIES: List[EvalQuery] = [
    # 최신성 의도가 명확한 쿼리 (recency 키워드 포함)
    EvalQuery("최근 삼성전자 주가 알려줘", "samsung_stock"),
    EvalQuery("삼전 주가 최신 시황 알려줘", "samsung_stock"),
    EvalQuery("요즘 삼성전자 주가 분위기 어때?", "samsung_stock"),
    EvalQuery("최근 코스피에서 삼성전자 흐름이 궁금해", "samsung_stock"),
    EvalQuery("삼성전자 오늘 주가 어때?", "samsung_stock"),
    EvalQuery("삼성전자 최신 뉴스 보여줘", "samsung_stock"),
    
    # 일반 쿼리 (recency 키워드 없음) - 여전히 최신 문서가 정답
    EvalQuery("삼성전자 주가 정보 알려줘", "samsung_stock"),
    EvalQuery("삼전 시세 궁금해", "samsung_stock"),
    EvalQuery("삼성전자 주식 상황이 어떻게 돼?", "samsung_stock"),
    EvalQuery("코스피 삼성전자 흐름 분석해줘", "samsung_stock"),
    EvalQuery("삼성전자 투자 전망은?", "samsung_stock"),
    EvalQuery("삼전 주가 동향 설명해줘", "samsung_stock"),
]


@dataclass
class Metrics:
    hit1: float
    hit3: float
    mrr: float
    ndcg5: float


def build_latest_doc_by_event(docs: List[NewsDoc]) -> Dict[str, NewsDoc]:
    """
    같은 event_id 안에서 timestamp가 가장 최근인 문서를 정답으로 사용.
    """
    latest: Dict[str, NewsDoc] = {}
    for d in docs:
        prev = latest.get(d.event_id)
        if prev is None or d.timestamp > prev.timestamp:
            latest[d.event_id] = d
    return latest


def compute_rank_of_doc(results: List[RankedResult], gt_doc_id: int) -> Optional[int]:
    """
    RankedResult 리스트 안에서 정답 doc_id의 순위를 1부터 시작하는 정수로 반환.
    없으면 None.
    """
    for i, r in enumerate(results, start=1):
        if r.doc.doc_id == gt_doc_id:
            return i
    return None


StrategyFn = Callable[
    [str, np.ndarray, np.ndarray, List[NewsDoc], np.ndarray, int],
    List[RankedResult],
]


def baseline_strategy(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    top_k: int,
) -> List[RankedResult]:
    return retrieve_baseline(query_emb, doc_embs, docs, top_k)


def recency_strategy(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    top_k: int,
) -> List[RankedResult]:
    return retrieve_recency(query_emb, doc_embs, docs, recency_scores, top_k=top_k)


def agent_strategy(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    top_k: int,
) -> List[RankedResult]:
    return retrieve_agent(query, query_emb, doc_embs, docs, recency_scores, top_k=top_k)


def query_aware_rerank_strategy(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    top_k: int,
) -> List[RankedResult]:
    return retrieve_query_aware_rerank(query, query_emb, doc_embs, docs, recency_scores, top_k=top_k)


def eval_strategy(
    name: str,
    strategy_fn: StrategyFn,
    queries: List[EvalQuery],
    docs: List[NewsDoc],
    doc_embs: np.ndarray,
    recency_scores: np.ndarray,
    embedder: EmbeddingModel,
    latest_by_event: Dict[str, NewsDoc],
    top_k: int = TOP_K,
) -> Metrics:
    ranks: List[Optional[int]] = []

    print(f"\n===== 전략: {name} 평가 시작 (top_k={top_k}) =====")

    for q in queries:
        if q.event_id not in latest_by_event:
            print(f"⚠️ event_id='{q.event_id}' 에 해당하는 문서 없음 (쿼리: {q.query})")
            ranks.append(None)
            continue

        gt_doc = latest_by_event[q.event_id]
        gt_id = gt_doc.doc_id

        query_emb = embedder.embed_query(q.query)
        results = strategy_fn(q.query, query_emb, doc_embs, docs, recency_scores, top_k)

        rank = compute_rank_of_doc(results, gt_id)
        ranks.append(rank)

        if rank is None:
            print(f"[{name}] '{q.query}' → 정답(doc_id={gt_id})을 top-{top_k} 안에서 찾지 못함")
        else:
            print(f"[{name}] '{q.query}' → 정답 rank={rank}")

    n = len(queries)
    hit1 = sum(1 for r in ranks if r is not None and r <= 1) / n
    hit3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    mrr = sum((1.0 / r) if r is not None else 0.0 for r in ranks) / n

    def dcg_at_5(rank: Optional[int]) -> float:
        if rank is None or rank > 5:
            return 0.0
        return 1.0 / np.log2(rank + 1)

    ndcg5 = sum(dcg_at_5(r) for r in ranks) / n

    print(f"\n---- {name} 최종 Metric ----")
    print(f"Hit@1  = {hit1:.3f}")
    print(f"Hit@3  = {hit3:.3f}")
    print(f"MRR    = {mrr:.3f}")
    print(f"NDCG@5 = {ndcg5:.3f}")

    return Metrics(hit1=hit1, hit3=hit3, mrr=mrr, ndcg5=ndcg5)


def run_eval_all():
    """
    전체 파이프라인: 문서 로드 → 임베딩 → recency 점수 → 세 전략 평가
    """
    docs = load_news_docs()
    if not docs:
        print("⚠️ data/news_raw 폴더에 뉴스 .txt 파일이 없습니다.")
        return

    print(f"Loaded {len(docs)} docs.")

    embedder = EmbeddingModel()
    doc_embs = embedder.embed_passages(docs)
    recency_scores = compute_recency_scores(docs)
    latest_by_event = build_latest_doc_by_event(docs)

    print("\n[정답(최신 문서) 목록]")
    for eid, d in latest_by_event.items():
        print(f"  - event_id={eid} → doc_id={d.doc_id}, ts={d.timestamp}, title={d.title}")

    metrics_baseline = eval_strategy(
        "Baseline",
        baseline_strategy,
        EVAL_QUERIES,
        docs,
        doc_embs,
        recency_scores,
        embedder,
        latest_by_event,
        top_k=TOP_K,
    )

    metrics_recency = eval_strategy(
        "Recency",
        recency_strategy,
        EVAL_QUERIES,
        docs,
        doc_embs,
        recency_scores,
        embedder,
        latest_by_event,
        top_k=TOP_K,
    )

    metrics_agent = eval_strategy(
        "Agent",
        agent_strategy,
        EVAL_QUERIES,
        docs,
        doc_embs,
        recency_scores,
        embedder,
        latest_by_event,
        top_k=TOP_K,
    )

    metrics_rerank = eval_strategy(
        "QueryAwareRerank",
        query_aware_rerank_strategy,
        EVAL_QUERIES,
        docs,
        doc_embs,
        recency_scores,
        embedder,
        latest_by_event,
        top_k=TOP_K,
    )

    print("\n" + "=" * 60)
    print("              📊 전체 전략 비교 요약")
    print("=" * 60)
    print(f"{'전략':<20} {'Hit@1':>8} {'Hit@3':>8} {'MRR':>8} {'NDCG@5':>8}")
    print("-" * 60)
    print(
        f"{'Baseline':<20} {metrics_baseline.hit1:>8.3f} {metrics_baseline.hit3:>8.3f} "
        f"{metrics_baseline.mrr:>8.3f} {metrics_baseline.ndcg5:>8.3f}"
    )
    print(
        f"{'Recency':<20} {metrics_recency.hit1:>8.3f} {metrics_recency.hit3:>8.3f} "
        f"{metrics_recency.mrr:>8.3f} {metrics_recency.ndcg5:>8.3f}"
    )
    print(
        f"{'Agent':<20} {metrics_agent.hit1:>8.3f} {metrics_agent.hit3:>8.3f} "
        f"{metrics_agent.mrr:>8.3f} {metrics_agent.ndcg5:>8.3f}"
    )
    print(
        f"{'QueryAwareRerank':<20} {metrics_rerank.hit1:>8.3f} {metrics_rerank.hit3:>8.3f} "
        f"{metrics_rerank.mrr:>8.3f} {metrics_rerank.ndcg5:>8.3f}"
    )
    print("=" * 60)

