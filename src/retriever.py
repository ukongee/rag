from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .config import ALPHA_RECENCY, TOP_K
from .loader import NewsDoc


@dataclass
class RankedResult:
    doc: NewsDoc
    score: float
    sim: float
    recency_score: float


def compute_recency_scores(docs: List[NewsDoc]) -> np.ndarray:
    """
    timestamp를 [0,1] 범위로 정규화하여 recency_score로 사용.
    가장 오래된 문서: 0.0
    가장 최신 문서: 1.0
    """
    ts_values = np.array([d.timestamp.timestamp() for d in docs], dtype=float)
    t_min, t_max = ts_values.min(), ts_values.max()
    if t_max == t_min:
        return np.zeros_like(ts_values)
    return (ts_values - t_min) / (t_max - t_min)


def retrieve_baseline(
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    top_k: int = TOP_K,
) -> List[RankedResult]:
    cos = cosine_similarity(query_emb.reshape(1, -1), doc_embs)[0]
    idxs = np.argsort(-cos)[:top_k]
    results = [
        RankedResult(doc=docs[i], score=float(cos[i]), sim=float(cos[i]), recency_score=0.0)
        for i in idxs
    ]
    return results


def retrieve_recency(
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    alpha: float = ALPHA_RECENCY,
    top_k: int = TOP_K,
) -> List[RankedResult]:
    """
    최종 점수 = sim + alpha * recency_score
    """
    cos = cosine_similarity(query_emb.reshape(1, -1), doc_embs)[0]
    final_score = cos + alpha * recency_scores
    idxs = np.argsort(-final_score)[:top_k]

    results = []
    for i in idxs:
        results.append(
            RankedResult(
                doc=docs[i],
                score=float(final_score[i]),
                sim=float(cos[i]),
                recency_score=float(recency_scores[i]),
            )
        )
    return results


RECENCY_KEYWORDS = ["latest", "update", "최근", "최신", "속보", "요즘", "오늘", "up-to-date", "new"]


def needs_latest(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in RECENCY_KEYWORDS)


def retrieve_agent(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    alpha: float = ALPHA_RECENCY,
    top_k: int = TOP_K,
) -> List[RankedResult]:
    """
    간단한 Agent 전략:
    - 쿼리에 'latest/최근/최신/속보' 같은 단어가 있으면 Recency-aware로 바로 검색
    - 아니면 Baseline 검색
    (필요하면 여기서 2단계 검색, 쿼리 재작성 로직을 더 넣을 수 있음)
    """
    if needs_latest(query):
        return retrieve_recency(query_emb, doc_embs, docs, recency_scores, alpha, top_k)
    else:
        return retrieve_baseline(query_emb, doc_embs, docs, top_k)


# Query-aware Re-ranking을 위한 설정
ALPHA_HIGH = 0.7   # 최신성 쿼리일 때 recency 가중치
ALPHA_LOW = 0.1    # 일반 쿼리일 때 recency 가중치


def retrieve_query_aware_rerank(
    query: str,
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    docs: List[NewsDoc],
    recency_scores: np.ndarray,
    top_k: int = TOP_K,
    candidate_k: int = 30,
) -> List[RankedResult]:
    """
    Query-aware Re-ranking 전략:
    1단계: Dense retrieval로 Top-N 후보 가져오기
    2단계: 쿼리 의도 분석 (최신성 키워드 탐지)
    3단계: 의도에 따라 alpha를 동적으로 조절하여 재정렬
    
    - '최근/최신/요즘' 등 → alpha를 높여서 recency 강하게 반영
    - 일반 쿼리 → alpha를 낮춰서 유사도 위주
    """
    # 1단계: 코사인 유사도 계산
    cos = cosine_similarity(query_emb.reshape(1, -1), doc_embs)[0]
    
    # 후보 풀 가져오기 (candidate_k개)
    candidate_idxs = np.argsort(-cos)[:candidate_k]
    
    # 2단계: 쿼리 의도 분석
    if needs_latest(query):
        alpha = ALPHA_HIGH  # 최신성 강조
    else:
        alpha = ALPHA_LOW   # 유사도 위주
    
    # 3단계: 후보들에 대해 최종 점수 계산 및 재정렬
    candidate_scores = []
    for idx in candidate_idxs:
        final_score = cos[idx] + alpha * recency_scores[idx]
        candidate_scores.append((idx, final_score, cos[idx], recency_scores[idx]))
    
    # 최종 점수로 정렬
    candidate_scores.sort(key=lambda x: -x[1])
    
    # Top-K 반환
    results = []
    for idx, final_score, sim, rec_score in candidate_scores[:top_k]:
        results.append(
            RankedResult(
                doc=docs[idx],
                score=float(final_score),
                sim=float(sim),
                recency_score=float(rec_score),
            )
        )
    return results

