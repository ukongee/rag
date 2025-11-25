from pathlib import Path

# 데이터 경로
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
NEWS_RAW_DIR = DATA_DIR / "news_raw"

# 임베딩 모델 (다국어 지원, 8192 토큰)
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# 검색 관련 설정
TOP_K = 5
ALPHA_RECENCY = 0.3  # 최종 점수 = sim + ALPHA_RECENCY * recency_score

