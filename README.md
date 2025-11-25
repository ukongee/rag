# RAG News Recency Experiment

뉴스 기사의 **시간 정보(recency)**를 활용한 RAG 검색 실험 프로젝트입니다.

## 프로젝트 구조

```
rag_news_recency/
├── data/
│   └── news_raw/          # 뉴스 .txt 파일을 넣는 폴더
├── src/
│   ├── __init__.py
│   ├── config.py          # 설정값 (경로, 모델명, 하이퍼파라미터)
│   ├── loader.py          # 뉴스 파일 로딩 및 파싱
│   ├── embedder.py        # 임베딩 모듈 (multilingual-e5-base)
│   ├── retriever.py       # 검색 모듈 (Baseline, Recency, Agent)
│   └── demo.py            # 전체 파이프라인 실행 스크립트
├── requirements.txt
└── README.md
```

## 설치

```bash
cd rag_news_recency
pip install -r requirements.txt
```

## 뉴스 데이터 준비

### 파일명 형식

```
{event_id}__{timestamp}__v{version}.txt
```

예시:
- `fire_gangwon__2024-03-05T10-00__v1.txt`
- `fire_gangwon__2024-03-05T12-30__v2.txt`
- `fire_gangwon__2024-03-06T09-15__v3.txt`

### 파일 내용 형식

```
강원도 산불, 1명 사망 10명 부상
강원도 ○○시 일대에서 발생한 대형 산불로 인해 인명 피해가 발생했다. ...
(이하 본문)
```

- **1번째 줄**: 기사 제목
- **2번째 줄부터**: 본문

## 실행

```bash
python -m src.demo
```

## 검색 방식

### 1. Baseline (순수 유사도)
쿼리와 문서 간 코사인 유사도만 사용

### 2. Recency (유사도 + 시간 가중)
```
최종 점수 = similarity + ALPHA_RECENCY * recency_score
```
- `recency_score`: 0.0 (가장 오래됨) ~ 1.0 (가장 최신)
- `ALPHA_RECENCY`: 기본값 0.3

### 3. Agent (쿼리 기반 선택)
쿼리에 "최신", "최근", "속보", "latest" 등의 키워드가 있으면 Recency 방식 사용, 없으면 Baseline 사용

## 설정 변경

`src/config.py`에서 다음 값들을 조정할 수 있습니다:

- `EMBEDDING_MODEL_NAME`: 임베딩 모델 (기본: `intfloat/multilingual-e5-base`)
- `TOP_K`: 검색 결과 개수 (기본: 5)
- `ALPHA_RECENCY`: 시간 가중치 (기본: 0.3)

