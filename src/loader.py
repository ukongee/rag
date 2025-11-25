from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

from .config import NEWS_RAW_DIR


@dataclass
class NewsDoc:
    doc_id: int
    event_id: str
    timestamp: datetime
    version: int
    title: str
    text: str


def parse_filename(path: Path) -> tuple[str, datetime, int]:
    """
    파일명 형식: {event_id}__{timestamp}__v{version}.txt
    예: fire_gangwon__2024-03-05T10-00__v1.txt
    """
    stem = path.stem  # 확장자 제거
    try:
        event_part, ts_part, ver_part = stem.split("__")
        # timestamp 문자열을 datetime으로 변환
        ts = datetime.strptime(ts_part, "%Y-%m-%dT%H-%M")
        # 'v1' → 1
        version = int(ver_part.replace("v", ""))
        return event_part, ts, version
    except Exception as e:
        raise ValueError(f"파일명 형식이 잘못되었습니다: {path.name} ({e})")


def load_news_docs() -> List[NewsDoc]:
    """
    news_raw 폴더에서 모든 .txt 파일을 읽어서 NewsDoc 리스트로 반환.
    """
    docs: List[NewsDoc] = []
    NEWS_RAW_DIR.mkdir(parents=True, exist_ok=True)

    paths = sorted(NEWS_RAW_DIR.glob("*.txt"))
    doc_id = 0

    for p in paths:
        event_id, ts, ver = parse_filename(p)
        with p.open("r", encoding="utf-8") as f:
            lines = f.read().strip().splitlines()

        if not lines:
            continue

        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()

        docs.append(
            NewsDoc(
                doc_id=doc_id,
                event_id=event_id,
                timestamp=ts,
                version=ver,
                title=title,
                text=body if body else title,  # 본문 없으면 제목이라도
            )
        )
        doc_id += 1

    return docs

