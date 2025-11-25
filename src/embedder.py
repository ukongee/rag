from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL_NAME
from .loader import NewsDoc


class EmbeddingModel:
    def __init__(self):
        # BGE-M3: 다국어 지원, 8192 토큰, prefix 불필요
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def embed_passages(self, docs: List[NewsDoc]) -> np.ndarray:
        texts = [f"{d.title}\n{d.text}" for d in docs]
        emb = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # 코사인 거리 계산 편하게
        )
        return emb  # shape: (num_docs, dim)

    def embed_query(self, query: str) -> np.ndarray:
        emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return emb[0]  # shape: (dim,)

