"""Project configuration: every tunable lives in `Config`."""
import hashlib
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Bump when the cleaning / text-building logic changes: it is part of the cache key,
# so every cached artifact (parquet, embeddings, Qdrant collection) is rebuilt.
DATA_VERSION = "v2"
# Bump when the Qdrant schema changes (named vectors, sparse vectors): rebuilds only the collection.
INDEX_VERSION = "v3"


@dataclass
class Config:
    # Paths (relative to the project root; run the notebook / app from there)
    data_dir: Path = Path("data")
    kaggle_dataset: str = "promptcloud/amazon-product-dataset-2020"
    raw_csv: Path = Path("data/raw/amazon_product_2020.csv")
    force_rebuild: bool = False                                # True = ignore all caches
    image_dir: Path = Path("data/images")
    qdrant_path: Path = Path("data/qdrant")                   # local on-disk mode, no Docker

    # Data
    sample_size: int | None = None                             # None = whole file (~10k products)
    seed: int = 42

    # Embeddings
    clip_model: str = "openai/clip-vit-base-patch32"           # 512-dim, image + cross-modal search
    embed_dim: int = 512
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2" # 384-dim, dedicated text→text search
    text_dim: int = 384
    batch_size: int = 64

    sparse_model: str = "Qdrant/bm25"                          # fastembed BM25 (sparse, exact terms)

    # Retrieval
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidates: int = 30                                       # hits per branch fused by RRF, and fed to the reranker
    retrieval_mode: str = "hybrid"                             # clip | clip_text | dense | bm25 | hybrid
    rerank: bool = True

    # Vector DB
    collection_prefix: str = "amazon_products"

    # LLM (Mistral API). Mixtral was retired from the API; Mistral Small 3 is open-weight (Apache 2.0)
    llm_model: str = "mistral-small-latest"
    temperature: float = 0.2
    top_k: int = 5
    judge_model: str = "mistral-large-latest"                  # different model from the answerer

    @property
    def cache_key(self) -> str:
        """Short hash of everything that changes the cached data."""
        spec = f"{DATA_VERSION}|{self.sample_size}|{self.seed}|{self.clip_model}|{self.text_model}"
        return hashlib.md5(spec.encode()).hexdigest()[:8]

    @property
    def clean_parquet(self) -> Path:
        return self.data_dir / f"products_clean_{self.cache_key}.parquet"

    @property
    def collection(self) -> str:
        return f"{self.collection_prefix}_{self.cache_key}_{INDEX_VERSION}"


def load_config(**overrides) -> Config:
    """Load env vars (.env) and return the project config. Keyword args override defaults,
    e.g. load_config(sample_size=50)."""
    load_dotenv()
    for var in ["MISTRAL_API_KEY", "LANGCHAIN_API_KEY"]:
        if not os.getenv(var):
            print(f"⚠️  {var} not set")
    cfg = Config(**overrides)
    for p in [cfg.data_dir, cfg.image_dir, cfg.qdrant_path]:
        p.mkdir(parents=True, exist_ok=True)
    return cfg


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
