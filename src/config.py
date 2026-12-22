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
DATA_VERSION = "v3"   # v3: clean_text no longer leaves "word . Next" between bullets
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
    qdrant_url: str | None = None                              # set (e.g. "http://localhost:6333") to use a Qdrant server instead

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

    # Speech (src/speech.py). Both run locally; gTTS is an online fallback.
    asr_model: str = "openai/whisper-small.en"                 # Whisper via transformers (base.en misheard prices)
    tts_engine: str = "piper"                                  # piper (local, open-source) | gtts (Google, online)
    tts_voice: str = "en_US-lessac-medium"                     # Piper voice, downloaded to voice_dir on first use
    voice_dir: Path = Path("data/voices")
    spoken_max_words: int = 40                                 # spoken summaries stay under ~15 s

    # MCP server (mcp_server.py, streamable HTTP). The app reaches the catalog through it.
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8000
    mcp_allowed_hosts: tuple[str, ...] = ()                    # extra Host headers the server accepts, e.g. ("mcp:*",)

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

    @property
    def mcp_url(self) -> str:
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"


# Addresses that depend on where the code runs (compose.yaml sets them): environment variable → (field, parser)
ENV_FIELDS = {
    "QDRANT_URL": ("qdrant_url", str),
    "MCP_HOST": ("mcp_host", str),
    "MCP_PORT": ("mcp_port", int),
    "MCP_ALLOWED_HOSTS": ("mcp_allowed_hosts", lambda s: tuple(h.strip() for h in s.split(",") if h.strip())),
}


def load_config(**overrides) -> Config:
    """Load env vars (.env) and return the project config. Keyword args override ENV_FIELDS, which
    override the defaults, e.g. load_config(sample_size=50)."""
    load_dotenv()
    for var in ["MISTRAL_API_KEY", "LANGCHAIN_API_KEY"]:
        if not os.getenv(var):
            print(f"⚠️  {var} not set")
    from_env = {field: parse(os.environ[var]) for var, (field, parse) in ENV_FIELDS.items() if os.getenv(var)}
    cfg = Config(**(from_env | overrides))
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
