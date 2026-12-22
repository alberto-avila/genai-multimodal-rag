"""Load the saved products and embeddings into Qdrant (embedded, or the server at QDRANT_URL).

    python -m scripts.build_index

Needs the files notebook Sections 1-2 save in data/. It never computes embeddings, so it takes about
a minute on CPU, and it does nothing if the collection is already complete.
"""
import time

import numpy as np
import pandas as pd

from src.config import load_config
from src.embeddings import load_sparse_encoder
from src.vectordb import ensure_collection, get_qdrant_client


def main() -> None:
    cfg = load_config()
    paths = {k: cfg.data_dir / f"{k}_emb_{cfg.cache_key}.npy" for k in ("text", "image", "text_dense")}
    missing = [str(p) for p in (cfg.clean_parquet, *paths.values()) if not p.exists()]
    if missing:
        raise SystemExit("Run notebook Sections 1-2 first. Missing: " + ", ".join(missing))
    t0 = time.time()
    client = get_qdrant_client(cfg.qdrant_path, cfg.qdrant_url)
    df = pd.read_parquet(cfg.clean_parquet)
    ensure_collection(cfg, client, df, {k: np.load(p) for k, p in paths.items()},
                      load_sparse_encoder(cfg.sparse_model))
    n = client.count(cfg.collection).count
    client.close()
    if n != len(df):
        raise SystemExit(f"{cfg.collection} has {n} points, expected {len(df)}")
    print(f"{cfg.collection}: {n:,} products at {cfg.qdrant_url or cfg.qdrant_path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
