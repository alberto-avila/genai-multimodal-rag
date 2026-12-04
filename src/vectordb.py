"""Section 3: Qdrant collection (three named vectors), filters, search and reranking."""
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from .config import Config
from .embeddings import embed_dense, embed_images, embed_texts

PAYLOAD_COLS = ["Uniq Id", "Product Name", "main_category", "category_path", "price", "price_imputed",
                "product_text", "image_url", "image_urls", "image_path", "Product Url"]


def get_qdrant_client(path: Path) -> QdrantClient:
    return QdrantClient(path=str(path))   # swap to QdrantClient(url=...) for server mode


def init_collection(client: QdrantClient, name: str, dims: dict[str, int], recreate: bool = False) -> None:
    """`dims` maps each named vector to its size, e.g. {'text': 512, 'image': 512, 'text_dense': 384}."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={k: models.VectorParams(size=d, distance=models.Distance.COSINE)
                            for k, d in dims.items()},
        )


def _py(v):
    """numpy scalars/arrays (from parquet) → plain Python for the Qdrant payload."""
    return v.tolist() if hasattr(v, "tolist") else v


def upsert_products(client, name, df, embs: dict[str, np.ndarray], batch_size: int = 256) -> None:
    for i in range(0, len(df), batch_size):
        chunk = df.iloc[i:i + batch_size]
        points = [
            models.PointStruct(
                id=int(idx),
                vector={k: e[idx].tolist() for k, e in embs.items()},
                payload={c: _py(r[c]) for c in PAYLOAD_COLS if c in r},
            )
            for idx, r in chunk.iterrows()
        ]
        client.upsert(collection_name=name, points=points)
    print("Points:", client.count(name).count)


def ensure_collection(cfg: Config, client: QdrantClient, df: pd.DataFrame, embs: dict[str, np.ndarray]) -> None:
    """Build the collection for this cache key unless it is already fully populated."""
    if (client.collection_exists(cfg.collection) and not cfg.force_rebuild
            and client.count(cfg.collection).count == len(df)):
        print(f"✓ Qdrant collection '{cfg.collection}' already populated — skipping upsert")
        return
    init_collection(client, cfg.collection,
                    {"text": cfg.embed_dim, "image": cfg.embed_dim, "text_dense": cfg.text_dim}, recreate=True)
    upsert_products(client, cfg.collection, df, embs)


def build_filter(category: str | None = None, min_price: float | None = None,
                 max_price: float | None = None) -> models.Filter | None:
    """Metadata filter on the top-level category and price. Note: price includes imputed values."""
    must = []
    if category:
        must.append(models.FieldCondition(key="main_category", match=models.MatchValue(value=category)))
    if min_price is not None or max_price is not None:
        must.append(models.FieldCondition(key="price", range=models.Range(gte=min_price, lte=max_price)))
    return models.Filter(must=must) if must else None


def search(client, name, query_vec: np.ndarray, using: str, k: int = 5,
           flt: models.Filter | None = None) -> list[dict]:
    """Generic search against one named vector ('text', 'image' or 'text_dense')."""
    res = client.query_points(collection_name=name, query=query_vec.tolist(),
                              using=using, limit=k, query_filter=flt, with_payload=True)
    return [{"score": p.score, **p.payload} for p in res.points]


def search_by_text(client, name, query: str, model, processor, k: int = 5,
                   using: str = "image", **filters) -> list[dict]:
    """CLIP text query. Default searches image vectors (cross-modal); try using='text' too."""
    return search(client, name, embed_texts([query], model, processor)[0], using, k, build_filter(**filters))


def search_by_image(client, name, image, model, processor, k: int = 5,
                    using: str = "image", **filters) -> list[dict]:
    return search(client, name, embed_images([image], model, processor)[0], using, k, build_filter(**filters))


def search_dense(client, name, query: str, encoder, k: int = 5, **filters) -> list[dict]:
    """Text→text search with the dedicated text embedder."""
    return search(client, name, embed_dense([query], encoder)[0], "text_dense", k, build_filter(**filters))


def rerank(query: str, hits: list[dict], reranker, top_n: int = 5) -> list[dict]:
    """Re-score (query, product_text) pairs with the cross-encoder and keep the best top_n."""
    if not hits:
        return hits
    scores = reranker.predict([(query, h["product_text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]


def search_products(client, name, query: str, encoder, reranker=None, k: int = 5,
                    candidates: int = 20, **filters) -> list[dict]:
    """Text search: fetch `candidates` dense hits, then rerank down to k (if a reranker is given)."""
    if reranker is None:
        return search_dense(client, name, query, encoder, k, **filters)
    return rerank(query, search_dense(client, name, query, encoder, candidates, **filters), reranker, k)


def show_hits(title: str, hits: list[dict]) -> None:
    print(f"\n{title}")
    for h in hits:
        score = h.get("rerank_score", h["score"])
        print(f"  {score:7.3f}  ${h['price']:>7.2f}  [{h['main_category'][:20]}]  {h['Product Name'][:70]}")
