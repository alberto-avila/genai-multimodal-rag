"""Section 3: Qdrant collection, filters, search modes, hybrid fusion, reranking, and `Retriever`.

Each product is one point with three dense named vectors (`text`, `image` from CLIP; `text_dense`
from MiniLM) and one sparse vector (`bm25`, IDF applied by Qdrant).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from .config import Config
from .embeddings import embed_dense, embed_images, embed_sparse, embed_sparse_query, embed_texts

PAYLOAD_COLS = ["Uniq Id", "Product Name", "main_category", "category_path", "price", "price_imputed",
                "product_text", "image_url", "image_urls", "image_path", "Product Url"]
# Payload selector for reading short fields. Asking for "Uniq Id" by name fails on a Qdrant server (a key with
# a space must be quoted there, and embedded Qdrant doesn't understand the quotes), so leave out the long ones.
SHORT_FIELDS = models.PayloadSelectorExclude(exclude=["product_text", "image_urls", "image_url", "image_path"])
SPARSE = "bm25"
TEXT_MODES = ("clip", "clip_text", "dense", "bm25", "hybrid")


# ----------------------------------------------------------------------------- collection
def get_qdrant_client(path: Path, url: str | None = None) -> QdrantClient:
    """Embedded Qdrant at `path` (one process at a time), or a Qdrant server at `url` (shareable)."""
    return QdrantClient(url=url, timeout=60) if url else QdrantClient(path=str(path))


def init_collection(client: QdrantClient, name: str, dims: dict[str, int], recreate: bool = False) -> None:
    """`dims` maps each dense named vector to its size, e.g. {'text': 512, 'image': 512, 'text_dense': 384}.
    Also creates the sparse `bm25` vector with Qdrant-side IDF."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={k: models.VectorParams(size=d, distance=models.Distance.COSINE)
                            for k, d in dims.items()},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )


def _py(v):
    """numpy scalars/arrays (from parquet) → plain Python for the Qdrant payload."""
    return v.tolist() if hasattr(v, "tolist") else v


def _sparse(e) -> models.SparseVector:
    return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())


def upsert_products(client, name, df, embs: dict[str, np.ndarray], sparse: list | None = None,
                    batch_size: int = 256) -> None:
    for i in range(0, len(df), batch_size):
        chunk = df.iloc[i:i + batch_size]
        points = []
        for idx, r in chunk.iterrows():
            vector = {k: e[idx].tolist() for k, e in embs.items()}
            if sparse is not None:
                vector[SPARSE] = _sparse(sparse[idx])
            points.append(models.PointStruct(id=int(idx), vector=vector,
                                             payload={c: _py(r[c]) for c in PAYLOAD_COLS if c in r}))
        client.upsert(collection_name=name, points=points)
    print("Points:", client.count(name).count)


def ensure_collection(cfg: Config, client: QdrantClient, df: pd.DataFrame, embs: dict[str, np.ndarray],
                      sparse_encoder) -> None:
    """Build the collection for this cache key / index version unless it is already fully populated.
    BM25 vectors are cheap (seconds), so they are computed here rather than cached."""
    if (client.collection_exists(cfg.collection) and not cfg.force_rebuild
            and client.count(cfg.collection).count == len(df)):
        print(f"✓ Qdrant collection '{cfg.collection}' already populated — skipping upsert")
        return
    init_collection(client, cfg.collection,
                    {"text": cfg.embed_dim, "image": cfg.embed_dim, "text_dense": cfg.text_dim}, recreate=True)
    sparse = embed_sparse(df["embedding_text"].tolist(), sparse_encoder)
    upsert_products(client, cfg.collection, df, embs, sparse)


def list_categories(client: QdrantClient, name: str) -> list[str]:
    """Top-level categories present in the collection, most common first ('Uncategorized' excluded)."""
    counts: dict[str, int] = {}
    offset = None
    while True:
        pts, offset = client.scroll(name, limit=2048, offset=offset, with_payload=["main_category"])
        for p in pts:
            c = p.payload["main_category"]
            counts[c] = counts.get(c, 0) + 1
        if offset is None:
            break
    return [c for c, _ in sorted(counts.items(), key=lambda kv: -kv[1]) if c != "Uncategorized"]


# ----------------------------------------------------------------------------- low-level search
def build_filter(category: str | None = None, min_price: float | None = None,
                 max_price: float | None = None) -> models.Filter | None:
    """Metadata filter on the top-level category and price. Note: price includes imputed values."""
    must = []
    if category:
        must.append(models.FieldCondition(key="main_category", match=models.MatchValue(value=category)))
    if min_price is not None or max_price is not None:
        must.append(models.FieldCondition(key="price", range=models.Range(gte=min_price, lte=max_price)))
    return models.Filter(must=must) if must else None


def _hits(res) -> list[dict]:
    return [{"score": p.score, **p.payload} for p in res.points]


def search(client, name, query_vec, using: str, k: int = 5,
           flt: models.Filter | None = None) -> list[dict]:
    """Search one named vector ('text', 'image', 'text_dense', or the sparse 'bm25')."""
    q = query_vec if isinstance(query_vec, models.SparseVector) else np.asarray(query_vec).tolist()
    res = client.query_points(collection_name=name, query=q, using=using, limit=k,
                              query_filter=flt, with_payload=True)
    return _hits(res)


def search_fused(client, name, branches: list[tuple], k: int = 5, candidates: int = 30,
                 flt: models.Filter | None = None) -> list[dict]:
    """Reciprocal Rank Fusion of several (query_vec, using) branches, each fetching `candidates` hits."""
    prefetch = [models.Prefetch(query=q if isinstance(q, models.SparseVector) else np.asarray(q).tolist(),
                                using=u, limit=candidates, filter=flt)
                for q, u in branches]
    res = client.query_points(collection_name=name, prefetch=prefetch,
                              query=models.FusionQuery(fusion=models.Fusion.RRF),
                              limit=k, query_filter=flt, with_payload=True)
    return _hits(res)


# MiniLM text neighbours stay in the product's category most often (Section 10: 37% same specific category,
# vs 27% with the CLIP image vector fused in and 17% image alone), and one query is ~4× faster than RRF.
REC_VECTORS = ("text_dense",)


def _near_duplicate(a: str, b: str, threshold: float = 0.8) -> bool:
    """Variants of the same item: titles that start with the same three words (the dozens of 'MightySkins
    Skin Compatible with …' items) or are nearly identical (colour, size, design)."""
    from difflib import SequenceMatcher
    a, b = a.lower(), b.lower()
    return a.split()[:3] == b.split()[:3] or SequenceMatcher(None, a[:80], b[:80]).ratio() >= threshold


def recommend(client, name, ids: list[int], k: int = 5, flt: models.Filter | None = None,
              using: tuple[str, ...] = REC_VECTORS, candidates: int = 20, max_seeds: int = 3) -> list[dict]:
    """Products near the given points (never the points themselves), for "You might also like".
    Each of the first `max_seeds` ids gets its own neighbours: RRF of the nearest neighbours on each
    vector in `using` (or plain nearest neighbours for one vector). Averaging the seeds' vectors instead
    blends unrelated products into a muddle. The seeds' lists are interleaved (first seed first), skipping
    near-duplicate titles of the seeds and of each other. `flt` (e.g. the search's price limit) applies too."""
    if not ids:
        return []
    seeds = ids[:max_seeds]
    exclude = models.Filter(must=flt.must if flt else None,
                            must_not=[models.HasIdCondition(has_id=list(ids))])
    lists = []
    for seed in seeds:
        query = models.RecommendQuery(recommend=models.RecommendInput(positive=[seed]))
        if len(using) == 1:
            res = client.query_points(name, query=query, using=using[0], limit=candidates,
                                      query_filter=exclude, with_payload=True)
        else:
            res = client.query_points(name, prefetch=[models.Prefetch(query=query, using=u, limit=candidates,
                                                                      filter=exclude) for u in using],
                                      query=models.FusionQuery(fusion=models.Fusion.RRF), limit=candidates,
                                      query_filter=exclude, with_payload=True)
        lists.append(res.points)
    titles = [p.payload["Product Name"] for p in client.retrieve(name, seeds, with_payload=SHORT_FIELDS)]
    out, seen = [], set()
    for rank in range(candidates):
        for pts in lists:
            if rank >= len(pts) or len(out) >= k:
                continue
            p = pts[rank]
            if p.id in seen or any(_near_duplicate(p.payload["Product Name"], t) for t in titles):
                continue
            seen.add(p.id)
            titles.append(p.payload["Product Name"])
            out.append({"score": p.score, **p.payload})
    return out


def rerank_hits(query: str, hits: list[dict], reranker, top_n: int = 5) -> list[dict]:
    """Re-score (query, product_text) pairs with the cross-encoder and keep the best top_n."""
    if not hits:
        return hits
    scores = reranker.predict([(query, h["product_text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]


# ----------------------------------------------------------------------------- Retriever
@dataclass
class Retriever:
    """Everything needed to search the catalog. Shared by the RAG chain, the evaluation,
    and (later) the agent / MCP tools."""
    client: QdrantClient
    collection: str
    clip_model: object
    clip_processor: object
    text_encoder: object
    sparse_encoder: object
    reranker: object = None
    candidates: int = 30
    default_mode: str = "hybrid"
    default_rerank: bool = True

    @classmethod
    def from_config(cls, cfg: Config, client: QdrantClient, models_: dict) -> "Retriever":
        return cls(client=client, collection=cfg.collection, candidates=cfg.candidates,
                   default_mode=cfg.retrieval_mode, default_rerank=cfg.rerank,
                   **{k: models_[k] for k in ("clip_model", "clip_processor", "text_encoder",
                                              "sparse_encoder", "reranker")})

    # --- query encoders
    def _clip_text(self, text: str) -> np.ndarray:
        return embed_texts([text], self.clip_model, self.clip_processor)[0]

    def _dense(self, text: str) -> np.ndarray:
        return embed_dense([text], self.text_encoder)[0]

    def _bm25(self, text: str) -> models.SparseVector:
        return _sparse(embed_sparse_query(text, self.sparse_encoder))

    # --- search
    def text(self, query: str, k: int = 5, mode: str | None = None, rerank: bool | None = None,
             **filters) -> list[dict]:
        """Text search. mode: 'clip' (CLIP text→image), 'clip_text' (CLIP text→text), 'dense' (MiniLM),
        'bm25', or 'hybrid' (dense + BM25 fused with RRF). With rerank, `candidates` hits are
        fetched and the cross-encoder keeps the best k. filters: category / min_price / max_price."""
        mode = mode or self.default_mode
        rerank_ = self.default_rerank if rerank is None else rerank
        rerank_ = rerank_ and self.reranker is not None
        n = self.candidates if rerank_ else k
        flt = build_filter(**filters)
        c, name = self.client, self.collection
        if mode == "clip":
            hits = search(c, name, self._clip_text(query), "image", n, flt)
        elif mode == "clip_text":
            hits = search(c, name, self._clip_text(query), "text", n, flt)
        elif mode == "dense":
            hits = search(c, name, self._dense(query), "text_dense", n, flt)
        elif mode == "bm25":
            hits = search(c, name, self._bm25(query), SPARSE, n, flt)
        elif mode == "hybrid":
            hits = search_fused(c, name, [(self._dense(query), "text_dense"), (self._bm25(query), SPARSE)],
                                n, self.candidates, flt)
        else:
            raise ValueError(f"mode must be one of {TEXT_MODES}, got {mode!r}")
        return rerank_hits(query, hits, self.reranker, k) if rerank_ else hits

    def image(self, image, k: int = 5, text_hint: str | None = None, hint_weight: float = 0.3,
              **filters) -> list[dict]:
        """Image search on the CLIP image vectors. With a text_hint ('but in red'), the query is the
        normalized sum of the image embedding and hint_weight × the CLIP text embedding of the hint."""
        q = embed_images([image], self.clip_model, self.clip_processor)[0]
        if text_hint:
            q = q + hint_weight * self._clip_text(text_hint)
            q = q / np.linalg.norm(q)
        return search(self.client, self.collection, q, "image", k, build_filter(**filters))


# Calibrated on the second-image test (214 queries, a different photo of the same product): a top
# cosine ≥ 0.85 that beats the runner-up by ≥ 0.03 was the right product 90% of the time and caught
# about half of the real matches. Look-alikes (a photo of something the catalog doesn't carry) score
# just as high but sit in a tight cluster, so the gap is what separates them.
MATCH_MIN_SCORE = 0.85
MATCH_MIN_GAP = 0.03


def is_exact_match(hits: list[dict]) -> bool:
    """Is hits[0] (from Retriever.image) probably the product in the photo, rather than a look-alike?"""
    if len(hits) < 2:
        return False
    return hits[0]["score"] >= MATCH_MIN_SCORE and hits[0]["score"] - hits[1]["score"] >= MATCH_MIN_GAP


def show_hits(title: str, hits: list[dict]) -> None:
    print(f"\n{title}")
    for h in hits:
        score = h.get("rerank_score", h["score"])
        print(f"  {score:7.3f}  ${h['price']:>7.2f}  [{h['main_category'][:20]}]  {h['Product Name'][:70]}")
