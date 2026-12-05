"""Section 2: CLIP (text + image) and MiniLM (text) embeddings, plus the cross-encoder reranker."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastembed import SparseTextEmbedding
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

from .config import Config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _to_tensor(e):
    """transformers>=5 returns a ModelOutput from get_*_features; the projected embedding is pooler_output."""
    return e if isinstance(e, torch.Tensor) else e.pooler_output


def load_clip(model_name: str):
    model = CLIPModel.from_pretrained(model_name).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    return model, processor


@torch.no_grad()
def embed_texts(texts: list[str], model, processor, batch_size: int = 64) -> np.ndarray:
    """L2-normalized CLIP text embeddings."""
    out = []
    for i in range(0, len(texts), batch_size):
        inp = processor(text=texts[i:i + batch_size], return_tensors="pt",
                        padding=True, truncation=True, max_length=77).to(DEVICE)
        e = _to_tensor(model.get_text_features(**inp))
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def embed_images(images: list, model, processor, batch_size: int = 64) -> np.ndarray:
    """L2-normalized CLIP image embeddings. `images` = file paths or PIL images."""
    from PIL import Image
    out = []
    for i in range(0, len(images), batch_size):
        batch = [Image.open(x).convert("RGB") if isinstance(x, (str, Path)) else x.convert("RGB")
                 for x in images[i:i + batch_size]]
        inp = processor(images=batch, return_tensors="pt").to(DEVICE)
        e = _to_tensor(model.get_image_features(**inp))
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.vstack(out)


def load_text_encoder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=DEVICE)


def embed_dense(texts: list[str], encoder: SentenceTransformer, batch_size: int = 64) -> np.ndarray:
    """L2-normalized embeddings from the dedicated text model (text→text search)."""
    return encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=len(texts) > 1000)


def load_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, device=DEVICE)


def load_sparse_encoder(model_name: str) -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name)


def embed_sparse(texts: list[str], encoder: SparseTextEmbedding, batch_size: int = 256) -> list:
    """BM25 document vectors (fastembed SparseEmbedding: .indices, .values). IDF is applied by Qdrant."""
    return list(encoder.embed(texts, batch_size=batch_size))


def embed_sparse_query(query: str, encoder: SparseTextEmbedding):
    """BM25 query vector. Queries use query_embed (no document-length weighting)."""
    return next(iter(encoder.query_embed(query)))


def load_models(cfg: Config) -> dict:
    """All query-time models: {'clip_model', 'clip_processor', 'text_encoder', 'sparse_encoder', 'reranker'}."""
    clip_model, clip_processor = load_clip(cfg.clip_model)
    return {
        "clip_model": clip_model,
        "clip_processor": clip_processor,
        "text_encoder": load_text_encoder(cfg.text_model),
        "sparse_encoder": load_sparse_encoder(cfg.sparse_model),
        "reranker": load_reranker(cfg.reranker_model),
    }


def get_embeddings(cfg: Config, df: pd.DataFrame, clip_model, clip_processor, text_encoder) -> dict[str, np.ndarray]:
    """One array per Qdrant named vector. Load the cache for this cache key if it matches df;
    otherwise compute and save."""
    paths = {k: cfg.data_dir / f"{k}_emb_{cfg.cache_key}.npy" for k in ("text", "image", "text_dense")}
    if all(p.exists() for p in paths.values()) and not cfg.force_rebuild:
        embs = {k: np.load(p) for k, p in paths.items()}
        if all(len(e) == len(df) for e in embs.values()):
            print(f"✓ Embeddings found ({len(df):,}) — skipping encoding")
            return embs
        print("Cached embeddings don't match data size — recomputing")
    embs = {
        "text": embed_texts(df["clip_text"].tolist(), clip_model, clip_processor, cfg.batch_size),
        "image": embed_images(df["image_path"].tolist(), clip_model, clip_processor, cfg.batch_size),
        "text_dense": embed_dense(df["embedding_text"].tolist(), text_encoder, cfg.batch_size),
    }
    for k, p in paths.items():
        np.save(p, embs[k])
    return embs
