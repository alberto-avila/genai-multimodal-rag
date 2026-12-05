"""Catalog tools shared by the agent (src/agent.py) and the planned MCP server.

Plain Python methods that return JSON-serializable dicts, so each caller (LangGraph, MCP)
only adds its own thin wrapper.
"""
from qdrant_client import models

from .vectordb import Retriever, list_categories, search

SNIPPET_CHARS = 220


def _price(p: dict) -> float | None:
    """Real price, or None when it was imputed (shown to the LLM as unknown)."""
    return None if p.get("price_imputed") else p.get("price")


def _about(p: dict) -> str:
    for line in p.get("product_text", "").split("\n"):
        if line.startswith("About: "):
            return line[len("About: "):]
    return ""


def summarize(p: dict) -> dict:
    """Compact view of a hit for search results."""
    about = _about(p)
    return {
        "uid": p["Uniq Id"],
        "name": p["Product Name"],
        "price": _price(p),
        "category": p["main_category"],
        "snippet": about[:SNIPPET_CHARS] + ("…" if len(about) > SNIPPET_CHARS else ""),
    }


def details(p: dict) -> dict:
    """Full view of one product."""
    return {
        "uid": p["Uniq Id"],
        "name": p["Product Name"],
        "price": _price(p),
        "category": p["category_path"],
        "description": p["product_text"],
        "url": p.get("Product Url"),
        "image_url": p.get("image_url"),
    }


class CatalogTools:
    def __init__(self, retriever: Retriever):
        self.r = retriever
        self._categories = None
        self._ids = None

    # --- helpers
    def _point_id(self, uid: str) -> int | None:
        """uid → Qdrant point id, from a map built once ('Uniq Id' has a space, which local-mode
        payload filters reject as a key path)."""
        if self._ids is None:
            self._ids, offset = {}, None
            while True:
                pts, offset = self.r.client.scroll(self.r.collection, limit=2048, offset=offset,
                                                   with_payload=["Uniq Id"])
                self._ids.update({p.payload["Uniq Id"]: p.id for p in pts})
                if offset is None:
                    break
        return self._ids.get(uid)

    def _point(self, uid: str, with_vectors=False):
        pid = self._point_id(uid)
        if pid is None:
            return None
        pts = self.r.client.retrieve(self.r.collection, ids=[pid], with_payload=True, with_vectors=with_vectors)
        return pts[0] if pts else None

    # --- tools
    def list_categories(self) -> list[str]:
        if self._categories is None:
            self._categories = list_categories(self.r.client, self.r.collection)
        return self._categories

    def search_products(self, query: str, category: str | None = None, min_price: float | None = None,
                        max_price: float | None = None, k: int = 5) -> dict:
        """Hybrid search (dense + BM25, reranked) with optional filters."""
        if category and category not in self.list_categories():
            return {"results": [], "note": f"Unknown category {category!r}. Valid: {self.list_categories()}"}
        hits = self.r.text(query, k, category=category, min_price=min_price, max_price=max_price)
        out = {"results": [summarize(h) for h in hits]}
        if not hits:
            out["note"] = "No products matched. Try fewer filters or different words."
        return out

    def search_by_image(self, image, text_hint: str | None = None, k: int = 5) -> dict:
        """CLIP image search; results are ranked by visual similarity ([0] is the closest match)."""
        if image is None:
            return {"results": [], "note": "No image has been uploaded in this conversation."}
        return {"results": [summarize(h) for h in self.r.image(image, k, text_hint=text_hint)]}

    def get_product(self, uid: str) -> dict:
        p = self._point(uid)
        return details(p.payload) if p else {"error": f"No product with uid {uid!r}"}

    def compare_products(self, uids: list[str]) -> dict:
        return {"products": [self.get_product(u) for u in uids]}

    def similar_products(self, uid: str, k: int = 5) -> dict:
        """Nearest neighbours of a product's image (the product itself excluded)."""
        p = self._point(uid, with_vectors=["image"])
        if p is None:
            return {"results": [], "note": f"No product with uid {uid!r}"}
        not_self = models.Filter(must_not=[models.HasIdCondition(has_id=[p.id])])
        hits = search(self.r.client, self.r.collection, p.vector["image"], "image", k, not_self)
        return {"results": [summarize(h) for h in hits]}
