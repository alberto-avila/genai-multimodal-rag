"""MCP server for the Amazon product catalog.

    python mcp_server.py            # streamable HTTP at http://127.0.0.1:8000/mcp (default)
    python mcp_server.py --stdio    # stdio, for clients that start the server themselves

A thin MCP layer over `CatalogTools` (src/tools.py), the same tools the LangGraph agent uses,
adapted from the agentic_voice_to_voice project's mcp_server.py. This process is the only one
that opens Qdrant and loads the models; the Streamlit app, Claude Code (.mcp.json) and
test_mcp_client.py all connect to it over HTTP, so they can run at the same time. (Embedded
Qdrant allows one process at a time, so stop the server before running the notebook.)

Tools: list_categories, search_products, search_by_image, get_product, compare_products,
similar_products, recommend_products, plus retrieve / retrieve_by_image (raw hits with full product text, for RAG
chains). Resources: product://{uid}, catalog://categories. Health check: GET /health.
Every call is logged to logs/mcp_server.log (tool, arguments, latency, result count).
"""
import base64
import io
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                       # data paths in Config and in the payloads are relative to the project root
sys.path.insert(0, str(ROOT))

import anyio                                                         # noqa: E402
from mcp.server.fastmcp import FastMCP                               # noqa: E402
from mcp.server.transport_security import TransportSecuritySettings  # noqa: E402
from mcp.types import ToolAnnotations                                # noqa: E402
from PIL import Image                                                # noqa: E402
from starlette.requests import Request                               # noqa: E402
from starlette.responses import JSONResponse                         # noqa: E402

from src.config import load_config                                   # noqa: E402

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOG_DIR / "mcp_server.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stderr)])     # never stdout: stdio transport uses it
log = logging.getLogger("mcp_server")
logging.getLogger("mcp").setLevel(logging.WARNING)   # the SDK logs a line per request; ours has more detail

cfg = load_config()
mcp = FastMCP(
    "amazon-catalog",
    instructions=("Search and inspect a catalog of ~10,000 Amazon products (mostly toys and games, 2020). "
                  "Start with search_products (or search_by_image for a photo); use the uids it returns with "
                  "get_product, compare_products and similar_products. A price of null means unknown. "
                  "Answer only from tool results."),
    host=cfg.mcp_host, port=cfg.mcp_port,
    # DNS rebinding protection. The SDK turns it on by itself only for a localhost bind, not for 0.0.0.0 in Docker.
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", *cfg.mcp_allowed_hosts],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]),
)
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
_backend: dict[str, Any] = {}
_lock = threading.Lock()             # one search at a time: embedded Qdrant and the models aren't shared safely


# ----------------------------------------------------------------------------- backend
def load_backend() -> None:
    from src.embeddings import load_models
    from src.tools import CatalogTools
    from src.vectordb import Retriever, get_qdrant_client
    t0 = time.time()
    client = get_qdrant_client(cfg.qdrant_path, cfg.qdrant_url)
    if not client.collection_exists(cfg.collection):
        raise SystemExit(f"Qdrant collection {cfg.collection!r} not found. Run notebook Sections 1–3 first.")
    retriever = Retriever.from_config(cfg, client, load_models(cfg))
    catalog = CatalogTools(retriever)
    catalog.list_categories()
    catalog.get_product("")          # builds the uid → point id map
    _backend.update(retriever=retriever, catalog=catalog,
                    products=client.count(cfg.collection).count)
    log.info("Loaded %s (%d products) in %.1f s", cfg.collection, _backend["products"], time.time() - t0)


def _brief(args: dict) -> dict:
    return {k: (f"<{len(v)} chars>" if isinstance(v, str) and len(v) > 200 else v) for k, v in args.items()}


def _count(out: dict) -> int | str:
    for key in ("results", "products", "hits"):
        if key in out:
            return len(out[key])
    return "error" if "error" in out else 1


async def _run(name: str, fn, log_args: dict | None = None, **args) -> dict:
    """Run a blocking catalog call off the event loop (so /health stays responsive), one at a time.
    log_args: what to log when fn takes no arguments (a closure)."""
    t0 = time.time()
    if log_args is not None:
        args_for_log, args = {k: v for k, v in log_args.items() if v is not None}, {}
    else:
        args_for_log = {k: v for k, v in args.items() if v is not None and not hasattr(v, "size")}

    def work():
        with _lock:
            return fn(**args)
    try:
        out = await anyio.to_thread.run_sync(work)
    except Exception as e:
        log.warning("%s %s failed after %.0f ms: %s: %s", name, _brief(args_for_log), 1000 * (time.time() - t0),
                    type(e).__name__, e)
        raise                         # FastMCP returns it to the client as a tool error
    log.info("%s %s -> %s in %.0f ms", name, _brief(args_for_log), _count(out), 1000 * (time.time() - t0))
    return out


def _image(image_base64: str | None, image_path: str | None, image_url: str | None) -> Image.Image:
    if image_base64:
        return Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("RGB")
    if image_path:
        return Image.open(image_path).convert("RGB")
    if image_url:
        import requests
        r = requests.get(image_url, timeout=15)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    raise ValueError("Give one of image_base64, image_path or image_url.")


def _filters(category, min_price, max_price) -> dict:
    return {"category": category, "min_price": min_price, "max_price": max_price}


# ----------------------------------------------------------------------------- tools
@mcp.tool(annotations=READ_ONLY)
async def list_categories() -> dict[str, Any]:
    """The catalog's departments (main categories), most products first. Use these exact names as
    the `category` filter of search_products."""
    return await _run("list_categories", lambda: {"categories": _backend["catalog"].list_categories()}, log_args={})


@mcp.tool(annotations=READ_ONLY)
async def search_products(query: str, category: str | None = None, min_price: float | None = None,
                          max_price: float | None = None, k: int = 5, mode: str | None = None,
                          rerank: bool | None = None) -> dict[str, Any]:
    """Search the catalog by text (hybrid keyword + semantic search, cross-encoder reranked).

    query: short description of what the shopper wants (leave price words out).
    category: only if the shopper named a department (see list_categories).
    min_price / max_price: price limits in USD. k: number of results (default 5).
    mode / rerank: advanced, override the search mode (hybrid | dense | bm25 | clip | clip_text) and reranking.
    Returns {"results": [{uid, name, price, category, snippet}]}; a null price means unknown."""
    return await _run("search_products", _backend["catalog"].search_products, query=query, category=category,
                      min_price=min_price, max_price=max_price, k=k, mode=mode, rerank=rerank)


@mcp.tool(annotations=READ_ONLY)
async def search_by_image(image_base64: str | None = None, image_path: str | None = None,
                          image_url: str | None = None, text_hint: str | None = None, k: int = 5) -> dict[str, Any]:
    """Find products that look like a photo (CLIP image search). Give the photo as base64 (JPEG/PNG),
    a local file path, or a URL. text_hint: optional variation to look for, e.g. "in red".
    exact_match says whether the first result is probably the product in the photo; if false,
    the catalog only has look-alikes."""
    img = await anyio.to_thread.run_sync(_image, image_base64, image_path, image_url)
    return await _run("search_by_image", _backend["catalog"].search_by_image, image=img, text_hint=text_hint, k=k)


@mcp.tool(annotations=READ_ONLY)
async def get_product(uid: str) -> dict[str, Any]:
    """Full details of one product (description, specs, price, link), by uid from a search."""
    return await _run("get_product", _backend["catalog"].get_product, uid=uid)


@mcp.tool(annotations=READ_ONLY)
async def compare_products(uids: list[str]) -> dict[str, Any]:
    """Full details of several products, for a side-by-side comparison."""
    return await _run("compare_products", _backend["catalog"].compare_products, uids=uids)


@mcp.tool(annotations=READ_ONLY)
async def similar_products(uid: str, k: int = 5) -> dict[str, Any]:
    """Products that look similar to a given product (nearest neighbours of its image), by uid."""
    return await _run("similar_products", _backend["catalog"].similar_products, uid=uid, k=k)


@mcp.tool(annotations=READ_ONLY)
async def recommend_products(uids: list[str], k: int = 5, category: str | None = None,
                             min_price: float | None = None, max_price: float | None = None) -> dict[str, Any]:
    """"You might also like": products close to the given ones (by uid, e.g. the results being shown) in
    text embedding space, excluding those products and near-duplicate variants.
    category / min_price / max_price: keep the recommendations within the shopper's limits."""
    return await _run("recommend_products", _backend["catalog"].recommend_products, uids=uids, k=k,
                      **_filters(category, min_price, max_price))


@mcp.tool(annotations=READ_ONLY)
async def retrieve(query: str, k: int = 5, mode: str | None = None, rerank: bool | None = None,
                   category: str | None = None, min_price: float | None = None,
                   max_price: float | None = None) -> dict[str, Any]:
    """For RAG pipelines: raw search hits with the full stored product (incl. product_text) and scores."""
    def run():
        return {"hits": _backend["retriever"].text(query, k, mode=mode, rerank=rerank,
                                                   **_filters(category, min_price, max_price))}
    return await _run("retrieve", run, log_args=dict(query=query, k=k, mode=mode, rerank=rerank,
                                                       **_filters(category, min_price, max_price)))


@mcp.tool(annotations=READ_ONLY)
async def retrieve_by_image(image_base64: str | None = None, image_path: str | None = None,
                            image_url: str | None = None, k: int = 5, text_hint: str | None = None,
                            category: str | None = None, min_price: float | None = None,
                            max_price: float | None = None) -> dict[str, Any]:
    """For RAG pipelines: raw CLIP image-search hits with the full stored product and cosine scores."""
    img = await anyio.to_thread.run_sync(_image, image_base64, image_path, image_url)

    def run():
        return {"hits": _backend["retriever"].image(img, k, text_hint=text_hint,
                                                    **_filters(category, min_price, max_price))}
    return await _run("retrieve_by_image", run, log_args=dict(k=k, text_hint=text_hint,
                                                                **_filters(category, min_price, max_price)))


# ----------------------------------------------------------------------------- resources
@mcp.resource("product://{uid}", mime_type="application/json")
def product(uid: str) -> str:
    """Everything stored for one product: name, categories, price, product_text, image URLs, link."""
    with _lock:
        pts = _backend["catalog"].payloads([uid])
    if not pts:
        raise ValueError(f"No product with uid {uid!r}")
    return json.dumps(pts[0], ensure_ascii=False)


@mcp.resource("catalog://categories", mime_type="application/json")
def categories() -> str:
    """The catalog's departments, most products first."""
    return json.dumps(_backend["catalog"].list_categories(), ensure_ascii=False)


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "collection": cfg.collection, "products": _backend.get("products")})


if __name__ == "__main__":
    load_backend()                   # before listening, so /health only answers once searches are ready
    transport = "stdio" if "--stdio" in sys.argv else "streamable-http"
    log.info("Serving on %s", "stdio" if transport == "stdio" else cfg.mcp_url)
    mcp.run(transport=transport)
