"""Synchronous client for mcp_server.py, with the same methods as CatalogTools.

`MCPCatalog` can replace `CatalogTools` in ShoppingAgent, and `MCPRetriever` can replace
`Retriever` in build_rag_chain, so the agent and the chain don't know whether the catalog
is in-process (the notebook) or behind the MCP server (the app).

The MCP client is async. One background thread runs an event loop that holds the session open
inside a single long-lived task (anyio requires a context to be entered and exited in the same
task), and every call is submitted to it with run_coroutine_threadsafe, so it works from
Streamlit's and LangGraph's threads. If the connection drops, the next call reconnects once.
"""
import asyncio
import base64
import concurrent.futures
import io
import json
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

from .config import Config

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_SIDE = 768                 # CLIP sees 224 px; no need to send a full-size phone photo


def encode_image(image) -> str:
    """Path / PIL image / bytes → base64 JPEG, downscaled."""
    from PIL import Image
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, (str, Path)):
        image = Image.open(image)
    image = image.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------- server process
def server_healthy(cfg: Config, timeout: float = 2) -> bool:
    import requests
    try:
        return requests.get(f"http://{cfg.mcp_host}:{cfg.mcp_port}/health", timeout=timeout).ok
    except requests.RequestException:
        return False


def ensure_server(cfg: Config, wait: float = 240) -> subprocess.Popen | None:
    """Start mcp_server.py in the background unless it is already running; wait until /health answers.
    Returns the process it started (None if one was already up). The server outlives the caller,
    so Streamlit reruns and restarts reuse it. A server on another host (Docker Compose) is only waited for."""
    if server_healthy(cfg):
        return None
    if cfg.mcp_host not in ("127.0.0.1", "localhost"):
        deadline = time.time() + wait
        while time.time() < deadline:
            if server_healthy(cfg):
                return None
            time.sleep(1)
        raise TimeoutError(f"No MCP server answered at {cfg.mcp_host}:{cfg.mcp_port} within {wait:.0f} s")
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    out = open(log_dir / "mcp_server.out", "w", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen([sys.executable, str(ROOT / "mcp_server.py")], cwd=ROOT, stdout=out,
                            stderr=subprocess.STDOUT, creationflags=flags, start_new_session=sys.platform != "win32")
    deadline = time.time() + wait
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = (log_dir / "mcp_server.out").read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"mcp_server.py exited with code {proc.returncode}:\n{tail}")
        if server_healthy(cfg):
            return proc
        time.sleep(1)
    raise TimeoutError(f"mcp_server.py didn't become healthy within {wait:.0f} s (see logs/mcp_server.out)")


# ----------------------------------------------------------------------------- client
class MCPCatalog:
    """CatalogTools over MCP. `mode` / `rerank` are sent with every text search (the app's sidebar)."""

    def __init__(self, url: str, mode: str | None = None, rerank: bool | None = None, timeout: float = 300):
        self.url, self.mode, self.rerank = url, mode, rerank
        self.timeout = timedelta(seconds=timeout)
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-client").start()
        self._session = None
        self._stop: asyncio.Event | None = None
        self._task = None                  # the coroutine holding the session open
        self._categories = None
        self._connect()

    # --- connection
    def _connect(self) -> None:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        ready = concurrent.futures.Future()

        async def hold_session():
            self._stop = asyncio.Event()
            try:
                async with streamablehttp_client(self.url, timeout=30, sse_read_timeout=self.timeout) as (r, w, _):
                    async with ClientSession(r, w) as session:
                        await session.initialize()
                        self._session = session
                        ready.set_result(True)
                        await self._stop.wait()
            except BaseException as e:   # report connection failures to the caller  # noqa: BLE001
                if not ready.done():
                    ready.set_exception(e)
            finally:
                self._session = None

        self._task = asyncio.run_coroutine_threadsafe(hold_session(), self._loop)
        ready.result(timeout=60)

    def _submit(self, make_coro):
        for attempt in (0, 1):
            if self._session is None:
                self._connect()
            try:
                return asyncio.run_coroutine_threadsafe(make_coro(self._session), self._loop).result()
            except Exception:
                if attempt:
                    raise
                self._session = None          # dropped connection: reconnect and retry once

    def close(self, wait: float = 10) -> None:
        """End the session cleanly (waits for it, so the server sees the goodbye before exiting)."""
        if self._stop is not None and self._task is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._task.result(timeout=wait)
            except Exception:
                pass

    # --- calls
    def call(self, name: str, **args) -> dict:
        """Call a tool. Tool errors come back as {"error": ...}, like CatalogTools' own errors."""
        args = {k: v for k, v in args.items() if v is not None}
        res = self._submit(lambda s: s.call_tool(name, args, read_timeout_seconds=self.timeout))
        text = "".join(getattr(b, "text", "") for b in res.content)
        if res.isError:
            return {"error": f"{name} failed: {text}"}
        data = res.structuredContent if res.structuredContent is not None else json.loads(text or "{}")
        return data["result"] if isinstance(data, dict) and set(data) == {"result"} else data

    def read(self, uri: str):
        from pydantic import AnyUrl
        res = self._submit(lambda s: s.read_resource(AnyUrl(uri)))
        return json.loads(res.contents[0].text)

    # --- the CatalogTools interface
    def list_categories(self) -> list[str]:
        if self._categories is None:
            self._categories = self.call("list_categories")["categories"]
        return self._categories

    def search_products(self, query: str, category: str | None = None, min_price: float | None = None,
                        max_price: float | None = None, k: int = 5) -> dict:
        return self.call("search_products", query=query, category=category, min_price=min_price,
                         max_price=max_price, k=k, mode=self.mode, rerank=self.rerank)

    def search_by_image(self, image, text_hint: str | None = None, k: int = 5) -> dict:
        if image is None:
            return {"results": [], "note": "No image has been uploaded in this conversation."}
        return self.call("search_by_image", image_base64=encode_image(image), text_hint=text_hint, k=k)

    def get_product(self, uid: str) -> dict:
        return self.call("get_product", uid=uid)

    def compare_products(self, uids: list[str]) -> dict:
        return self.call("compare_products", uids=uids)

    def similar_products(self, uid: str, k: int = 5) -> dict:
        return self.call("similar_products", uid=uid, k=k)

    def recommend_products(self, uids: list[str], k: int = 5, category: str | None = None,
                           min_price: float | None = None, max_price: float | None = None) -> dict:
        return self.call("recommend_products", uids=uids, k=k, category=category, min_price=min_price,
                         max_price=max_price)

    def payloads(self, uids: list[str]) -> list[dict]:
        """Full stored products (for the UI's cards), from the product://{uid} resources, read in parallel."""
        from pydantic import AnyUrl

        async def read_all(session):
            res = await asyncio.gather(*(session.read_resource(AnyUrl(f"product://{u}")) for u in uids),
                                       return_exceptions=True)
            return [json.loads(r.contents[0].text) for r in res if not isinstance(r, BaseException)]
        return self._submit(read_all) if uids else []


class MCPRetriever:
    """The part of Retriever that build_rag_chain uses (text / image search returning raw hits), over MCP."""

    def __init__(self, catalog: MCPCatalog):
        self.catalog = catalog

    def _hits(self, out: dict) -> list[dict]:
        if "error" in out:
            raise RuntimeError(out["error"])
        return out["hits"]

    def text(self, query: str, k: int = 5, mode: str | None = None, rerank: bool | None = None,
             **filters) -> list[dict]:
        return self._hits(self.catalog.call("retrieve", query=query, k=k, mode=mode or self.catalog.mode,
                                            rerank=self.catalog.rerank if rerank is None else rerank, **filters))

    def image(self, image, k: int = 5, text_hint: str | None = None, **filters) -> list[dict]:
        return self._hits(self.catalog.call("retrieve_by_image", image_base64=encode_image(image), k=k,
                                            text_hint=text_hint, **filters))
