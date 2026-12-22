"""Settings that change between local runs and Docker Compose. Nothing is started or contacted."""
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from src import mcp_client
from src.config import Config, load_config
from src.tools import CatalogTools


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)          # load_config creates data/ folders in the current directory
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    for var in ("QDRANT_URL", "MCP_HOST", "MCP_PORT", "MCP_ALLOWED_HOSTS"):
        monkeypatch.delenv(var, raising=False)


def test_defaults_are_local():
    cfg = load_config()
    assert cfg.qdrant_url is None and cfg.mcp_url == "http://127.0.0.1:8000/mcp"


def test_environment_overrides_defaults(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("MCP_HOST", "mcp")
    monkeypatch.setenv("MCP_PORT", "9000")
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "mcp:*, other:*")
    cfg = load_config()
    assert cfg.qdrant_url == "http://qdrant:6333" and cfg.mcp_url == "http://mcp:9000/mcp"
    assert cfg.mcp_allowed_hosts == ("mcp:*", "other:*")


def test_arguments_beat_environment_and_empty_means_unset(monkeypatch):
    monkeypatch.setenv("MCP_HOST", "mcp")
    monkeypatch.setenv("QDRANT_URL", "")
    cfg = load_config(mcp_host="localhost")
    assert cfg.mcp_host == "localhost" and cfg.qdrant_url is None


def test_ensure_server_never_starts_a_remote_server(monkeypatch):
    monkeypatch.setattr(mcp_client, "server_healthy", lambda cfg: False)
    monkeypatch.setattr(mcp_client.subprocess, "Popen", lambda *a, **k: pytest.fail("started a local server"))
    with pytest.raises(TimeoutError, match="mcp:8000"):
        mcp_client.ensure_server(Config(mcp_host="mcp"), wait=0)


class StrictClient(QdrantClient):
    """Embedded Qdrant that, like a real server, rejects unquoted payload keys containing a space."""
    def _check(self, sel):
        assert not (isinstance(sel, list) and any(" " in k for k in sel)), f"a Qdrant server rejects {sel}"

    def scroll(self, *a, with_payload=True, **k):
        self._check(with_payload)
        return super().scroll(*a, with_payload=with_payload, **k)

    def retrieve(self, *a, with_payload=True, **k):
        self._check(with_payload)
        return super().retrieve(*a, with_payload=with_payload, **k)


def test_payload_reads_work_on_a_qdrant_server():
    client = StrictClient(":memory:")
    client.create_collection("c", vectors_config={"text_dense": models.VectorParams(size=2, distance="Cosine")})
    names = ["Red Kite", "Wooden Train Set", "Dinosaur Puzzle"]
    client.upsert("c", [models.PointStruct(id=i, vector={"text_dense": [1, i / 10]}, payload={
        "Uniq Id": f"u{i}", "Product Name": n, "main_category": "Toys", "category_path": "Toys", "price": 5.0,
        "price_imputed": False, "product_text": f"Product: {n}"}) for i, n in enumerate(names)])
    tools = CatalogTools(SimpleNamespace(client=client, collection="c"))
    assert tools.get_product("u1")["name"] == "Wooden Train Set"
    assert {r["uid"] for r in tools.recommend_products(["u0"], k=2)["results"]} == {"u1", "u2"}
