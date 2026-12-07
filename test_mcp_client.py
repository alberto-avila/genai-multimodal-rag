"""Smoke test and parity check for mcp_server.py, over the real MCP protocol.

    python test_mcp_client.py            # needs the Qdrant index; stop the app and the notebook first

1. Runs a few searches in-process (CatalogTools), then releases Qdrant.
2. Starts mcp_server.py (unless one is already running), lists its tools and resources, calls every
   tool and resource, and runs the same searches through MCP.
3. Checks that both paths return the same products, and reports the latency MCP adds.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.config import load_config                      # noqa: E402
from src.mcp_client import MCPCatalog, MCPRetriever, ensure_server, server_healthy  # noqa: E402

QUERIES = [("LEGO sets", {"max_price": 50}), ("drone with camera", {}), ("princess costume for girls", {}),
           ("puzzle for toddlers", {"category": "Toys & Games"}), ("soccer ball", {"max_price": 40})]


def timed(fn, *a, repeat: int = 3, **kw):
    """Result and median latency (ms) over `repeat` calls (both sides warm, so the comparison is fair)."""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        times.append(1000 * (time.perf_counter() - t0))
    return out, sorted(times)[len(times) // 2]


def uids(out: dict) -> list[str]:
    return [p["uid"] for p in out.get("results", [])]


def in_process(cfg) -> tuple[dict, dict, str]:
    from src.embeddings import load_models
    from src.tools import CatalogTools
    from src.vectordb import Retriever, get_qdrant_client
    client = get_qdrant_client(cfg.qdrant_path, cfg.qdrant_url)
    catalog = CatalogTools(Retriever.from_config(cfg, client, load_models(cfg)))
    catalog.search_products("warm-up")                  # first call loads lazily; keep it out of the timings
    results, ms = {}, {}
    for q, f in QUERIES:
        out, ms[q] = timed(catalog.search_products, q, **f)
        results[q] = uids(out)
    image = catalog.payloads([results["drone with camera"][0]])[0]["image_path"]
    out, ms["<image>"] = timed(catalog.search_by_image, image)
    results["<image>"] = uids(out)
    client.close()                                       # release the embedded-Qdrant lock for the server
    return results, ms, image


def main() -> None:
    cfg = load_config()
    if server_healthy(cfg):
        sys.exit("An MCP server is already running (it holds Qdrant). Stop it to run the parity check.")

    print("=== In-process (CatalogTools) ===")
    local, local_ms, image = in_process(cfg)
    print(f"  {len(local)} searches done")

    print("\n=== Starting mcp_server.py ===")
    t0 = time.time()
    proc = ensure_server(cfg)
    print(f"  healthy after {time.time() - t0:.1f} s at {cfg.mcp_url}")
    try:
        cat = MCPCatalog(cfg.mcp_url)

        async def discover(s):
            return (await s.list_tools()).tools, (await s.list_resource_templates()).resourceTemplates, \
                   (await s.list_resources()).resources
        tools, templates, resources = cat._submit(discover)
        print("\n=== Tool discovery ===")
        for t in tools:
            print(f"- {t.name}({', '.join(t.inputSchema.get('properties', {}))}): {t.description.splitlines()[0]}")
        print("Resources:", [r.uriTemplate for r in templates] + [str(r.uri) for r in resources])

        print("\n=== Every tool and resource ===")
        res = cat.search_products("LEGO sets", max_price=50)
        first = res["results"][0]
        print("search_products:", [p["name"][:40] for p in res["results"]])
        print("list_categories:", cat.list_categories()[:5], "…")
        print("get_product:", cat.get_product(first["uid"])["name"][:60])
        print("compare_products:", [p["name"][:30] for p in cat.compare_products(uids(res)[:2])["products"]])
        print("similar_products:", [p["name"][:30] for p in cat.similar_products(first["uid"], k=3)["results"]])
        print("recommend_products:", [(p["name"][:30], p["price"]) for p in
                                      cat.recommend_products(uids(res), k=3, max_price=50)["results"]])
        img = cat.search_by_image(image, k=3)
        print("search_by_image:", img["exact_match"], [p["name"][:30] for p in img["results"]])
        print("retrieve:", [(h["Product Name"][:30], round(h.get("rerank_score", h["score"]), 2))
                            for h in MCPRetriever(cat).text("LEGO sets", 3, max_price=50)])
        print("product:// resource:", sorted(cat.read(f"product://{first['uid']}"))[:6], "…")
        print("catalog://categories:", len(cat.read("catalog://categories")), "categories")
        print("bad uid:", cat.get_product("no-such-uid"))
        print("bad args:", cat.call("search_products"))

        print("\n=== Parity and latency (in-process vs MCP) ===")
        cat.search_products("warm-up")
        same, rows = 0, []
        for q, f in QUERIES:
            out, ms = timed(cat.search_products, q, **f)
            ok = uids(out) == local[q]
            same += ok
            rows.append((q, ok, local_ms[q], ms))
        for q, ok, a, b in rows:
            print(f"  {q:28s} same results: {ok!s:5s}  in-process {a:6.0f} ms   MCP {b:6.0f} ms   ({b - a:+.0f} ms)")
        overhead = sorted(b - a for *_, a, b in rows)[len(rows) // 2]
        print(f"Text search: same results on {same}/{len(rows)}; median MCP overhead {overhead:+.0f} ms per call")
        # Images travel as a downscaled JPEG (src/mcp_client.py), so the CLIP vector differs slightly from
        # the one computed on the original file: compare the top match and the overlap, not the exact order.
        out, ms = timed(cat.search_by_image, image)
        got, want = uids(out), local["<image>"]
        print(f"Image search: same top match {got[:1] == want[:1]}, overlap {len(set(got) & set(want))}/{len(want)}, "
              f"in-process {local_ms['<image>']:.0f} ms, MCP {ms:.0f} ms (incl. encoding and upload)")
        cat.close()
    finally:
        if proc is not None:
            proc.terminate()
            print("\nStopped the server this script started.")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    main()
