"""Small helpers in src/vectordb.py, src/tools.py and src/config.py. No Qdrant index or models needed."""
from src.config import INDEX_VERSION, Config
from src.tools import details, summarize
from src.vectordb import _near_duplicate, build_filter, is_exact_match


def test_build_filter():
    assert build_filter() is None
    f = build_filter(category="Toys & Games", max_price=30)
    keys = [c.key for c in f.must]
    assert keys == ["main_category", "price"]
    assert f.must[1].range.lte == 30 and f.must[1].range.gte is None


def test_is_exact_match():
    assert is_exact_match([{"score": 0.92}, {"score": 0.80}])          # high and well ahead
    assert not is_exact_match([{"score": 0.92}, {"score": 0.91}])      # too close to the runner-up
    assert not is_exact_match([{"score": 0.70}, {"score": 0.40}])      # too low
    assert not is_exact_match([{"score": 0.99}])                       # needs a runner-up


def test_near_duplicate():
    assert _near_duplicate("MightySkins Skin Compatible with DJI Mavic", "MightySkins Skin Compatible with GoPro")
    assert _near_duplicate("Plush Bear, Brown, 12 inch", "Plush Bear, Brown, 14 inch")
    assert not _near_duplicate("Wooden Puzzle for Kids", "Remote Control Car")


PAYLOAD = {"Uniq Id": "u1", "Product Name": "Kite", "price": 19.99, "price_imputed": False,
           "main_category": "Toys", "category_path": "Toys > Outdoor",
           "product_text": "Product: Kite\nAbout: " + "x" * 300, "Product Url": "http://a", "image_url": "http://b"}


def test_summarize_truncates_snippet():
    s = summarize(PAYLOAD)
    assert s["uid"] == "u1" and s["price"] == 19.99
    assert s["snippet"].endswith("…") and len(s["snippet"]) == 221


def test_imputed_price_is_hidden():
    p = PAYLOAD | {"price_imputed": True}
    assert summarize(p)["price"] is None and details(p)["price"] is None


def test_cache_key_changes_with_data_settings():
    a, b = Config(), Config(sample_size=50)
    assert a.cache_key != b.cache_key and len(a.cache_key) == 8
    assert a.cache_key == Config().cache_key                          # deterministic
    assert a.collection.endswith(INDEX_VERSION)
