"""Cleaning and text-building helpers (src/data.py). No files, network or models needed."""
import pandas as pd
import pytest

from src.data import (build_clip_text, build_product_text, clean_price, clean_text, format_price,
                      impute_prices, split_category)


@pytest.mark.parametrize("raw, expected", [
    ("$12.99", 12.99),
    ("$1,299.00", 1299.00),
    ("$44.00 - $54.00", 49.00),           # a range becomes its midpoint
    ("$6.94 $ 6 . 94", 6.94),             # messy scraped text: first $x.xx value
    ("Free", None),
    (None, None),
    (float("nan"), None),
])
def test_clean_price(raw, expected):
    assert clean_price(raw) == expected


def test_split_category():
    assert split_category("Toys & Games | Puzzles | Jigsaw") == ("Toys & Games", "Toys & Games > Puzzles > Jigsaw")
    assert split_category(None) == ("Uncategorized", "Uncategorized")
    assert split_category(" | ") == ("Uncategorized", "Uncategorized")


def test_clean_text_removes_boilerplate():
    raw = "Make sure this fits by entering your model number. | Soft plush"
    assert clean_text(raw) == "Soft plush"
    assert clean_text(None) == ""


# Regression test: the raw bullets are separated by " | ", and the first version of clean_text
# left "plush . Machine" (fixed in DATA_VERSION v3).
@pytest.mark.parametrize("raw, expected", [
    ("Soft plush |  Machine washable.", "Soft plush. Machine washable."),
    ("Soft plush|Machine washable", "Soft plush. Machine washable"),      # no spaces around the bar
    ("Fun! | Safe.", "Fun! Safe."),                                         # keep the bullet's own punctuation
    ("Soft plush |  | Machine washable", "Soft plush. Machine washable"),   # empty bullet
    ("Weighs 1.5 lb | 3 pieces", "Weighs 1.5 lb. 3 pieces"),                # decimals untouched
])
def test_clean_text_joins_bullets_into_sentences(raw, expected):
    assert clean_text(raw) == expected


def test_impute_prices_uses_category_mean_and_flags_rows():
    df = pd.DataFrame({
        "Selling Price": ["$10.00", "$20.00", None],
        "category_path": ["A > B", "A > B", "A > B"],
        "main_category": ["A", "A", "A"],
    })
    out = impute_prices(df)
    assert out["price"].tolist() == [10.0, 20.0, 15.0]
    assert out["price_imputed"].tolist() == [False, False, True]


def _row(**kw):
    base = {"Product Name": "Wooden Puzzle", "category_path": "Toys > Puzzles", "main_category": "Toys",
            "Selling Price": "$9.50", "price": 9.5, "price_imputed": False,
            "About Product": "Ten pieces.", "Product Specification": ""}
    return pd.Series(base | kw)


def test_format_price():
    assert format_price(_row()) == "$9.50"
    assert format_price(_row(**{"Selling Price": "$5.00 - $7.00", "price": 6.0})) == "$5.00 - $7.00"
    assert format_price(_row(price_imputed=True)) == "unknown"   # never show an estimate as a fact


def test_build_product_text_skips_empty_fields():
    text = build_product_text(_row())
    assert text.splitlines() == ["Product: Wooden Puzzle", "Category: Toys > Puzzles",
                                 "Price: $9.50", "About: Ten pieces."]   # empty Specs line dropped


def test_build_clip_text_is_short():
    assert build_clip_text(_row()) == "Wooden Puzzle. Toys"
