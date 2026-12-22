"""Section 1: load the Kaggle CSV, clean it, build product texts, download images."""
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .config import Config

# Free-text columns. 'Brand Name' is 100% empty in this dataset, so brand is not used.
TEXT_FIELDS = ["Product Name", "About Product", "Product Specification", "Technical Details"]

# Amazon UI text scraped into 'About Product' (7k+ products have the first one)
BOILERPLATE = ["Make sure this fits by entering your model number."]

PRICE_RE = re.compile(r"\d[\d,]*\.\d{2}")
RANGE_RE = re.compile(r"^\s*\$?\s*[\d,]+\.\d{2}\s*-\s*\$?\s*[\d,]+\.\d{2}\s*$")


# ----------------------------------------------------------------------------- raw data
def ensure_dataset(cfg: Config) -> Path:
    """Download the dataset from Kaggle only if the raw CSV is not already on disk.
    Auth: ~/.kaggle/kaggle.json, or KAGGLE_USERNAME / KAGGLE_KEY in .env."""
    if cfg.raw_csv.exists() and not cfg.force_rebuild:
        print(f"✓ Raw data found: {cfg.raw_csv} — skipping download")
        return cfg.raw_csv

    import kagglehub
    print(f"Downloading {cfg.kaggle_dataset} from Kaggle...")
    dl_dir = Path(kagglehub.dataset_download(cfg.kaggle_dataset))  # kagglehub also caches
    csvs = sorted(dl_dir.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {dl_dir}")
    cfg.raw_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(csvs[0], cfg.raw_csv)
    print(f"✓ Saved {csvs[0].name} → {cfg.raw_csv}")
    return cfg.raw_csv


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the Kaggle Amazon Product Dataset 2020 CSV."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols")
    return df


def missing_value_report(df: pd.DataFrame) -> pd.Series:
    """% missing per column, sorted."""
    return (df.isna().mean() * 100).sort_values(ascending=False).round(1)


# ----------------------------------------------------------------------------- cleaning
def clean_price(val) -> float | None:
    """'$12.99' → 12.99; a range like '$44.00 - $54.95' → its midpoint.
    Messy scraped strings ('$6.94 $ 6 . 94') → the first $x.xx value; nothing found → None."""
    if pd.isna(val):
        return None
    s = str(val)
    nums = [float(n.replace(",", "")) for n in PRICE_RE.findall(s)]
    if not nums:
        return None
    return sum(nums[:2]) / 2 if RANGE_RE.match(s) else nums[0]


def format_price(row: pd.Series) -> str:
    """Price as shown to the LLM: ranges kept as ranges, imputed prices shown as unknown."""
    if row["price_imputed"]:
        return "unknown"
    raw = str(row["Selling Price"])
    return raw.strip() if RANGE_RE.match(raw) else f"${row['price']:.2f}"


def split_category(val) -> tuple[str, str]:
    """'A | B | C' → ('A', 'A > B > C'). Missing → ('Uncategorized', 'Uncategorized')."""
    parts = [p.strip() for p in str(val).split("|") if p.strip()] if pd.notna(val) else []
    if not parts:
        return "Uncategorized", "Uncategorized"
    return parts[0], " > ".join(parts)


def clean_text(val) -> str:
    """Turn '|'-separated bullet lists into sentences, drop scraped boilerplate, collapse whitespace."""
    if pd.isna(val):
        return ""
    text = str(val)
    for b in BOILERPLATE:
        text = text.replace(b, "")
    text = re.sub(r"\s*\|\s*", ". ", text)          # bullets are ' | ' separated: no space before the '.'
    text = re.sub(r"([.!?])(\s*\.)+", r"\1", text)   # '. .' / '! .' left behind by bullets
    text = re.sub(r"\s+", " ", text).strip()
    return text.lstrip(". ").strip()


def impute_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Parse prices; fill gaps with the mean of the full category path, then the top-level
    category, then the whole catalog. `price_imputed` marks the filled rows."""
    df = df.copy()
    df["price"] = df["Selling Price"].apply(clean_price)
    df["price_imputed"] = df["price"].isna()
    for group in ["category_path", "main_category"]:
        df["price"] = df["price"].fillna(df.groupby(group)["price"].transform("mean"))
    df["price"] = df["price"].fillna(df["price"].mean()).round(2)
    return df


def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable rows, normalize text and categories, parse prices, keep all image URLs."""
    df = df.copy()
    df = df.dropna(subset=["Product Name", "Image"])
    df = df.drop_duplicates(subset=["Uniq Id"])
    # 'Image' is a '|' separated list of URLs. Keep every real one (skip Amazon's transparent
    # placeholder); the first is the main image used for CLIP.
    df["image_urls"] = df["Image"].str.split("|").apply(
        lambda urls: [u.strip() for u in urls if u.strip() and "transparent-pixel" not in u])
    df = df[df["image_urls"].str.len() > 0]
    df["image_url"] = df["image_urls"].str[0]
    cats = df["Category"].apply(split_category)
    df["main_category"] = cats.str[0]
    df["category_path"] = cats.str[1]
    for col in TEXT_FIELDS:
        df[col] = df[col].apply(clean_text)
    df = impute_prices(df)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- product texts
def build_product_text(row: pd.Series, max_about_chars: int = 600) -> str:
    """Full product description used as LLM context (stored as payload).
    Imputed prices are shown as unknown so the LLM never quotes an estimate as fact."""
    parts = [
        f"Product: {row['Product Name']}",
        f"Category: {row['category_path']}",
        f"Price: {format_price(row)}",
        f"About: {row['About Product'][:max_about_chars]}",
        f"Specs: {row['Product Specification'][:300]}",
    ]
    return "\n".join(p for p in parts if not p.endswith(": "))


def build_embedding_text(row: pd.Series) -> str:
    """Text for the dense text embedder. MiniLM reads ~256 tokens, so identifying fields go first."""
    return (f"{row['Product Name']}. Category: {row['category_path']}. "
            f"{row['About Product']} {row['Technical Details']} {row['Product Specification']}").strip()


def build_clip_text(row: pd.Series) -> str:
    """Short text for CLIP (77-token limit): most identifying fields first."""
    return f"{row['Product Name']}. {row['main_category']}"


def sample_products(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Random sample of n products; None (or n >= len) keeps everything."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------- images
def download_images(df: pd.DataFrame, image_dir: Path, max_workers: int = 16) -> pd.DataFrame:
    """Download product images in parallel; adds 'image_path' column (None if failed)."""
    import requests
    from tqdm.auto import tqdm

    def _fetch(args):
        uid, url = args
        out = image_dir / f"{uid}.jpg"
        if out.exists():
            return str(out)
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            out.write_bytes(r.content)
            return str(out)
        except Exception:
            return None

    jobs = list(zip(df["Uniq Id"], df["image_url"]))
    with ThreadPoolExecutor(max_workers) as ex:
        paths = list(tqdm(ex.map(_fetch, jobs), total=len(jobs), desc="images"))
    df = df.copy()
    df["image_path"] = paths
    return df


def validate_images(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose image is missing or unreadable."""
    from PIL import Image

    def _ok(p):
        if not p:
            return False
        try:
            with Image.open(p) as im:
                im.verify()
            return True
        except Exception:
            return False

    mask = df["image_path"].apply(_ok)
    print(f"Valid images: {mask.sum():,}/{len(df):,}")
    return df[mask].reset_index(drop=True)


# ----------------------------------------------------------------------------- pipeline
def prepare_products(cfg: Config) -> pd.DataFrame:
    """Full Section 1 pipeline, cached: reuse the cleaned parquet if it exists for this cache key."""
    if cfg.clean_parquet.exists() and not cfg.force_rebuild:
        df = pd.read_parquet(cfg.clean_parquet)
        print(f"✓ Cleaned data found: {cfg.clean_parquet} ({len(df):,} products) — skipping processing")
        return df

    raw_df = load_raw_data(ensure_dataset(cfg))
    print("Missing values (%):\n" + missing_value_report(raw_df).head(20).to_string())
    df = clean_products(raw_df)
    df = sample_products(df, cfg.sample_size, cfg.seed)
    df["product_text"] = df.apply(build_product_text, axis=1)
    df["embedding_text"] = df.apply(build_embedding_text, axis=1)
    df["clip_text"] = df.apply(build_clip_text, axis=1)
    df = validate_images(download_images(df, cfg.image_dir))  # already-downloaded images are skipped
    df.to_parquet(cfg.clean_parquet)
    print(f"✓ Saved {cfg.clean_parquet}")
    return df


def dataset_summary(df: pd.DataFrame) -> str:
    return (f"{len(df):,} products | {df['main_category'].nunique()} top-level categories | "
            f"{df['price_imputed'].mean():.1%} imputed prices | "
            f"{df['image_urls'].str.len().mean():.1f} image URLs per product")


# ----------------------------------------------------------------------------- EDA plots
def plot_category_distribution(df: pd.DataFrame, top_n: int = 15) -> None:
    import matplotlib.pyplot as plt
    df["main_category"].value_counts().head(top_n).plot.barh(figsize=(8, 5))
    plt.gca().invert_yaxis(); plt.title("Top categories"); plt.tight_layout(); plt.show()


def show_sample_products(df: pd.DataFrame, n: int = 6) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    for ax, (_, r) in zip(axes, df.sample(n).iterrows()):
        ax.imshow(Image.open(r["image_path"])); ax.axis("off")
        ax.set_title(r["Product Name"][:30], fontsize=8)
    plt.show()
