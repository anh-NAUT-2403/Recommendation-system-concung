"""Step 1: Data Engineering & Cleaning for the Con Cung recommendation dataset.

Implements four stages:
  A. Column pruning & type casting (Decimal -> float32, int32/int8, category)
  B. Filtering invalid rows, deduplication, and daily basket aggregation
  C. Referential integrity checks, continuous ID mappings (item2idx/user2idx)
  D. Persisting clean Parquet files + running 6 mandatory sanity checks
"""

from __future__ import annotations

import json
import pickle
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable: Iterable, **_: Any) -> Iterable:
        return iterable


from .config import CleaningConfig, PathConfig

PURCHASE_READ_COLS = [
    "customer_id",
    "item_id",
    "date_key",
    "timestamp",
    "quantity",
    "price",
    "discount",
    "channel",
    "location",
    "event_type",
    "is_deleted",
]

ITEM_READ_COLS = [
    "item_id",
    "price",
    "category_l1_id",
    "category_l2_id",
    "category_l3_id",
    "brand",
    "age_group",
    "gender_target",
    "sale_status",
    "item_type",
    "size",
    "is_deleted",
    "updated_date",
]
ITEM_CAT_COLS = ["brand", "age_group", "gender_target", "item_type", "size"]

USER_READ_COLS = [
    "customer_id",
    "gender",
    "province",
    "region",
    "membership",
    "install_app",
    "location",
    "is_deleted",
    "updated_date",
]
USER_CAT_COLS = ["gender", "province", "region", "membership", "install_app"]


def _to_float32(series: pd.Series) -> pd.Series:
    """Convert numeric or decimal.Decimal object series safely to float32."""
    return pd.to_numeric(series, errors="coerce").astype(np.float32)


def _clean_item_id(series: pd.Series) -> pd.Series:
    """Normalize item_id as stripped string while preserving leading zeros."""
    return series.astype("string").str.strip()


def _normalize_categorical(
    series: pd.Series, unknown_tokens: Tuple[str, ...], unknown_label: str
) -> pd.Series:
    """Map NaN and hidden missing tokens to a single UNKNOWN label."""
    s = series.astype("string").str.strip().str.normalize("NFC")
    mask_unknown = s.isna() | s.isin(unknown_tokens)
    s = s.mask(mask_unknown, unknown_label)
    return s.astype("category")


def _has_decimal_dtype(df: pd.DataFrame) -> List[str]:
    """Return list of columns that contain python decimal.Decimal values."""
    bad_cols: List[str] = []
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().head(50)
            if any(isinstance(v, Decimal) for v in sample):
                bad_cols.append(col)
    return bad_cols


def _sorted_glob(directory: Path, pattern: str) -> List[Path]:
    files = sorted(Path(directory).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched '{pattern}' inside '{directory}'.")
    return files


def clean_items(
    paths: PathConfig, cfg: CleaningConfig
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, filter, deduplicate, and normalize item master table."""
    files = _sorted_glob(paths.raw_2024_dir, paths.item_glob)
    frames = [pd.read_parquet(f, columns=ITEM_READ_COLS) for f in files]
    df = pd.concat(frames, ignore_index=True)

    stats: Dict[str, Any] = {
        "n_files": len(files),
        "raw_rows": int(len(df)),
    }

    # Filter active records & valid item_id
    deleted_count = int((df["is_deleted"] != False).sum())  # noqa: E712
    df = df.loc[df["is_deleted"] == False].copy()  # noqa: E712
    df.drop(columns=["is_deleted"], inplace=True)

    df["item_id"] = _clean_item_id(df["item_id"])
    invalid_id = int((df["item_id"].isna() | (df["item_id"] == "")).sum())
    df = df.loc[~(df["item_id"].isna() | (df["item_id"] == ""))].copy()

    # Deduplicate keeping most recent updated_date
    before_dedup = len(df)
    df.sort_values("updated_date", ascending=True, inplace=True, na_position="first")
    df.drop_duplicates(subset=["item_id"], keep="last", inplace=True)
    df.drop(columns=["updated_date"], inplace=True)
    stats["dropped_deleted"] = deleted_count
    stats["dropped_invalid_id"] = invalid_id
    stats["dropped_duplicate_item_id"] = int(before_dedup - len(df))

    # Numeric casting
    df["price"] = _to_float32(df["price"])
    df["sale_status"] = (
        pd.to_numeric(df["sale_status"], errors="coerce").fillna(0).astype(np.int8)
    )
    for col in ("category_l1_id", "category_l2_id", "category_l3_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(np.int32)

    # Optionally drop inactive items (disabled by default: ~16.5% GT has sale_status == 0)
    stats["sale_status_counts"] = {
        int(k): int(v) for k, v in df["sale_status"].value_counts().items()
    }
    if cfg.drop_inactive_items:
        before_status = len(df)
        df = df.loc[df["sale_status"] == 1].copy()
        stats["dropped_inactive_items"] = int(before_status - len(df))

    # Handle price <= 0 or NaN via category_l2_id median (fallback global median)
    zero_price_mask = df["price"].isna() | (df["price"] <= 0)
    df["is_zero_price"] = zero_price_mask.astype(np.int8)
    stats["zero_or_neg_price_count"] = int(zero_price_mask.sum())
    if zero_price_mask.any():
        valid_prices = df.loc[~zero_price_mask, "price"]
        global_median = float(valid_prices.median()) if len(valid_prices) > 0 else 0.0
        cat_medians = df.loc[~zero_price_mask].groupby("category_l2_id")["price"].median()
        imputed = df.loc[zero_price_mask, "category_l2_id"].map(cat_medians).fillna(global_median)
        df.loc[zero_price_mask, "price"] = imputed.astype(np.float32)

    # Normalize categoricals
    unknown_rates: Dict[str, float] = {}
    for col in ITEM_CAT_COLS:
        df[col] = _normalize_categorical(df[col], cfg.unknown_tokens, cfg.unknown_label)
        unknown_rates[col] = round(float((df[col] == cfg.unknown_label).mean()), 4)

    df.reset_index(drop=True, inplace=True)
    stats["clean_rows"] = int(len(df))
    stats["unknown_rates"] = unknown_rates
    return df, stats


def clean_users(
    paths: PathConfig, cfg: CleaningConfig
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, filter, deduplicate, and normalize user master table.

    Drops `user_id` (64-char hash, 1-to-1 with `customer_id`) and retains
    `customer_id` (int32), matching `final_groundtruth.pkl`.
    """
    files = _sorted_glob(paths.raw_2024_dir, paths.user_glob)
    frames = [pd.read_parquet(f, columns=USER_READ_COLS) for f in files]
    df = pd.concat(frames, ignore_index=True)

    stats: Dict[str, Any] = {
        "n_files": len(files),
        "raw_rows": int(len(df)),
    }

    deleted_count = int((df["is_deleted"] != False).sum())  # noqa: E712
    df = df.loc[df["is_deleted"] == False].copy()  # noqa: E712
    df.drop(columns=["is_deleted"], inplace=True)

    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")
    invalid_id = int(df["customer_id"].isna().sum())
    df = df.loc[df["customer_id"].notna()].copy()
    df["customer_id"] = df["customer_id"].astype(np.int32)

    before_dedup = len(df)
    df.sort_values("updated_date", ascending=True, inplace=True, na_position="first")
    df.drop_duplicates(subset=["customer_id"], keep="last", inplace=True)
    df.drop(columns=["updated_date"], inplace=True)

    df["location"] = pd.to_numeric(df["location"], errors="coerce").fillna(-1).astype(np.int32)

    unknown_rates: Dict[str, float] = {}
    for col in USER_CAT_COLS:
        df[col] = _normalize_categorical(df[col], cfg.unknown_tokens, cfg.unknown_label)
        unknown_rates[col] = round(float((df[col] == cfg.unknown_label).mean()), 4)

    df.reset_index(drop=True, inplace=True)
    stats["dropped_deleted"] = deleted_count
    stats["dropped_invalid_id"] = invalid_id
    stats["dropped_duplicate_customer_id"] = int(before_dedup - len(df))
    stats["clean_rows"] = int(len(df))
    stats["unknown_rates"] = unknown_rates
    return df, stats


def _clean_purchase_chunk(
    chunk: pd.DataFrame, cfg: CleaningConfig
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Filter and cast a single raw purchase chunk."""
    counts = {
        "raw_rows": int(len(chunk)),
        "dropped_deleted": 0,
        "dropped_event_type": 0,
        "dropped_invalid_id": 0,
        "dropped_invalid_qty_price": 0,
        "dropped_out_of_date": 0,
    }

    # 1. Status & event_type
    mask_active = chunk["is_deleted"] == False  # noqa: E712
    counts["dropped_deleted"] = int((~mask_active).sum())
    chunk = chunk.loc[mask_active]

    mask_event = chunk["event_type"] == cfg.valid_event_type
    counts["dropped_event_type"] = int((~mask_event).sum())
    chunk = chunk.loc[mask_event].copy()
    chunk.drop(columns=["is_deleted", "event_type"], inplace=True)
    if chunk.empty:
        return chunk, counts

    # 2. Type casting
    chunk["customer_id"] = pd.to_numeric(chunk["customer_id"], errors="coerce")
    chunk["item_id"] = _clean_item_id(chunk["item_id"])
    mask_valid_id = (
        chunk["customer_id"].notna()
        & chunk["item_id"].notna()
        & (chunk["item_id"] != "")
    )
    counts["dropped_invalid_id"] = int((~mask_valid_id).sum())
    chunk = chunk.loc[mask_valid_id].copy()
    if chunk.empty:
        return chunk, counts

    chunk["customer_id"] = chunk["customer_id"].astype(np.int32)
    chunk["date_key"] = pd.to_numeric(chunk["date_key"], errors="coerce").astype(np.int32)
    chunk["timestamp"] = pd.to_numeric(chunk["timestamp"], errors="coerce").astype(np.int64)
    chunk["quantity"] = pd.to_numeric(chunk["quantity"], errors="coerce")
    chunk["price"] = _to_float32(chunk["price"])
    chunk["discount"] = _to_float32(chunk["discount"]).fillna(np.float32(0.0))
    chunk["location"] = (
        pd.to_numeric(chunk["location"], errors="coerce").fillna(-1).astype(np.int32)
    )
    chunk["channel"] = (
        chunk["channel"].astype("string").str.strip().fillna(cfg.unknown_label)
    )

    # 3. Valid quantity & price
    mask_qp = (
        chunk["quantity"].notna()
        & (chunk["quantity"] > 0)
        & chunk["price"].notna()
        & (chunk["price"] >= 0)
    )
    counts["dropped_invalid_qty_price"] = int((~mask_qp).sum())
    chunk = chunk.loc[mask_qp].copy()
    if chunk.empty:
        return chunk, counts
    chunk["quantity"] = chunk["quantity"].astype(np.int32)

    # 4. Date range
    mask_date = (chunk["date_key"] >= cfg.min_date_key) & (
        chunk["date_key"] <= cfg.max_date_key
    )
    counts["dropped_out_of_date"] = int((~mask_date).sum())
    chunk = chunk.loc[mask_date]
    return chunk, counts


def _aggregate_daily_purchases(df: pd.DataFrame, cfg: CleaningConfig) -> pd.DataFrame:
    """Aggregate duplicate (customer_id, date_key, item_id) into a single daily line."""
    df = df.sort_values("timestamp", ascending=True)
    agg = (
        df.groupby(["customer_id", "date_key", "item_id"], sort=False, as_index=False)
        .agg(
            quantity=("quantity", "sum"),
            price=("price", "mean"),
            discount=("discount", "sum"),
            timestamp=("timestamp", "min"),
            channel=("channel", "first"),
            location=("location", "first"),
        )
    )
    agg["customer_id"] = agg["customer_id"].astype(np.int32)
    agg["date_key"] = agg["date_key"].astype(np.int32)
    agg["quantity"] = agg["quantity"].astype(np.int32)
    if cfg.quantity_cap is not None:
        agg["quantity"] = agg["quantity"].clip(upper=cfg.quantity_cap).astype(np.int32)
    agg["price"] = agg["price"].astype(np.float32)
    agg["discount"] = agg["discount"].astype(np.float32)
    agg["timestamp"] = agg["timestamp"].astype(np.int64)
    agg["location"] = agg["location"].astype(np.int32)
    agg["channel"] = _normalize_categorical(
        agg["channel"], cfg.unknown_tokens, cfg.unknown_label
    )
    return agg


def clean_purchases(
    paths: PathConfig, cfg: CleaningConfig, show_progress: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load all daily purchase chunks (plus optional 01-2025.pkl) and aggregate per day.

    Prunes columns and casts Decimal -> float32 per chunk before concatenating
    so peak RAM stays low even when processing all 72 files together.
    """
    files = _sorted_glob(paths.raw_2024_dir, paths.purchase_glob)
    cleaned_chunks: List[pd.DataFrame] = []

    totals = {
        "raw_rows": 0,
        "dropped_deleted": 0,
        "dropped_event_type": 0,
        "dropped_invalid_id": 0,
        "dropped_invalid_qty_price": 0,
        "dropped_out_of_date": 0,
    }

    iterator = tqdm(files, desc="Reading purchase chunks") if show_progress else files
    for f in iterator:
        chunk, counts = _clean_purchase_chunk(pd.read_parquet(f, columns=PURCHASE_READ_COLS), cfg)
        for k, v in counts.items():
            totals[k] += v
        if not chunk.empty:
            cleaned_chunks.append(chunk)

    included_jan2025 = False
    if cfg.include_jan2025 and paths.jan2025_path.exists():
        print(f"Including {paths.jan2025_path.name} into purchase history...")
        jan_raw = pd.read_pickle(paths.jan2025_path)[PURCHASE_READ_COLS]
        jan_chunk, counts = _clean_purchase_chunk(jan_raw, cfg)
        del jan_raw
        for k, v in counts.items():
            totals[k] += v
        if not jan_chunk.empty:
            cleaned_chunks.append(jan_chunk)
            included_jan2025 = True

    if not cleaned_chunks:
        raise ValueError("No valid purchase rows remained after filtering.")

    df = pd.concat(cleaned_chunks, ignore_index=True)
    del cleaned_chunks

    rows_before_agg = len(df)
    qty_quantiles_raw = {
        str(q): float(df["quantity"].quantile(q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)
    }

    agg = _aggregate_daily_purchases(df, cfg)
    del df

    stats: Dict[str, Any] = {
        "n_files_2024": len(files),
        "included_jan2025": included_jan2025,
        **totals,
        "rows_before_daily_agg": int(rows_before_agg),
        "merged_duplicate_daily_rows": int(rows_before_agg - len(agg)),
        "clean_rows": int(len(agg)),
        "n_unique_customers": int(agg["customer_id"].nunique()),
        "n_unique_items": int(agg["item_id"].nunique()),
        "n_unique_baskets": int(agg[["customer_id", "date_key"]].drop_duplicates().shape[0]),
        "date_key_min": int(agg["date_key"].min()),
        "date_key_max": int(agg["date_key"].max()),
        "quantity_quantiles_before_agg": qty_quantiles_raw,
        "quantity_cap_applied": cfg.quantity_cap,
    }
    return agg, stats


def build_id_mappings(
    purchases: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame
) -> Dict[str, Any]:
    """Create contiguous 0..N-1 index mappings for items and customers."""
    all_items = sorted(
        set(items["item_id"].astype(str).tolist())
        | set(purchases["item_id"].astype(str).tolist())
    )
    all_users = sorted(
        set(users["customer_id"].astype(int).tolist())
        | set(purchases["customer_id"].astype(int).tolist())
    )
    item2idx = {item_id: idx for idx, item_id in enumerate(all_items)}
    idx2item = {idx: item_id for idx, item_id in enumerate(all_items)}
    user2idx = {cust_id: idx for idx, cust_id in enumerate(all_users)}
    idx2user = {idx: cust_id for idx, cust_id in enumerate(all_users)}
    return {
        "item2idx": item2idx,
        "idx2item": idx2item,
        "user2idx": user2idx,
        "idx2user": idx2user,
        "n_items": len(all_items),
        "n_users": len(all_users),
    }


def build_baskets(purchases: pd.DataFrame) -> pd.DataFrame:
    """Group cleaned purchases into ordered daily baskets per customer."""
    if "item_idx" not in purchases.columns:
        raise ValueError("Expected 'item_idx' column in purchases DataFrame.")
    ordered = purchases.sort_values(["customer_id", "date_key", "item_idx"])
    baskets = (
        ordered.groupby(["customer_id", "date_key"], sort=False, as_index=False)
        .agg(
            item_idx=("item_idx", list),
            quantity=("quantity", list),
            basket_size=("item_idx", "size"),
        )
    )
    baskets["basket_size"] = baskets["basket_size"].astype(np.int16)
    return baskets


def inspect_jan2025_vs_groundtruth(
    jan2025_path: Path, groundtruth_path: Path
) -> Dict[str, Any]:
    """Compare 01-2025.pkl against final_groundtruth.pkl to confirm test month."""
    jan_path = Path(jan2025_path)
    gt_path = Path(groundtruth_path)
    if not jan_path.exists():
        return {"status": "skipped", "reason": f"Missing {jan_path}"}
    if not gt_path.exists():
        return {"status": "skipped", "reason": f"Missing {gt_path}"}

    jan_obj = pd.read_pickle(jan_path)
    gt_df = pd.read_pickle(gt_path)
    info: Dict[str, Any] = {
        "jan2025_type": type(jan_obj).__name__,
        "gt_rows": int(len(gt_df)),
        "gt_columns": list(gt_df.columns),
    }

    if isinstance(jan_obj, pd.DataFrame):
        info["jan2025_shape"] = list(jan_obj.shape)
        info["jan2025_columns"] = list(jan_obj.columns)
        for col in ("date_key", "created_date", "timestamp"):
            if col in jan_obj.columns:
                info[f"jan2025_{col}_min"] = str(jan_obj[col].min())
                info[f"jan2025_{col}_max"] = str(jan_obj[col].max())
        if "customer_id" in jan_obj.columns and "customer_id" in gt_df.columns:
            jan_users = set(jan_obj["customer_id"].dropna().astype(int).tolist())
            gt_users = set(gt_df["customer_id"].dropna().astype(int).tolist())
            overlap = len(jan_users & gt_users)
            info["jan2025_unique_users"] = len(jan_users)
            info["gt_users_in_jan2025_count"] = overlap
            info["gt_users_in_jan2025_rate"] = round(overlap / max(len(gt_users), 1), 4)
    return info


def run_sanity_checks(
    purchases: pd.DataFrame,
    items: pd.DataFrame,
    users: pd.DataFrame,
    id_mappings: Dict[str, Any],
    cfg: CleaningConfig,
    groundtruth_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the 6 mandatory sanity checks defined in the baseline blueprint."""
    checks: Dict[str, bool] = {}

    # 1. No Decimal columns left
    dec_p = _has_decimal_dtype(purchases)
    dec_i = _has_decimal_dtype(items)
    dec_u = _has_decimal_dtype(users)
    checks["no_decimal_columns"] = len(dec_p) == 0 and len(dec_i) == 0 and len(dec_u) == 0

    # 2. Zero duplicate (customer_id, date_key, item_idx)
    dup_purchase = int(purchases.duplicated(["customer_id", "date_key", "item_idx"]).sum())
    checks["no_duplicate_daily_purchase"] = dup_purchase == 0

    # 3. Leading zeros preserved in item_id & mapping round-trip works
    leading_zero_items = items["item_id"].astype(str).str.startswith("0")
    has_leading_zeros = bool(leading_zero_items.any())
    idx2item = id_mappings["idx2item"]
    sample_idx = int(purchases["item_idx"].iloc[0])
    roundtrip_ok = isinstance(idx2item[sample_idx], str)
    checks["item_id_string_roundtrip_ok"] = has_leading_zeros and roundtrip_ok

    # 4. quantity > 0 and valid YYYYMMDD date_key
    checks["valid_quantity_and_date_key"] = bool(
        (purchases["quantity"] > 0).all()
        and (purchases["date_key"] >= cfg.min_date_key).all()
        and (purchases["date_key"] <= cfg.max_date_key).all()
    )

    # 5. Unique primary keys in master tables
    checks["unique_master_primary_keys"] = bool(
        items["item_id"].is_unique and users["customer_id"].is_unique
    )

    # 6. Referential integrity & groundtruth overlap summary
    item_set = set(items["item_id"].astype(str).tolist())
    purchase_item_ids = purchases["item_idx"].map(idx2item)
    matched_purchase_items = float(purchase_item_ids.isin(item_set).mean())

    integrity: Dict[str, Any] = {
        "purchase_item_in_master_rate": round(matched_purchase_items, 4),
        "n_items_with_leading_zero": int(leading_zero_items.sum()),
        "duplicate_daily_purchase_rows": dup_purchase,
        "decimal_cols_found": {"purchase": dec_p, "item": dec_i, "user": dec_u},
    }

    if groundtruth_path is not None and Path(groundtruth_path).exists():
        gt = pd.read_pickle(groundtruth_path)
        hist_users = set(purchases["customer_id"].unique().tolist())
        gt_users = set(gt["customer_id"].astype(int).tolist())
        warm_users = len(gt_users & hist_users)
        integrity["gt_total_users"] = len(gt_users)
        integrity["gt_warm_users"] = warm_users
        integrity["gt_cold_start_rate"] = round(1.0 - warm_users / max(len(gt_users), 1), 4)
        checks["groundtruth_checked"] = True
    else:
        checks["groundtruth_checked"] = False

    return {"checks": checks, "all_core_passed": all(checks[k] for k in list(checks)[:5]), "integrity": integrity}


def run_all(
    paths: Optional[PathConfig] = None,
    cfg: Optional[CleaningConfig] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run full Step 1 cleaning pipeline and persist clean artifacts to Drive."""
    paths = paths or PathConfig()
    cfg = cfg or CleaningConfig()
    paths.ensure_dirs()

    print("[1/5] Cleaning items table...")
    items, item_stats = clean_items(paths, cfg)

    print("[2/5] Cleaning users table...")
    users, user_stats = clean_users(paths, cfg)

    print("[3/5] Cleaning & aggregating purchase chunks...")
    purchases, purchase_stats = clean_purchases(paths, cfg, show_progress=show_progress)

    print("[4/5] Building contiguous ID mappings & attaching item_idx...")
    id_mappings = build_id_mappings(purchases, items, users)
    item2idx = id_mappings["item2idx"]

    items["item_idx"] = items["item_id"].astype(str).map(item2idx).astype(np.int32)
    purchases["item_idx"] = purchases["item_id"].astype(str).map(item2idx).astype(np.int32)
    # Drop raw string item_id from the large purchases table; keep item_idx (int32)
    # for fast downstream groupby/merge and map back via id_mappings.pkl at eval time.
    purchases.drop(columns=["item_id"], inplace=True)
    purchases = purchases[
        ["customer_id", "item_idx", "date_key", "timestamp", "quantity", "price", "discount", "channel", "location"]
    ]

    print("[5/5] Running sanity checks & saving Parquet artifacts...")
    sanity = run_sanity_checks(
        purchases=purchases,
        items=items,
        users=users,
        id_mappings=id_mappings,
        cfg=cfg,
        groundtruth_path=paths.groundtruth_path,
    )

    purchases.to_parquet(
        paths.purchases_clean_path, index=False, compression=cfg.parquet_compression
    )
    items.to_parquet(
        paths.items_clean_path, index=False, compression=cfg.parquet_compression
    )
    users.to_parquet(
        paths.users_clean_path, index=False, compression=cfg.parquet_compression
    )
    with open(paths.id_mappings_path, "wb") as f:
        pickle.dump(id_mappings, f, protocol=pickle.HIGHEST_PROTOCOL)

    report = {
        "items": item_stats,
        "users": user_stats,
        "purchases": purchase_stats,
        "mappings": {"n_items": id_mappings["n_items"], "n_users": id_mappings["n_users"]},
        "sanity": sanity,
    }
    with open(paths.data_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== STEP 1 SANITY CHECKS ===")
    for name, passed in sanity["checks"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if not sanity["all_core_passed"]:
        raise RuntimeError(f"One or more core sanity checks failed: {sanity['checks']}")

    print(f"\nSaved cleaned outputs to: {paths.processed_dir}")
    return report


def append_jan2025(
    paths: Optional[PathConfig] = None,
    cfg: Optional[CleaningConfig] = None,
    jan2025_start_key: int = 20250101,
) -> Dict[str, Any]:
    """Fast, idempotent append of `01-2025.pkl` into existing `purchases_clean.parquet`.

    Reuses already-cleaned 2024 artifacts so you do not have to re-read all 72
    raw 2024 chunks on Colab (~15-30s instead of ~9 min). Safe to re-run: any
    existing rows with `date_key >= jan2025_start_key` are dropped first.
    """
    paths = paths or PathConfig()
    cfg = cfg or CleaningConfig()

    for required in (
        paths.purchases_clean_path,
        paths.items_clean_path,
        paths.users_clean_path,
        paths.id_mappings_path,
        paths.jan2025_path,
    ):
        if not Path(required).exists():
            raise FileNotFoundError(
                f"Required file missing for append_jan2025: {required}. "
                "Run `run_all()` first if 2024 data has not been cleaned yet."
            )

    print("[1/4] Loading existing cleaned artifacts...")
    purchases_2024 = pd.read_parquet(paths.purchases_clean_path)
    items = pd.read_parquet(paths.items_clean_path)
    users = pd.read_parquet(paths.users_clean_path)
    with open(paths.id_mappings_path, "rb") as f:
        id_mappings = pickle.load(f)

    # Idempotency: drop any prior >= 20250101 rows before re-appending
    removed_existing = int((purchases_2024["date_key"] >= jan2025_start_key).sum())
    if removed_existing > 0:
        purchases_2024 = purchases_2024.loc[
            purchases_2024["date_key"] < jan2025_start_key
        ].copy()
        print(f"  Removed {removed_existing:,} previously appended >= {jan2025_start_key} rows.")

    print(f"[2/4] Reading & cleaning {paths.jan2025_path.name}...")
    jan_raw = pd.read_pickle(paths.jan2025_path)[PURCHASE_READ_COLS]
    jan_chunk, jan_counts = _clean_purchase_chunk(jan_raw, cfg)
    del jan_raw
    jan_chunk = jan_chunk.loc[jan_chunk["date_key"] >= jan2025_start_key].copy()
    if jan_chunk.empty:
        raise ValueError(f"No valid rows >= {jan2025_start_key} found in {paths.jan2025_path}.")

    jan_rows_before_agg = len(jan_chunk)
    jan_agg = _aggregate_daily_purchases(jan_chunk, cfg)
    del jan_chunk

    print("[3/4] Updating ID mappings & concatenating...")
    item2idx: Dict[str, int] = id_mappings["item2idx"]
    idx2item: Dict[int, str] = id_mappings["idx2item"]
    user2idx: Dict[int, int] = id_mappings["user2idx"]
    idx2user: Dict[int, int] = id_mappings["idx2user"]

    new_items = sorted(set(jan_agg["item_id"].astype(str).unique()) - set(item2idx.keys()))
    for item_id in new_items:
        new_idx = len(item2idx)
        item2idx[item_id] = new_idx
        idx2item[new_idx] = item_id

    new_users = sorted(set(int(u) for u in jan_agg["customer_id"].unique()) - set(user2idx.keys()))
    for cust_id in new_users:
        new_idx = len(user2idx)
        user2idx[cust_id] = new_idx
        idx2user[new_idx] = cust_id

    id_mappings["n_items"] = len(item2idx)
    id_mappings["n_users"] = len(user2idx)

    jan_agg["item_idx"] = jan_agg["item_id"].astype(str).map(item2idx).astype(np.int32)
    jan_agg.drop(columns=["item_id"], inplace=True)
    jan_agg = jan_agg[purchases_2024.columns.tolist()]

    # Align categorical `channel` categories so concat preserves category dtype
    all_channels = sorted(
        set(purchases_2024["channel"].cat.categories.tolist())
        | set(jan_agg["channel"].cat.categories.tolist())
    )
    purchases_2024["channel"] = purchases_2024["channel"].cat.set_categories(all_channels)
    jan_agg["channel"] = jan_agg["channel"].cat.set_categories(all_channels)

    combined = pd.concat([purchases_2024, jan_agg], ignore_index=True)
    n_rows_2024 = len(purchases_2024)
    n_rows_jan = len(jan_agg)
    del purchases_2024, jan_agg

    print("[4/4] Running sanity checks & saving updated artifacts...")
    sanity = run_sanity_checks(
        purchases=combined,
        items=items,
        users=users,
        id_mappings=id_mappings,
        cfg=cfg,
        groundtruth_path=paths.groundtruth_path,
    )

    combined.to_parquet(
        paths.purchases_clean_path, index=False, compression=cfg.parquet_compression
    )
    with open(paths.id_mappings_path, "wb") as f:
        pickle.dump(id_mappings, f, protocol=pickle.HIGHEST_PROTOCOL)

    report: Dict[str, Any] = {}
    if Path(paths.data_report_path).exists():
        with open(paths.data_report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    report.setdefault("purchases", {})
    report["purchases"].update(
        {
            "included_jan2025": True,
            "rows_2024_clean": int(n_rows_2024),
            "rows_jan2025_clean": int(n_rows_jan),
            "clean_rows": int(len(combined)),
            "n_unique_customers": int(combined["customer_id"].nunique()),
            "n_unique_items": int(combined["item_idx"].nunique()),
            "n_unique_baskets": int(
                combined[["customer_id", "date_key"]].drop_duplicates().shape[0]
            ),
            "date_key_min": int(combined["date_key"].min()),
            "date_key_max": int(combined["date_key"].max()),
        }
    )
    report["jan2025_append"] = {
        **jan_counts,
        "rows_before_daily_agg": int(jan_rows_before_agg),
        "clean_rows_appended": int(n_rows_jan),
        "new_items_added_to_mapping": len(new_items),
        "new_users_added_to_mapping": len(new_users),
        "removed_prior_jan2025_rows": removed_existing,
    }
    report["mappings"] = {"n_items": id_mappings["n_items"], "n_users": id_mappings["n_users"]}
    report["sanity"] = sanity

    with open(paths.data_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"\nAppended {n_rows_jan:,} Jan-2025 rows -> total {len(combined):,} rows "
        f"(new items: {len(new_items):,}, new users: {len(new_users):,})."
    )
    print("=== STEP 1 SANITY CHECKS (AFTER JAN 2025 APPEND) ===")
    for name, passed in sanity["checks"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if not sanity["all_core_passed"]:
        raise RuntimeError(f"One or more core sanity checks failed: {sanity['checks']}")

    return report
