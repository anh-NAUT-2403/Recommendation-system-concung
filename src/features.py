"""Step 4 — Baseline Feature Engineering for Stage 2 (LightGBM).

Builds 19 compact, leakage-free features for every (customer_id, item_idx)
candidate pair using strictly historical transactions `date_key <= cutoff_date`:

  Group 1 — Stage 1 signals (8):
      m2_r_hat, m2_p_ugp, m2_s_tpi, m2_alpha, m2_rank, pop_rank_30d, from_m2, from_pop
  Group 2 — User x Item interaction (3):
      ui_buy_count, ui_days_since_last, ui_in_last_basket
  Group 3 — User profile & history (4):
      user_total_baskets, user_total_items, user_recency_days, membership
  Group 4 — Item metadata (4):
      item_price, category_l1_id, category_l2_id, sale_status

Performance note:
    Avoids 50M-row pandas hash merges by using sorted `np.searchsorted` lookups
    on int32/int64 keys and direct array indexing on `item_idx`.
"""

from __future__ import annotations

import pickle
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PathConfig, SplitConfig, Stage2Config
from .split import get_history

STAGE1_FEATURES: List[str] = [
    "m2_r_hat",
    "m2_p_ugp",
    "m2_s_tpi",
    "m2_alpha",
    "m2_rank",
    "pop_rank_30d",
    "from_m2",
    "from_pop",
]

UI_FEATURES: List[str] = [
    "ui_buy_count",
    "ui_days_since_last",
    "ui_in_last_basket",
]

USER_FEATURES: List[str] = [
    "user_total_baskets",
    "user_total_items",
    "user_recency_days",
    "membership",
]

ITEM_FEATURES: List[str] = [
    "item_price",
    "category_l1_id",
    "category_l2_id",
    "sale_status",
]

FEATURE_COLS: List[str] = STAGE1_FEATURES + UI_FEATURES + USER_FEATURES + ITEM_FEATURES
CATEGORICAL_FEATURES: List[str] = ["membership", "category_l1_id", "category_l2_id"]
MEMBERSHIP_CATEGORIES: List[str] = ["Standard", "Gold", "Diamond", "UNKNOWN"]


def _date_keys_to_ordinals(date_keys: np.ndarray) -> np.ndarray:
    """Fast vectorized conversion of YYYYMMDD int32 array to calendar day ordinals."""
    uniq = np.unique(date_keys)
    ords = np.array(
        [datetime.strptime(str(int(d)), "%Y%m%d").toordinal() for d in uniq],
        dtype=np.int32,
    )
    pos = np.searchsorted(uniq, date_keys)
    return ords[pos]


def _lookup_sorted_int64(
    sorted_keys: np.ndarray, query_keys: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (matched_mask, matched_positions) for `query_keys` in `sorted_keys`."""
    if len(sorted_keys) == 0 or len(query_keys) == 0:
        return np.zeros(len(query_keys), dtype=bool), np.zeros(len(query_keys), dtype=np.int64)
    pos = np.searchsorted(sorted_keys, query_keys)
    in_bounds = pos < len(sorted_keys)
    matched = np.zeros(len(query_keys), dtype=bool)
    matched[in_bounds] = sorted_keys[pos[in_bounds]] == query_keys[in_bounds]
    return matched, pos


def downsample_train_candidates(
    candidates: pd.DataFrame,
    neg_per_pos: Optional[float],
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Keep 100% of positive rows and uniformly subsample negatives on TRAIN only."""
    n_total = len(candidates)
    pos_mask = candidates["label"].to_numpy(dtype=np.int8) == 1
    n_pos = int(pos_mask.sum())
    n_neg = n_total - n_pos

    if neg_per_pos is None or n_pos == 0 or n_neg == 0:
        return candidates, {
            "downsampled": False,
            "raw_rows": n_total,
            "kept_rows": n_total,
            "pos_rows": n_pos,
            "neg_rows": n_neg,
            "neg_per_pos": round(n_neg / max(n_pos, 1), 2),
        }

    target_neg = int(round(n_pos * neg_per_pos))
    if target_neg >= n_neg:
        return candidates, {
            "downsampled": False,
            "raw_rows": n_total,
            "kept_rows": n_total,
            "pos_rows": n_pos,
            "neg_rows": n_neg,
            "neg_per_pos": round(n_neg / max(n_pos, 1), 2),
        }

    rng = np.random.default_rng(seed)
    neg_indices = np.flatnonzero(~pos_mask)
    sampled_neg = rng.choice(neg_indices, size=target_neg, replace=False)
    pos_indices = np.flatnonzero(pos_mask)
    keep_idx = np.sort(np.concatenate([pos_indices, sampled_neg]))

    out = candidates.iloc[keep_idx].reset_index(drop=True)
    return out, {
        "downsampled": True,
        "raw_rows": int(n_total),
        "kept_rows": int(len(out)),
        "pos_rows": n_pos,
        "neg_rows": int(target_neg),
        "neg_per_pos": round(target_neg / max(n_pos, 1), 2),
    }


def build_features_for_split(
    split_name: str,
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    stage2_cfg: Optional[Stage2Config] = None,
    downsample_train: bool = True,
    save_parquet: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build 19 baseline features for a split's Stage 1 candidates."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    stage2_cfg = stage2_cfg or Stage2Config()
    paths.ensure_dirs()

    t0 = time.time()
    window = split_cfg.get(split_name)
    cand_path = paths.stage1_dir / f"{split_name}_candidates.parquet"
    if not cand_path.exists():
        raise FileNotFoundError(
            f"Stage 1 candidates not found: {cand_path}. Run Step 3 (Stage 1) first."
        )

    print(f"\n[Features:{split_name}] Loading Stage 1 candidates from {cand_path.name}...")
    cands = pd.read_parquet(cand_path)

    ds_stats: Dict[str, Any] = {"downsampled": False, "raw_rows": int(len(cands)), "kept_rows": int(len(cands))}
    if split_name == "train" and downsample_train and "label" in cands.columns:
        cands, ds_stats = downsample_train_candidates(
            cands, neg_per_pos=stage2_cfg.train_neg_per_pos, seed=stage2_cfg.seed
        )
        print(
            f"[Features:train] Downsampled negatives: {ds_stats['raw_rows']:,} -> "
            f"{ds_stats['kept_rows']:,} rows (pos={ds_stats['pos_rows']:,}, "
            f"ratio={ds_stats['neg_per_pos']}:1)"
        )

    # Load strictly historical purchases <= cutoff_date and filter to target customers
    print(f"[Features:{split_name}] Computing User & UserxItem history features (<= {window.cutoff_date})...")
    purchases = pd.read_parquet(
        paths.purchases_clean_path, columns=["customer_id", "item_idx", "date_key"]
    )
    hist = get_history(purchases, split_name, split_cfg)
    del purchases
    if not hist.empty:
        assert int(hist["date_key"].max()) <= window.cutoff_date, (
            f"LEAKAGE in features: max(hist.date_key)={hist['date_key'].max()} > {window.cutoff_date}"
        )

    target_users = np.unique(cands["customer_id"].to_numpy(dtype=np.int32))
    hist = hist.loc[hist["customer_id"].isin(target_users)].copy()

    cutoff_ord = datetime.strptime(str(int(window.cutoff_date)), "%Y%m%d").toordinal()
    cand_cust = cands["customer_id"].to_numpy(dtype=np.int32)
    cand_item = cands["item_idx"].to_numpy(dtype=np.int32)
    n_cands = len(cands)

    # --- Group 3 (history part) & Group 2 (User x Item) ---
    u_baskets = np.zeros(n_cands, dtype=np.int16)
    u_items = np.zeros(n_cands, dtype=np.int32)
    u_recency = np.full(n_cands, np.nan, dtype=np.float32)

    ui_count = np.zeros(n_cands, dtype=np.int16)
    ui_days = np.full(n_cands, np.nan, dtype=np.float32)
    ui_last = np.zeros(n_cands, dtype=np.int8)

    if not hist.empty:
        hist["day_ord"] = _date_keys_to_ordinals(hist["date_key"].to_numpy(dtype=np.int32))

        # User-level history stats
        user_agg = (
            hist.groupby("customer_id", sort=True)
            .agg(
                user_total_baskets=("date_key", "nunique"),
                user_total_items=("item_idx", "size"),
                user_last_day=("day_ord", "max"),
            )
            .reset_index()
        )
        u_keys = user_agg["customer_id"].to_numpy(dtype=np.int64)
        u_matched, u_pos = _lookup_sorted_int64(u_keys, cand_cust.astype(np.int64))
        u_baskets[u_matched] = (
            user_agg["user_total_baskets"].to_numpy(dtype=np.int32)[u_pos[u_matched]].clip(max=32767).astype(np.int16)
        )
        u_items[u_matched] = user_agg["user_total_items"].to_numpy(dtype=np.int32)[u_pos[u_matched]]
        u_recency[u_matched] = (
            cutoff_ord - user_agg["user_last_day"].to_numpy(dtype=np.int32)[u_pos[u_matched]]
        ).astype(np.float32)

        # User x Item interaction stats
        ui_agg = (
            hist.groupby(["customer_id", "item_idx"], sort=False)
            .agg(
                ui_buy_count=("day_ord", "size"),
                ui_last_day=("day_ord", "max"),
            )
            .reset_index()
        )
        # Attach user_last_day to compute ui_in_last_basket
        u_last_map_pos = np.searchsorted(u_keys, ui_agg["customer_id"].to_numpy(dtype=np.int64))
        ui_user_last = user_agg["user_last_day"].to_numpy(dtype=np.int32)[u_last_map_pos]
        ui_in_last_arr = (ui_agg["ui_last_day"].to_numpy(dtype=np.int32) == ui_user_last).astype(np.int8)

        stride = np.int64(max(int(cand_item.max()), int(ui_agg["item_idx"].max())) + 2)
        ui_keys = (
            ui_agg["customer_id"].to_numpy(dtype=np.int64) * stride
            + ui_agg["item_idx"].to_numpy(dtype=np.int64)
        )
        order = np.argsort(ui_keys)
        ui_keys_sorted = ui_keys[order]
        ui_count_sorted = ui_agg["ui_buy_count"].to_numpy(dtype=np.int32)[order].clip(max=32767).astype(np.int16)
        ui_days_sorted = (cutoff_ord - ui_agg["ui_last_day"].to_numpy(dtype=np.int32)[order]).astype(np.float32)
        ui_last_sorted = ui_in_last_arr[order]

        cand_ui_keys = cand_cust.astype(np.int64) * stride + cand_item.astype(np.int64)
        ui_matched, ui_pos = _lookup_sorted_int64(ui_keys_sorted, cand_ui_keys)
        ui_count[ui_matched] = ui_count_sorted[ui_pos[ui_matched]]
        ui_days[ui_matched] = ui_days_sorted[ui_pos[ui_matched]]
        ui_last[ui_matched] = ui_last_sorted[ui_pos[ui_matched]]

        del hist, user_agg, ui_agg, ui_keys, ui_keys_sorted, cand_ui_keys

    cands["ui_buy_count"] = ui_count
    cands["ui_days_since_last"] = ui_days
    cands["ui_in_last_basket"] = ui_last
    cands["user_total_baskets"] = u_baskets
    cands["user_total_items"] = u_items
    cands["user_recency_days"] = u_recency

    # --- Group 3 (master user profile: membership) ---
    print(f"[Features:{split_name}] Attaching User & Item master metadata...")
    users = pd.read_parquet(paths.users_clean_path, columns=["customer_id", "membership"])
    users = users.loc[users["customer_id"].isin(target_users)].sort_values("customer_id")
    um_keys = users["customer_id"].to_numpy(dtype=np.int64)
    um_vals = users["membership"].astype(str).to_numpy()
    um_matched, um_pos = _lookup_sorted_int64(um_keys, cand_cust.astype(np.int64))
    membership_arr = np.full(n_cands, "UNKNOWN", dtype=object)
    membership_arr[um_matched] = um_vals[um_pos[um_matched]]
    cands["membership"] = pd.Categorical(membership_arr, categories=MEMBERSHIP_CATEGORIES)
    del users, membership_arr

    # --- Group 4 (Item metadata via direct item_idx array indexing) ---
    with open(paths.id_mappings_path, "rb") as f:
        n_items = int(pickle.load(f)["n_items"])
    items = pd.read_parquet(
        paths.items_clean_path,
        columns=["item_idx", "price", "category_l1_id", "category_l2_id", "sale_status"],
    )
    arr_size = max(n_items, int(cand_item.max()) + 1 if n_cands > 0 else 1)
    price_lut = np.full(arr_size, np.nan, dtype=np.float32)
    cat1_lut = np.full(arr_size, -1, dtype=np.int32)
    cat2_lut = np.full(arr_size, -1, dtype=np.int32)
    status_lut = np.zeros(arr_size, dtype=np.int8)

    it_idx = items["item_idx"].to_numpy(dtype=np.int32)
    price_lut[it_idx] = items["price"].to_numpy(dtype=np.float32)
    cat1_lut[it_idx] = items["category_l1_id"].to_numpy(dtype=np.int32)
    cat2_lut[it_idx] = items["category_l2_id"].to_numpy(dtype=np.int32)
    status_lut[it_idx] = items["sale_status"].to_numpy(dtype=np.int8)

    cands["item_price"] = price_lut[cand_item]
    cands["category_l1_id"] = cat1_lut[cand_item]
    cands["category_l2_id"] = cat2_lut[cand_item]
    cands["sale_status"] = status_lut[cand_item]
    del items

    # Order columns cleanly
    keep_cols = ["customer_id", "item_idx"] + FEATURE_COLS
    if "label" in cands.columns:
        keep_cols.append("label")
    cands = cands[keep_cols]

    out_path = paths.stage2_dir / f"{split_name}_features.parquet"
    if save_parquet:
        cands.to_parquet(out_path, index=False, compression=stage2_cfg.parquet_compression)

    elapsed = round(time.time() - t0, 2)
    mem_mb = round(float(cands.memory_usage(deep=True).sum() / (1024 ** 2)), 1)
    stats = {
        "split": split_name,
        "cutoff_date": window.cutoff_date,
        "n_rows": int(len(cands)),
        "n_features": len(FEATURE_COLS),
        "ram_mb": mem_mb,
        "elapsed_sec": elapsed,
        "downsampling": ds_stats,
        "features_path": str(out_path) if save_parquet else None,
    }
    print(
        f"[Features:{split_name}] Done: shape={cands.shape} | RAM={mem_mb:.1f} MB | {elapsed:.1f}s"
    )
    return cands, stats
