"""Phase 2 (Step 2B) — Upgraded Feature Engineering v2 (44 compact features).

Reads candidates from `doan_processed/stage1_v2/` and writes features under
`doan_processed/stage2_v2/` so Baseline v1 (`stage1/` & `stage2/`) stays 100%
untouched.

Five feature groups (strictly computed on `date_key <= cutoff_date`):
  1. Stage 1 v2 Multi-Source Signals (12):
       m2_r_hat, m2_p_ugp, m2_s_tpi, m2_alpha, m2_rank,
       als_score, als_rank, itemcf_score, itemcf_rank,
       pop_rank_30d, loc_pop_rank_30d, num_sources
  2. User x Item Interaction & Repurchase Cycle (5):
       ui_buy_count, ui_days_since_last, ui_in_last_basket,
       ui_avg_interval, ui_recency_over_interval
  3. User x Brand & User x Category Affinity (6):
       ub_buy_count, ub_days_since_last,
       uc2_buy_count, uc2_days_since_last,
       uc3_buy_count, uc3_days_since_last
  4. User Profile, Spending & Cold-Start Demographics (10):
       user_total_baskets, user_total_items, user_recency_days,
       user_avg_price, price_ratio_to_user_avg,
       membership_code, province_code, region_code, gender_code, install_app_code
  5. Item Metadata & Recent Trend (11):
       item_price, category_l1_id, category_l2_id, category_l3_id,
       brand_code, age_group_code, gender_target_code, sale_status,
       item_pop_7d, item_pop_30d, item_trend_7d_vs_30d
"""

from __future__ import annotations

import pickle
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .candidates import _subtract_days_date_key
from .config import PathConfig, SplitConfig, Stage2V2Config
from .features import (
    _date_keys_to_ordinals,
    _lookup_sorted_int64,
    downsample_train_candidates,
)
from .split import get_history

STAGE1_V2_FEATURES: List[str] = [
    "m2_r_hat",
    "m2_p_ugp",
    "m2_s_tpi",
    "m2_alpha",
    "m2_rank",
    "als_score",
    "als_rank",
    "itemcf_score",
    "itemcf_rank",
    "pop_rank_30d",
    "loc_pop_rank_30d",
    "num_sources",
]

UI_V2_FEATURES: List[str] = [
    "ui_buy_count",
    "ui_days_since_last",
    "ui_in_last_basket",
    "ui_avg_interval",
    "ui_recency_over_interval",
]

AFFINITY_V2_FEATURES: List[str] = [
    "ub_buy_count",
    "ub_days_since_last",
    "uc2_buy_count",
    "uc2_days_since_last",
    "uc3_buy_count",
    "uc3_days_since_last",
]

USER_V2_FEATURES: List[str] = [
    "user_total_baskets",
    "user_total_items",
    "user_recency_days",
    "user_avg_price",
    "price_ratio_to_user_avg",
    "membership_code",
    "province_code",
    "region_code",
    "gender_code",
    "install_app_code",
]

ITEM_V2_FEATURES: List[str] = [
    "item_price",
    "category_l1_id",
    "category_l2_id",
    "category_l3_id",
    "brand_code",
    "age_group_code",
    "gender_target_code",
    "sale_status",
    "item_pop_7d",
    "item_pop_30d",
    "item_trend_7d_vs_30d",
]

FEATURE_COLS_V2: List[str] = (
    STAGE1_V2_FEATURES
    + UI_V2_FEATURES
    + AFFINITY_V2_FEATURES
    + USER_V2_FEATURES
    + ITEM_V2_FEATURES
)

CATEGORICAL_FEATURES_V2: List[str] = [
    "membership_code",
    "province_code",
    "region_code",
    "gender_code",
    "install_app_code",
    "category_l1_id",
    "category_l2_id",
    "category_l3_id",
    "brand_code",
    "age_group_code",
    "gender_target_code",
]


def _encode_master_category(series: pd.Series) -> Tuple[np.ndarray, Dict[str, int]]:
    """Deterministically encode a master categorical series to non-negative int16 (-1 for UNKNOWN)."""
    str_vals = series.astype(str)
    cats = sorted(c for c in str_vals.unique() if c != "UNKNOWN")
    mapping = {c: i for i, c in enumerate(cats)}
    codes = str_vals.map(mapping).fillna(-1).to_numpy(dtype=np.int16)
    return codes, mapping


def _compute_pair_affinity(
    hist_cust: np.ndarray,
    hist_attr: np.ndarray,
    hist_day: np.ndarray,
    cand_cust: np.ndarray,
    cand_attr: np.ndarray,
    cutoff_ord: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (buy_count, days_since_last) for (customer_id, attr_id) via sorted int64 keys."""
    n_cands = len(cand_cust)
    out_cnt = np.zeros(n_cands, dtype=np.int16)
    out_days = np.full(n_cands, np.nan, dtype=np.float32)

    valid_h = hist_attr >= 0
    if not valid_h.any():
        return out_cnt, out_days

    hc = hist_cust[valid_h]
    ha = hist_attr[valid_h]
    hd = hist_day[valid_h]

    max_attr = int(max(int(ha.max()), int(cand_attr.max()) if n_cands > 0 else 0))
    stride = np.int64(max_attr + 2)

    df_tmp = pd.DataFrame({"k": hc.astype(np.int64) * stride + ha.astype(np.int64), "d": hd})
    agg = df_tmp.groupby("k", sort=True)["d"].agg(["size", "max"])
    keys_sorted = agg.index.to_numpy(dtype=np.int64)
    cnt_sorted = agg["size"].to_numpy(dtype=np.int32).clip(max=32767).astype(np.int16)
    days_sorted = (cutoff_ord - agg["max"].to_numpy(dtype=np.int32)).astype(np.float32)

    valid_c = cand_attr >= 0
    if valid_c.any():
        q_keys = cand_cust[valid_c].astype(np.int64) * stride + cand_attr[valid_c].astype(np.int64)
        matched, pos = _lookup_sorted_int64(keys_sorted, q_keys)
        valid_idx = np.flatnonzero(valid_c)
        hit_idx = valid_idx[matched]
        out_cnt[hit_idx] = cnt_sorted[pos[matched]]
        out_days[hit_idx] = days_sorted[pos[matched]]

    return out_cnt, out_days


def build_features_v2_for_split(
    split_name: str,
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    cfg: Optional[Stage2V2Config] = None,
    downsample_train: bool = True,
    save_parquet: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build all 44 Phase 2 features for a split's Stage 1 v2 candidates."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    cfg = cfg or Stage2V2Config()
    paths.ensure_dirs()

    t0 = time.time()
    window = split_cfg.get(split_name)
    cand_path = paths.stage1_v2_dir / f"{split_name}_candidates.parquet"
    if not cand_path.exists():
        raise FileNotFoundError(
            f"Stage 1 v2 candidates not found: {cand_path}. Run Step 2A (Stage 1 v2) first."
        )

    print(f"\n[Features v2:{split_name}] Loading Stage 1 v2 candidates from {cand_path.name}...")
    read_cols = ["customer_id", "item_idx"] + STAGE1_V2_FEATURES
    cands = pd.read_parquet(cand_path)
    has_label = "label" in cands.columns
    cands = cands[read_cols + (["label"] if has_label else [])].copy()

    ds_stats: Dict[str, Any] = {
        "downsampled": False,
        "raw_rows": int(len(cands)),
        "kept_rows": int(len(cands)),
    }
    if split_name == "train" and downsample_train and has_label:
        cands, ds_stats = downsample_train_candidates(
            cands, neg_per_pos=cfg.train_neg_per_pos, seed=cfg.seed
        )
        print(
            f"[Features v2:train] Downsampled negatives: {ds_stats['raw_rows']:,} -> "
            f"{ds_stats['kept_rows']:,} rows (pos={ds_stats['pos_rows']:,}, "
            f"ratio={ds_stats['neg_per_pos']}:1)"
        )

    n_cands = len(cands)
    cand_cust = cands["customer_id"].to_numpy(dtype=np.int32)
    cand_item = cands["item_idx"].to_numpy(dtype=np.int32)
    target_users = np.unique(cand_cust)

    # --- 1. Master Item lookup arrays (direct item_idx indexing) ---
    print(f"[Features v2:{split_name}] Building Item metadata & recent popularity trend...")
    with open(paths.id_mappings_path, "rb") as f:
        n_items = int(pickle.load(f)["n_items"])

    items = pd.read_parquet(
        paths.items_clean_path,
        columns=[
            "item_idx",
            "price",
            "category_l1_id",
            "category_l2_id",
            "category_l3_id",
            "brand",
            "age_group",
            "gender_target",
            "sale_status",
        ],
    )
    arr_size = max(n_items, int(cand_item.max()) + 1 if n_cands > 0 else 1)
    price_lut = np.full(arr_size, np.nan, dtype=np.float32)
    cat1_lut = np.full(arr_size, -1, dtype=np.int32)
    cat2_lut = np.full(arr_size, -1, dtype=np.int32)
    cat3_lut = np.full(arr_size, -1, dtype=np.int32)
    brand_lut = np.full(arr_size, -1, dtype=np.int16)
    age_lut = np.full(arr_size, -1, dtype=np.int16)
    gtarget_lut = np.full(arr_size, -1, dtype=np.int16)
    status_lut = np.zeros(arr_size, dtype=np.int8)

    it_idx = items["item_idx"].to_numpy(dtype=np.int32)
    price_lut[it_idx] = items["price"].to_numpy(dtype=np.float32)
    cat1_lut[it_idx] = items["category_l1_id"].to_numpy(dtype=np.int32)
    cat2_lut[it_idx] = items["category_l2_id"].to_numpy(dtype=np.int32)
    cat3_lut[it_idx] = items["category_l3_id"].to_numpy(dtype=np.int32)
    brand_codes, _ = _encode_master_category(items["brand"])
    age_codes, _ = _encode_master_category(items["age_group"])
    gtarget_codes, _ = _encode_master_category(items["gender_target"])
    brand_lut[it_idx] = brand_codes
    age_lut[it_idx] = age_codes
    gtarget_lut[it_idx] = gtarget_codes
    status_lut[it_idx] = items["sale_status"].to_numpy(dtype=np.int8)
    del items

    cand_price = price_lut[cand_item]
    cand_cat2 = cat2_lut[cand_item]
    cand_cat3 = cat3_lut[cand_item]
    cand_brand = brand_lut[cand_item]

    cands["item_price"] = cand_price
    cands["category_l1_id"] = cat1_lut[cand_item]
    cands["category_l2_id"] = cand_cat2
    cands["category_l3_id"] = cand_cat3
    cands["brand_code"] = cand_brand
    cands["age_group_code"] = age_lut[cand_item]
    cands["gender_target_code"] = gtarget_lut[cand_item]
    cands["sale_status"] = status_lut[cand_item]

    # --- 2. Historical purchases <= cutoff_date (item trends + user + UI + brand/cat affinity) ---
    purchases = pd.read_parquet(
        paths.purchases_clean_path, columns=["customer_id", "item_idx", "date_key", "price"]
    )
    hist = get_history(purchases, split_name, split_cfg)
    del purchases
    if not hist.empty:
        assert int(hist["date_key"].max()) <= window.cutoff_date, (
            f"LEAKAGE in features_v2: max(date_key)={hist['date_key'].max()} > {window.cutoff_date}"
        )

    # Item 7d & 30d popularity + trend (computed on ALL users in history)
    pop7_lut = np.zeros(arr_size, dtype=np.int32)
    pop30_lut = np.zeros(arr_size, dtype=np.int32)
    if not hist.empty:
        d30_start = _subtract_days_date_key(window.cutoff_date, 29)
        d7_start = _subtract_days_date_key(window.cutoff_date, 6)
        h30 = hist.loc[hist["date_key"] >= d30_start, ["item_idx", "date_key"]]
        if not h30.empty:
            vc30 = h30["item_idx"].value_counts()
            pop30_lut[vc30.index.to_numpy(dtype=np.int32)] = vc30.to_numpy(dtype=np.int32)
            h7 = h30.loc[h30["date_key"] >= d7_start, "item_idx"]
            if not h7.empty:
                vc7 = h7.value_counts()
                pop7_lut[vc7.index.to_numpy(dtype=np.int32)] = vc7.to_numpy(dtype=np.int32)
        del h30

    p7 = pop7_lut[cand_item]
    p30 = pop30_lut[cand_item]
    cands["item_pop_7d"] = p7
    cands["item_pop_30d"] = p30
    cands["item_trend_7d_vs_30d"] = (p7.astype(np.float32) / (p30.astype(np.float32) / 4.2857 + 1.0)).astype(
        np.float32
    )

    # Filter history to target customers for User / UI / Brand / Category features
    print(f"[Features v2:{split_name}] Computing User, UI cycle, Brand & Category affinity...")
    hist = hist.loc[hist["customer_id"].isin(target_users)].copy()
    cutoff_ord = datetime.strptime(str(int(window.cutoff_date)), "%Y%m%d").toordinal()

    u_baskets = np.zeros(n_cands, dtype=np.int16)
    u_items = np.zeros(n_cands, dtype=np.int32)
    u_recency = np.full(n_cands, np.nan, dtype=np.float32)
    u_avg_price = np.full(n_cands, np.nan, dtype=np.float32)

    ui_count = np.zeros(n_cands, dtype=np.int16)
    ui_days = np.full(n_cands, np.nan, dtype=np.float32)
    ui_last = np.zeros(n_cands, dtype=np.int8)
    ui_interval = np.full(n_cands, np.nan, dtype=np.float32)
    ui_rec_over_int = np.full(n_cands, np.nan, dtype=np.float32)

    ub_cnt = np.zeros(n_cands, dtype=np.int16)
    ub_days = np.full(n_cands, np.nan, dtype=np.float32)
    uc2_cnt = np.zeros(n_cands, dtype=np.int16)
    uc2_days = np.full(n_cands, np.nan, dtype=np.float32)
    uc3_cnt = np.zeros(n_cands, dtype=np.int16)
    uc3_days = np.full(n_cands, np.nan, dtype=np.float32)

    if not hist.empty:
        hist_days = _date_keys_to_ordinals(hist["date_key"].to_numpy(dtype=np.int32))
        hist["day_ord"] = hist_days

        # User-level history stats (including user_avg_price)
        user_agg = (
            hist.groupby("customer_id", sort=True)
            .agg(
                user_total_baskets=("date_key", "nunique"),
                user_total_items=("item_idx", "size"),
                user_last_day=("day_ord", "max"),
                user_avg_price=("price", "mean"),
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
        u_avg_price[u_matched] = user_agg["user_avg_price"].to_numpy(dtype=np.float32)[u_pos[u_matched]]

        # User x Item interaction & repurchase cycle
        ui_agg = (
            hist.groupby(["customer_id", "item_idx"], sort=False)
            .agg(
                ui_buy_count=("day_ord", "size"),
                ui_first_day=("day_ord", "min"),
                ui_last_day=("day_ord", "max"),
            )
            .reset_index()
        )
        u_last_pos = np.searchsorted(u_keys, ui_agg["customer_id"].to_numpy(dtype=np.int64))
        ui_user_last = user_agg["user_last_day"].to_numpy(dtype=np.int32)[u_last_pos]
        ui_in_last_arr = (ui_agg["ui_last_day"].to_numpy(dtype=np.int32) == ui_user_last).astype(np.int8)

        cnt_raw = ui_agg["ui_buy_count"].to_numpy(dtype=np.int32)
        span = (
            ui_agg["ui_last_day"].to_numpy(dtype=np.int32)
            - ui_agg["ui_first_day"].to_numpy(dtype=np.int32)
        ).astype(np.float32)
        avg_int_raw = np.full(len(ui_agg), np.nan, dtype=np.float32)
        multi_buy = cnt_raw >= 2
        avg_int_raw[multi_buy] = span[multi_buy] / (cnt_raw[multi_buy] - 1).astype(np.float32)

        stride = np.int64(max(int(cand_item.max()), int(ui_agg["item_idx"].max())) + 2)
        ui_keys = (
            ui_agg["customer_id"].to_numpy(dtype=np.int64) * stride
            + ui_agg["item_idx"].to_numpy(dtype=np.int64)
        )
        order = np.argsort(ui_keys)
        ui_keys_sorted = ui_keys[order]
        ui_cnt_s = cnt_raw[order].clip(max=32767).astype(np.int16)
        ui_days_s = (cutoff_ord - ui_agg["ui_last_day"].to_numpy(dtype=np.int32)[order]).astype(np.float32)
        ui_last_s = ui_in_last_arr[order]
        ui_int_s = avg_int_raw[order]

        cand_ui_keys = cand_cust.astype(np.int64) * stride + cand_item.astype(np.int64)
        ui_matched, ui_pos = _lookup_sorted_int64(ui_keys_sorted, cand_ui_keys)
        ui_count[ui_matched] = ui_cnt_s[ui_pos[ui_matched]]
        ui_days[ui_matched] = ui_days_s[ui_pos[ui_matched]]
        ui_last[ui_matched] = ui_last_s[ui_pos[ui_matched]]
        ui_interval[ui_matched] = ui_int_s[ui_pos[ui_matched]]

        valid_ratio = np.isfinite(ui_interval) & (ui_interval > 0.0)
        ui_rec_over_int[valid_ratio] = (ui_days[valid_ratio] / ui_interval[valid_ratio]).astype(np.float32)

        # User x Brand, User x Cat2, User x Cat3 affinity
        h_cust = hist["customer_id"].to_numpy(dtype=np.int32)
        h_item = hist["item_idx"].to_numpy(dtype=np.int32)
        ub_cnt, ub_days = _compute_pair_affinity(
            h_cust, brand_lut[h_item], hist_days, cand_cust, cand_brand, cutoff_ord
        )
        uc2_cnt, uc2_days = _compute_pair_affinity(
            h_cust, cat2_lut[h_item], hist_days, cand_cust, cand_cat2, cutoff_ord
        )
        uc3_cnt, uc3_days = _compute_pair_affinity(
            h_cust, cat3_lut[h_item], hist_days, cand_cust, cand_cat3, cutoff_ord
        )
        del hist, user_agg, ui_agg, ui_keys, ui_keys_sorted, cand_ui_keys

    cands["ui_buy_count"] = ui_count
    cands["ui_days_since_last"] = ui_days
    cands["ui_in_last_basket"] = ui_last
    cands["ui_avg_interval"] = ui_interval
    cands["ui_recency_over_interval"] = ui_rec_over_int

    cands["ub_buy_count"] = ub_cnt
    cands["ub_days_since_last"] = ub_days
    cands["uc2_buy_count"] = uc2_cnt
    cands["uc2_days_since_last"] = uc2_days
    cands["uc3_buy_count"] = uc3_cnt
    cands["uc3_days_since_last"] = uc3_days

    cands["user_total_baskets"] = u_baskets
    cands["user_total_items"] = u_items
    cands["user_recency_days"] = u_recency
    cands["user_avg_price"] = u_avg_price
    cands["price_ratio_to_user_avg"] = np.where(
        np.isfinite(u_avg_price) & (u_avg_price > 0.0),
        cand_price / np.where(u_avg_price > 0.0, u_avg_price, 1.0),
        np.nan,
    ).astype(np.float32)

    # --- 3. User master demographics (0% missing in Con Cung — crucial for Cold-start!) ---
    print(f"[Features v2:{split_name}] Attaching User demographics (province/region/gender/app)...")
    users = pd.read_parquet(
        paths.users_clean_path,
        columns=["customer_id", "membership", "province", "region", "gender", "install_app"],
    )
    # Encode on FULL master table first so codes are 100% consistent across train/val/test
    user_code_cols: Dict[str, np.ndarray] = {}
    for col in ("membership", "province", "region", "gender", "install_app"):
        codes, _ = _encode_master_category(users[col])
        user_code_cols[f"{col}_code"] = codes

    u_all_ids = users["customer_id"].to_numpy(dtype=np.int64)
    u_order = np.argsort(u_all_ids)
    u_sorted_ids = u_all_ids[u_order]
    um_matched, um_pos = _lookup_sorted_int64(u_sorted_ids, cand_cust.astype(np.int64))

    for col_name, full_codes in user_code_cols.items():
        sorted_codes = full_codes[u_order]
        arr = np.full(n_cands, -1, dtype=np.int16)
        arr[um_matched] = sorted_codes[um_pos[um_matched]]
        cands[col_name] = arr
    del users, user_code_cols

    keep_cols = ["customer_id", "item_idx"] + FEATURE_COLS_V2
    if has_label:
        keep_cols.append("label")
    cands = cands[keep_cols]

    out_path = paths.stage2_v2_dir / f"{split_name}_features.parquet"
    if save_parquet:
        cands.to_parquet(out_path, index=False, compression=cfg.parquet_compression)

    elapsed = round(time.time() - t0, 2)
    mem_mb = round(float(cands.memory_usage(deep=True).sum() / (1024 ** 2)), 1)
    stats = {
        "split": split_name,
        "cutoff_date": window.cutoff_date,
        "n_rows": int(len(cands)),
        "n_features": len(FEATURE_COLS_V2),
        "ram_mb": mem_mb,
        "elapsed_sec": elapsed,
        "downsampling": ds_stats,
        "features_path": str(out_path) if save_parquet else None,
    }
    print(f"[Features v2:{split_name}] Done: shape={cands.shape} | RAM={mem_mb:.1f} MB | {elapsed:.1f}s")
    return cands, stats
