"""Step 2: Leakage-free Temporal Split (Train / Validation / Test).

Instead of duplicating the full purchases table three times on disk, this module:
  - Slices history on demand via `get_history(...)` using inclusive date_key bounds.
  - Materializes lightweight target label Parquet files (`train_labels.parquet`,
    `val_labels.parquet`, `test_labels.parquet`) under `doan_processed/splits/`.
  - Enforces strict anti-leakage assertions and records cold-start, repeat-purchase,
    and unseen-item statistics in `split_report.json`.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PathConfig, SplitConfig, SplitWindow
from .data_cleaning import build_baskets


def get_history(
    purchases: pd.DataFrame, split_name: str, split_cfg: Optional[SplitConfig] = None
) -> pd.DataFrame:
    """Return purchase rows strictly inside the history window of a split."""
    split_cfg = split_cfg or SplitConfig()
    window = split_cfg.get(split_name)
    mask = (purchases["date_key"] >= window.hist_start) & (
        purchases["date_key"] <= window.hist_end
    )
    return purchases.loc[mask].copy()


def get_baskets_for_split(
    purchases: pd.DataFrame, split_name: str, split_cfg: Optional[SplitConfig] = None
) -> pd.DataFrame:
    """Return ordered daily baskets strictly inside a split's history window."""
    hist = get_history(purchases, split_name, split_cfg)
    return build_baskets(hist)


def _build_internal_labels(
    purchases: pd.DataFrame, window: SplitWindow, idx2item: Dict[int, str]
) -> pd.DataFrame:
    """Build per-customer unique target items for an internal label month."""
    if window.label_start is None or window.label_end is None:
        raise ValueError(f"Window '{window.name}' requires label_start and label_end.")

    mask = (purchases["date_key"] >= window.label_start) & (
        purchases["date_key"] <= window.label_end
    )
    target = purchases.loc[mask, ["customer_id", "item_idx"]].drop_duplicates()

    if target.empty:
        return pd.DataFrame(columns=["customer_id", "item_idx", "item_id", "n_items"])

    grouped = (
        target.groupby("customer_id", sort=False)["item_idx"]
        .apply(lambda s: sorted(set(int(x) for x in s)))
        .reset_index()
    )
    grouped["customer_id"] = grouped["customer_id"].astype(np.int32)
    grouped["item_id"] = grouped["item_idx"].apply(lambda lst: [idx2item[i] for i in lst])
    grouped["n_items"] = grouped["item_idx"].str.len().astype(np.int16)
    return grouped


def _build_external_test_labels(
    groundtruth_path: Path, item2idx: Dict[str, int]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load `final_groundtruth.pkl` and map item_id -> item_idx (-1 if unseen)."""
    if not Path(groundtruth_path).exists():
        raise FileNotFoundError(f"Groundtruth file not found: {groundtruth_path}")

    gt = pd.read_pickle(groundtruth_path).copy()
    gt["customer_id"] = gt["customer_id"].astype(np.int32)

    def _clean_list(raw_list: Any) -> list[str]:
        seen = set()
        out = []
        for x in raw_list:
            s = str(x).strip()
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    gt["item_id"] = gt["item_id"].apply(_clean_list)
    gt["item_idx"] = gt["item_id"].apply(lambda lst: [item2idx.get(s, -1) for s in lst])
    gt["n_items"] = gt["item_id"].str.len().astype(np.int16)

    total_pairs = int(gt["n_items"].sum())
    unseen_pairs = int(sum(1 for lst in gt["item_idx"] for idx in lst if idx == -1))
    extra = {
        "external_gt_total_pairs": total_pairs,
        "external_gt_unseen_item_pairs": unseen_pairs,
        "external_gt_unseen_item_rate": round(unseen_pairs / max(total_pairs, 1), 4),
    }
    return gt[["customer_id", "item_idx", "item_id", "n_items"]], extra


def _compute_window_stats(
    hist: pd.DataFrame, labels: pd.DataFrame, window: SplitWindow
) -> Dict[str, Any]:
    """Compute anti-leakage checks, cold-start rate, and repeat-purchase rate."""
    if not hist.empty and not window.use_external_groundtruth and window.label_start is not None:
        max_hist_date = int(hist["date_key"].max())
        assert max_hist_date < window.label_start, (
            f"DATA LEAKAGE in '{window.name}': max(hist.date_key)={max_hist_date} "
            f">= label_start={window.label_start}"
        )

    hist_users = set(hist["customer_id"].unique().tolist())
    n_target_users = int(len(labels))
    if n_target_users == 0:
        return {
            "hist_start": window.hist_start,
            "hist_end": window.hist_end,
            "label_start": window.label_start,
            "label_end": window.label_end,
            "hist_rows": int(len(hist)),
            "hist_unique_users": len(hist_users),
            "target_users": 0,
            "warning": "No target rows found in this date range.",
        }

    target_users = set(labels["customer_id"].tolist())
    warm_users = len(target_users & hist_users)
    cold_start_rate = 1.0 - warm_users / max(n_target_users, 1)

    # Repeat-purchase rate: share of target (customer_id, item_idx) seen in history
    hist_pairs = hist[["customer_id", "item_idx"]].drop_duplicates()
    target_exploded = labels[["customer_id", "item_idx"]].explode("item_idx")
    target_exploded["item_idx"] = target_exploded["item_idx"].astype(np.int32)

    stride = int(max(int(hist["item_idx"].max()) if not hist.empty else 0, int(target_exploded["item_idx"].max())) + 2)
    hist_keys = (
        hist_pairs["customer_id"].to_numpy(dtype=np.int64) * stride
        + hist_pairs["item_idx"].to_numpy(dtype=np.int64)
    )
    target_idx_arr = target_exploded["item_idx"].to_numpy(dtype=np.int64)
    target_keys = (
        target_exploded["customer_id"].to_numpy(dtype=np.int64) * stride + target_idx_arr
    )
    valid_mask = target_idx_arr >= 0
    repeat_mask = np.zeros(len(target_keys), dtype=bool)
    repeat_mask[valid_mask] = np.isin(target_keys[valid_mask], hist_keys)

    n_target_pairs = len(target_keys)
    n_repeat_pairs = int(repeat_mask.sum())

    # Unseen-item rate (target item_idx never sold in history)
    hist_items = set(hist["item_idx"].unique().tolist())
    unseen_item_pairs = int(
        sum(1 for idx in target_idx_arr if idx < 0 or int(idx) not in hist_items)
    )

    n_hist_baskets = int(hist[["customer_id", "date_key"]].drop_duplicates().shape[0])

    target_period = (
        "202502 (final_groundtruth.pkl)"
        if window.use_external_groundtruth
        else f"{window.label_start} -> {window.label_end}"
    )

    return {
        "input_period": f"{window.hist_start} -> {window.hist_end}",
        "target_period": target_period,
        "hist_start": window.hist_start,
        "hist_end": window.hist_end,
        "cutoff_date": window.cutoff_date,
        "label_start": window.label_start,
        "label_end": window.label_end,
        "hist_rows": int(len(hist)),
        "hist_unique_users": len(hist_users),
        "hist_unique_items": len(hist_items),
        "hist_baskets": n_hist_baskets,
        "target_users": n_target_users,
        "target_warm_users": warm_users,
        "target_cold_start_users": n_target_users - warm_users,
        "cold_start_user_rate": round(cold_start_rate, 4),
        "target_total_pairs": int(n_target_pairs),
        "target_avg_items_per_user": round(n_target_pairs / max(n_target_users, 1), 3),
        "repeat_purchase_pairs": n_repeat_pairs,
        "repeat_purchase_rate": round(n_repeat_pairs / max(n_target_pairs, 1), 4),
        "unseen_item_pairs_vs_hist": unseen_item_pairs,
        "unseen_item_rate_vs_hist": round(unseen_item_pairs / max(n_target_pairs, 1), 4),
    }


def run_split(
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
) -> Dict[str, Any]:
    """Generate and save Train/Val/Test target label tables + split report."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    paths.ensure_dirs()

    print("Loading cleaned purchases and id_mappings...")
    purchases = pd.read_parquet(
        paths.purchases_clean_path, columns=["customer_id", "item_idx", "date_key"]
    )
    with open(paths.id_mappings_path, "rb") as f:
        id_mappings = pickle.load(f)

    item2idx = id_mappings["item2idx"]
    idx2item = id_mappings["idx2item"]

    report: Dict[str, Any] = {}
    for window in split_cfg.all_windows():
        target_desc = (
            "02/2025 (final_groundtruth.pkl)"
            if window.use_external_groundtruth
            else f"{window.label_start}..{window.label_end}"
        )
        print(
            f"Building split '{window.name}': "
            f"Input [{window.hist_start}..{window.hist_end}] -> Target [{target_desc}]"
        )
        hist = get_history(purchases, window.name, split_cfg)

        extra: Dict[str, Any] = {}
        if window.use_external_groundtruth:
            labels, extra = _build_external_test_labels(paths.groundtruth_path, item2idx)
        else:
            labels = _build_internal_labels(purchases, window, idx2item)

        out_path = paths.splits_dir / f"{window.name}_labels.parquet"
        labels.to_parquet(out_path, index=False, compression=split_cfg.parquet_compression)

        stats = _compute_window_stats(hist, labels, window)
        stats.update(extra)
        stats["labels_path"] = str(out_path)
        report[window.name] = stats

    with open(paths.split_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== STEP 2 TEMPORAL SPLIT SUMMARY ===")
    summary_df = pd.DataFrame(report).T
    display_cols = [
        c
        for c in (
            "input_period",
            "target_period",
            "hist_rows",
            "target_users",
            "cold_start_user_rate",
            "repeat_purchase_rate",
            "target_avg_items_per_user",
        )
        if c in summary_df.columns
    ]
    print(summary_df[display_cols].to_string())
    print(f"\nSaved split labels & report to: {paths.splits_dir}")
    return report
