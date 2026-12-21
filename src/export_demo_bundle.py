"""Export a lightweight, self-contained SQLite Demo Bundle for weak laptops.

Runs once on Google Colab (reads real outputs from `doan_processed/`), selects
a diverse stratified sample of real TEST users (Warm repeat hits, Warm new-item
discovery hits, Cold-start hits, plus general users), and packages:
  - User profiles & demographics
  - Top-10 precomputed Final Two-Stage v2 recommendations + item metadata +
    Vietnamese explainability reason tags + M² / No-M² rank comparisons
  - Up to 10 most recent historical purchases per user (<= 20250131)
  - Actual Feb 2025 ground truth items (for optional live Hit verification)
  - Full `final_test_report.json` (9-method Ablation Study & Feature Importance)

Resulting single file `doan_processed/demo_bundle/concung_demo.db` (~10-25 MB)
lets `demo/app.py` run purely via indexed SQLite search (< 10ms, zero AI/GPU
load on the laptop).
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .config import PathConfig


def _build_reason_tags(row: Dict[str, Any], is_cold: bool) -> str:
    """Generate clear Vietnamese explainability tags from precomputed features."""
    tags: List[str] = []
    ui_cnt = int(row.get("ui_buy_count", 0) or 0)
    days_last = row.get("ui_days_since_last")
    rec_over = row.get("ui_recency_over_interval")
    n_src = int(row.get("num_sources", 1) or 1)
    m2_r = int(row.get("m2_rank", -1) if row.get("m2_rank") is not None else -1)
    als_r = int(row.get("als_rank", -1) if row.get("als_rank") is not None else -1)
    icf_r = int(row.get("itemcf_rank", -1) if row.get("itemcf_rank") is not None else -1)
    loc_r = int(row.get("loc_pop_rank_30d", -1) if row.get("loc_pop_rank_30d") is not None else -1)
    pop_r = int(row.get("pop_rank_30d", -1) if row.get("pop_rank_30d") is not None else -1)

    if is_cold:
        if loc_r >= 0:
            tags.append(f"📍 Bán chạy tại khu vực (#{loc_r + 1})")
        if pop_r >= 0:
            tags.append(f"🔥 Top phổ biến toàn quốc (#{pop_r + 1})")
        if not tags:
            tags.append("👤 Gợi ý theo hồ sơ khu vực & nhân khẩu học")
        return " | ".join(tags[:3])

    if ui_cnt > 0:
        if rec_over is not None and not np.isnan(rec_over) and rec_over >= 0.85:
            tags.append(f"🔁 Sắp đến chu kỳ mua lại (đã mua {ui_cnt} lần)")
        elif days_last is not None and not np.isnan(days_last) and days_last <= 35:
            tags.append(f"🛒 Khách vừa mua gần đây ({int(days_last)} ngày trước)")
        else:
            tags.append(f"🔁 Sản phẩm quen thuộc (đã mua {ui_cnt} lần)")
    else:
        tags.append("✨ Món mới chưa từng mua (Khám phá)")

    if n_src >= 3:
        tags.append(f"⭐ Đồng thuận {n_src}/4 nguồn")
    else:
        src_names = []
        if m2_r >= 0:
            src_names.append(f"M² #{m2_r + 1}")
        if als_r >= 0:
            src_names.append(f"ALS #{als_r + 1}")
        if icf_r >= 0:
            src_names.append(f"Item-CF #{icf_r + 1}")
        if src_names:
            tags.append("🎯 Nguồn: " + " + ".join(src_names[:2]))

    if pop_r >= 0 and pop_r < 20 and len(tags) < 3:
        tags.append("🔥 Đang bán chạy 30 ngày")

    return " | ".join(tags[:3])


def export_demo_bundle(
    paths: Optional[PathConfig] = None,
    output_db_path: Optional[Path] = None,
    n_warm_hits: int = 1200,
    n_new_item_hits: int = 1200,
    n_cold_hits: int = 1000,
    n_general: int = 1600,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build lightweight SQLite `concung_demo.db` from saved Final Test outputs."""
    paths = paths or PathConfig()
    out_dir = paths.processed_dir / "demo_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_db_path or (out_dir / "concung_demo.db")

    t0 = time.time()
    print("\n================ EXPORTING LIGHTWEIGHT DEMO BUNDLE (SQLite) ================")

    top12_path = paths.final_test_dir / "test_top12_final.parquet"
    report_path = paths.final_test_dir / "final_test_report.json"
    labels_path = paths.splits_dir / "test_labels.parquet"
    sample_path = paths.final_test_dir / "test_rerank_sample.parquet"
    test_feat_path = paths.stage2_v2_dir / "test_features.parquet"

    for req in (top12_path, report_path, labels_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing required artifact: {req}. Run Notebook 06 (Final Test) first."
            )

    print("[1/6] Loading Final Test Top-12 predictions & Ground Truth labels...")
    top12 = pd.read_parquet(top12_path)
    # Keep Top-10 per user
    if "rank" not in top12.columns:
        top12["rank"] = top12.groupby("customer_id").cumcount() + 1
    top10 = top12[top12["rank"] <= 10].copy()
    del top12

    test_labels = pd.read_parquet(labels_path)
    gt_map: Dict[int, Set[int]] = {
        int(cid): set(int(x) for x in items)
        for cid, items in zip(test_labels["customer_id"], test_labels["item_idx"])
    }

    alpha_path = paths.stage1_v2_dir / "test_user_alpha.parquet"
    warm_set: Set[int] = set()
    if alpha_path.exists():
        warm_set = set(pd.read_parquet(alpha_path)["customer_id"].astype(int).tolist())

    # Mark hits in top10
    top10["is_hit"] = [
        1 if int(it) in gt_map.get(int(cid), set()) else 0
        for cid, it in zip(top10["customer_id"], top10["item_idx"])
    ]
    user_hit_counts = top10.groupby("customer_id")["is_hit"].sum()

    # Load showcase users from test_rerank_sample.parquet (already have no_m2_rank!)
    showcase_users: List[int] = []
    no_m2_lookup: Dict[tuple, int] = {}
    if sample_path.exists():
        sdf = pd.read_parquet(sample_path)
        showcase_users = sdf["customer_id"].drop_duplicates().astype(int).tolist()
        if "no_m2_rank" in sdf.columns:
            no_m2_lookup = {
                (int(c), int(i)): int(r)
                for c, i, r in zip(sdf["customer_id"], sdf["item_idx"], sdf["no_m2_rank"])
            }

    print("[2/6] Selecting stratified real TEST users (Warm / New-Item / Cold / General)...")
    rng = np.random.default_rng(seed)
    all_cids = user_hit_counts.index.to_numpy(dtype=np.int32)
    is_warm_arr = np.array([int(c) in warm_set for c in all_cids], dtype=bool)
    hits_arr = user_hit_counts.to_numpy(dtype=np.int32)

    selected: Dict[int, str] = {}
    for cid in showcase_users:
        if cid in gt_map:
            selected[cid] = "showcase"

    def _pick(pool: np.ndarray, k: int, tag: str) -> None:
        avail = [int(c) for c in pool if int(c) not in selected]
        if not avail or k <= 0:
            return
        take = min(k, len(avail))
        chosen = rng.choice(avail, size=take, replace=False)
        for c in chosen:
            selected[int(c)] = tag

    # Warm users with >= 2 hits in Top-10
    _pick(all_cids[is_warm_arr & (hits_arr >= 2)], n_warm_hits, "warm_hit")
    # Cold users with >= 1 hit in Top-10 (plus some 0-hit cold users if needed)
    _pick(all_cids[(~is_warm_arr) & (hits_arr >= 1)], n_cold_hits, "cold_hit")
    # Warm users with 1 hit (great candidates for new-item discovery)
    _pick(all_cids[is_warm_arr & (hits_arr >= 1)], n_new_item_hits, "warm_discovery")
    # General random users across the full test set
    _pick(all_cids, n_general, "general")

    sel_set = set(selected.keys())
    print(f"  Selected {len(sel_set):,} real TEST users for demo lookup database.")

    top10_sel = top10[top10["customer_id"].isin(sel_set)].copy()
    del top10

    # Attach rich explainability features from test_features.parquet (only for selected users)
    feat_cols_wanted = [
        "customer_id",
        "item_idx",
        "m2_rank",
        "als_rank",
        "itemcf_rank",
        "pop_rank_30d",
        "loc_pop_rank_30d",
        "num_sources",
        "ui_buy_count",
        "ui_days_since_last",
        "ui_avg_interval",
        "ui_recency_over_interval",
    ]
    if test_feat_path.exists():
        print("[3/6] Attaching Stage 1 & Cycle explainability features for selected users...")
        tf = pd.read_parquet(
            test_feat_path,
            columns=feat_cols_wanted,
            filters=[("customer_id", "in", list(sel_set))],
        )
        top10_sel = top10_sel.merge(tf, on=["customer_id", "item_idx"], how="left")
        del tf
    else:
        for col in feat_cols_wanted[2:]:
            top10_sel[col] = np.nan

    # Refine showcase tag: flag warm users who hit at least 1 brand-new item (ui_buy_count == 0)
    if "ui_buy_count" in top10_sel.columns:
        new_hit_mask = (top10_sel["is_hit"] == 1) & (top10_sel["ui_buy_count"].fillna(0) == 0)
        new_hit_counts = top10_sel[new_hit_mask].groupby("customer_id").size().to_dict()
        for cid, cnt in new_hit_counts.items():
            cid_int = int(cid)
            if cid_int in warm_set and cnt >= 1 and selected.get(cid_int) != "showcase":
                selected[cid_int] = "new_item_hit"
    else:
        new_hit_counts = {}

    print("[4/6] Loading Items, Users, and recent Purchase History for selected users...")
    items_df = pd.read_parquet(paths.items_clean_path)
    items_meta = items_df.set_index("item_idx")[
        [
            "item_id",
            "price",
            "category_l1_id",
            "category_l2_id",
            "category_l3_id",
            "brand",
            "age_group",
            "gender_target",
            "sale_status",
        ]
    ]
    for col in ("brand", "age_group", "gender_target"):
        items_meta[col] = items_meta[col].astype(str)

    # Filter purchases <= 20250131 only for selected users
    purchases = pd.read_parquet(
        paths.purchases_clean_path,
        columns=["customer_id", "item_idx", "date_key", "quantity", "price"],
        filters=[("customer_id", "in", list(sel_set))],
    )
    purchases = purchases[purchases["date_key"] <= 20250131]

    # User history stats & top-10 most recent unique items per user
    hist_baskets = purchases.groupby("customer_id")["date_key"].nunique().to_dict()
    hist_items_total = purchases.groupby("customer_id").size().to_dict()

    hist_agg = (
        purchases.groupby(["customer_id", "item_idx"], as_index=False)
        .agg(
            last_date_key=("date_key", "max"),
            buy_count=("date_key", "size"),
            total_qty=("quantity", "sum"),
        )
        .sort_values(["customer_id", "last_date_key", "buy_count"], ascending=[True, False, False])
    )
    hist_recent = hist_agg.groupby("customer_id").head(10).copy()
    hist_recent["recency_order"] = hist_recent.groupby("customer_id").cumcount() + 1
    hist_recent = hist_recent.join(
        items_meta[["item_id", "price", "brand", "category_l2_id", "age_group"]],
        on="item_idx",
    )
    del purchases, hist_agg

    # User demographics
    users_clean = pd.read_parquet(
        paths.users_clean_path,
        filters=[("customer_id", "in", list(sel_set))],
    )
    for col in ("gender", "province", "region", "membership", "install_app"):
        users_clean[col] = users_clean[col].astype(str)
    users_meta = users_clean.set_index("customer_id")

    print("[5/6] Formatting tables & generating Vietnamese explainability reason tags...")
    # Build users table
    user_rows = []
    for cid in sorted(sel_set):
        is_warm = cid in warm_set
        u = users_meta.loc[cid] if cid in users_meta.index else None
        user_rows.append(
            {
                "customer_id": int(cid),
                "segment": "WARM" if is_warm else "COLD",
                "showcase_tag": selected[cid],
                "gender": str(u["gender"]) if u is not None else "UNKNOWN",
                "province": str(u["province"]) if u is not None else "UNKNOWN",
                "region": str(u["region"]) if u is not None else "UNKNOWN",
                "membership": str(u["membership"]) if u is not None else "UNKNOWN",
                "install_app": str(u["install_app"]) if u is not None else "UNKNOWN",
                "location": int(u["location"]) if u is not None else -1,
                "n_hist_baskets": int(hist_baskets.get(cid, 0)),
                "n_hist_items": int(hist_items_total.get(cid, 0)),
                "n_gt_items": int(len(gt_map.get(cid, set()))),
                "n_hits_top10": int(user_hit_counts.get(cid, 0)),
                "n_new_item_hits_top10": int(new_hit_counts.get(cid, 0)),
            }
        )
    users_out_df = pd.DataFrame(user_rows)

    # Build recommendations table
    top10_sel = top10_sel.join(items_meta, on="item_idx")
    score_col = "score" if "score" in top10_sel.columns else top10_sel.columns[2]
    top10_sel["no_m2_rank"] = [
        no_m2_lookup.get((int(c), int(i)), -1)
        for c, i in zip(top10_sel["customer_id"], top10_sel["item_idx"])
    ]
    recs_records = top10_sel.to_dict(orient="records")
    for rec in recs_records:
        is_cold = int(rec["customer_id"]) not in warm_set
        rec["reason_tags"] = _build_reason_tags(rec, is_cold=is_cold)
        rec["score"] = float(rec.get(score_col, 0.0))

    rec_cols = [
        "customer_id",
        "rank",
        "item_idx",
        "item_id",
        "score",
        "price",
        "category_l1_id",
        "category_l2_id",
        "category_l3_id",
        "brand",
        "age_group",
        "gender_target",
        "sale_status",
        "m2_rank",
        "als_rank",
        "itemcf_rank",
        "pop_rank_30d",
        "loc_pop_rank_30d",
        "num_sources",
        "ui_buy_count",
        "ui_days_since_last",
        "ui_avg_interval",
        "ui_recency_over_interval",
        "no_m2_rank",
        "is_hit",
        "reason_tags",
    ]
    recs_out_df = pd.DataFrame(recs_records)[rec_cols]

    # Build ground_truth table for selected users
    top10_pair_set = set(zip(recs_out_df["customer_id"].astype(int), recs_out_df["item_idx"].astype(int)))
    gt_rows = []
    for cid in sorted(sel_set):
        for it in sorted(gt_map.get(cid, set())):
            gt_rows.append(
                {
                    "customer_id": int(cid),
                    "item_idx": int(it),
                    "in_top10": 1 if (cid, it) in top10_pair_set else 0,
                }
            )
    gt_out_df = pd.DataFrame(gt_rows)
    if len(gt_out_df) > 0:
        gt_out_df = gt_out_df.join(
            items_meta[["item_id", "price", "brand", "category_l2_id"]],
            on="item_idx",
        )

    # Write SQLite database with indexes for < 5ms search
    print(f"[6/6] Writing indexed SQLite database to {db_path}...")
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        users_out_df.to_sql("users", conn, index=False, if_exists="replace")
        recs_out_df.to_sql("recommendations", conn, index=False, if_exists="replace")
        hist_recent.to_sql("user_history", conn, index=False, if_exists="replace")
        gt_out_df.to_sql("ground_truth", conn, index=False, if_exists="replace")

        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_users_cid ON users(customer_id)")
        cur.execute("CREATE INDEX idx_users_seg ON users(segment, showcase_tag)")
        cur.execute("CREATE INDEX idx_recs_cid ON recommendations(customer_id, rank)")
        cur.execute("CREATE INDEX idx_hist_cid ON user_history(customer_id, recency_order)")
        cur.execute("CREATE INDEX idx_gt_cid ON ground_truth(customer_id)")

        # Store full JSON reports inside `metadata` table
        cur.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT)")
        final_report_text = report_path.read_text(encoding="utf-8")
        cur.execute(
            "INSERT INTO metadata (key, value_json) VALUES (?, ?)",
            ("final_test_report", final_report_text),
        )
        s2_v2_path = paths.stage2_v2_dir / "stage2_v2_report.json"
        if s2_v2_path.exists():
            cur.execute(
                "INSERT INTO metadata (key, value_json) VALUES (?, ?)",
                ("stage2_v2_report", s2_v2_path.read_text(encoding="utf-8")),
            )

        bundle_info = {
            "n_demo_users": int(len(users_out_df)),
            "n_warm_users": int((users_out_df["segment"] == "WARM").sum()),
            "n_cold_users": int((users_out_df["segment"] == "COLD").sum()),
            "n_showcase_users": int((users_out_df["showcase_tag"] == "showcase").sum()),
            "n_new_item_hit_users": int((users_out_df["n_new_item_hits_top10"] > 0).sum()),
            "n_recommendations": int(len(recs_out_df)),
            "n_history_rows": int(len(hist_recent)),
            "n_ground_truth_rows": int(len(gt_out_df)),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        cur.execute(
            "INSERT INTO metadata (key, value_json) VALUES (?, ?)",
            ("bundle_info", json.dumps(bundle_info, ensure_ascii=False)),
        )
        conn.commit()
        cur.execute("VACUUM")
    finally:
        conn.close()

    size_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    elapsed = round(time.time() - t0, 2)
    bundle_info["db_path"] = str(db_path)
    bundle_info["db_size_mb"] = size_mb
    bundle_info["elapsed_sec"] = elapsed

    print(
        f"\n=== DEMO BUNDLE READY: {db_path} ({size_mb} MB) in {elapsed}s ===\n"
        f"  Users={bundle_info['n_demo_users']:,} "
        f"(Warm={bundle_info['n_warm_users']:,}, Cold={bundle_info['n_cold_users']:,}, "
        f"New-Item Hits={bundle_info['n_new_item_hit_users']:,})"
    )
    return bundle_info
