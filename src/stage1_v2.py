"""Phase 2 (Step 2A) — Multi-Source Stage 1 Candidate Generation (v2).

Keeps Baseline v1 (`src/candidates.py` and `doan_processed/stage1/`) 100%
untouched for apples-to-apples comparison, and writes upgraded outputs under
`doan_processed/stage1_v2/`.

Four complementary candidate sources:
  1. M²-gp²t (Top-80, reusing saved `stage1/m2_{split}.pt` checkpoint by default)
  2. Implicit ALS Matrix Factorization (Top-30 for Warm users)
  3. Item-CF / Basket Co-occurrence Cosine Similarity (Top-30 for Warm users)
  4. Popularity 30d — Global (Top-30 Warm / Top-50 Cold) + Local store/province
     (Top-50 for Cold-start users)
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import implicit
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .candidates import (
    _eval_ranked_lists,
    _subtract_days_date_key,
    attach_binary_labels,
    compute_popularity_30d,
)
from .config import PathConfig, SplitConfig, Stage1Config, Stage1V2Config
from .m2_model import (
    M2GP2T,
    build_inference_matrices,
    score_m2_topk,
    train_m2_model,
)
from .split import get_history


def _load_or_train_m2(
    split_name: str,
    hist: pd.DataFrame,
    n_items: int,
    paths: PathConfig,
    cfg: Stage1V2Config,
    device: torch.device,
) -> Tuple[M2GP2T, float]:
    """Load saved Baseline v1 M² checkpoint if available, else train fresh."""
    v1_ckpt = paths.stage1_dir / f"m2_{split_name}.pt"
    if cfg.reuse_m2_checkpoint and v1_ckpt.exists():
        print(f"[v2:{split_name}] Reusing trained M² checkpoint: {v1_ckpt.name}")
        ckpt = torch.load(v1_ckpt, map_location=device, weights_only=False)
        model = M2GP2T(n_items=int(ckpt["n_items"]), hidden_dim=int(ckpt["hidden_dim"])).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, float(ckpt.get("gamma", 0.7))

    print(f"[v2:{split_name}] Training M²-gp²t from scratch (no reusable checkpoint found)...")
    s1_cfg = Stage1Config()
    v2_ckpt = paths.stage1_v2_dir / f"m2_{split_name}.pt"
    model, _ = train_m2_model(hist, n_items=n_items, cfg=s1_cfg, device=device, checkpoint_path=v2_ckpt)
    return model, s1_cfg.gamma


def train_and_score_als(
    hist: pd.DataFrame,
    warm_users: np.ndarray,
    n_items: int,
    cfg: Stage1V2Config,
) -> pd.DataFrame:
    """Train Implicit ALS on `hist` and retrieve Top-K candidates for `warm_users`."""
    t0 = time.time()
    all_users, user_rows = np.unique(
        hist["customer_id"].to_numpy(dtype=np.int32), return_inverse=True
    )
    items = hist["item_idx"].to_numpy(dtype=np.int32)
    ones = np.ones(len(items), dtype=np.float32)

    ui_mat = sparse.csr_matrix(
        (ones, (user_rows, items)), shape=(len(all_users), n_items), dtype=np.float32
    )
    ui_mat.sum_duplicates()
    # Log-scaled confidence prevents wholesale outliers from dominating ALS factors
    ui_mat.data = np.log1p(ui_mat.data).astype(np.float32)

    als = implicit.als.AlternatingLeastSquares(
        factors=cfg.als_factors,
        regularization=cfg.als_regularization,
        iterations=cfg.als_iterations,
        alpha=cfg.als_alpha,
        random_state=cfg.seed,
        use_gpu=False,
    )
    als.fit(ui_mat, show_progress=False)

    # Map warm_users -> row indices inside ui_mat
    pos = np.searchsorted(all_users, warm_users)
    valid = (pos < len(all_users)) & (all_users[np.minimum(pos, len(all_users) - 1)] == warm_users)
    valid_users = warm_users[valid]
    valid_rows = pos[valid].astype(np.int32)

    k = min(cfg.als_top_k, n_items)
    if len(valid_users) == 0:
        return pd.DataFrame(columns=["customer_id", "item_idx", "als_score", "als_rank"])

    rec_items, rec_scores = als.recommend(
        userid=valid_rows,
        user_items=ui_mat[valid_rows],
        N=k,
        filter_already_liked_items=False,
    )
    rec_items = np.asarray(rec_items, dtype=np.int32)
    rec_scores = np.asarray(rec_scores, dtype=np.float32)

    n_u = len(valid_users)
    out = pd.DataFrame(
        {
            "customer_id": np.repeat(valid_users, k).astype(np.int32),
            "item_idx": rec_items.ravel(),
            "als_score": rec_scores.ravel(),
            "als_rank": np.tile(np.arange(1, k + 1, dtype=np.int16), n_u),
        }
    )
    print(f"  [ALS] Trained ({cfg.als_factors}d, {cfg.als_iterations} iters) & scored {n_u:,} users in {time.time() - t0:.1f}s")
    return out


def build_and_score_itemcf(
    hist: pd.DataFrame,
    cutoff_date: int,
    warm_users: np.ndarray,
    G_inf: sparse.csr_matrix,
    n_items: int,
    cfg: Stage1V2Config,
) -> pd.DataFrame:
    """Build basket co-occurrence cosine similarity matrix & score Top-K via G_inf @ S."""
    t0 = time.time()
    start_key = _subtract_days_date_key(cutoff_date, cfg.itemcf_window_days - 1)
    recent = hist.loc[(hist["date_key"] >= start_key) & (hist["date_key"] <= cutoff_date)]
    if recent.empty:
        recent = hist

    cust = recent["customer_id"].to_numpy(dtype=np.int64)
    dkey = recent["date_key"].to_numpy(dtype=np.int64)
    items = recent["item_idx"].to_numpy(dtype=np.int32)

    cd_key = cust * np.int64(100_000_000) + dkey
    _, basket_rows = np.unique(cd_key, return_inverse=True)
    n_baskets = int(basket_rows.max()) + 1

    B = sparse.csr_matrix(
        (np.ones(len(items), dtype=np.float32), (basket_rows, items)),
        shape=(n_baskets, n_items),
        dtype=np.float32,
    )
    B.sum_duplicates()
    B.data[:] = 1.0

    # Co-occurrence C = B^T @ B with zero diagonal (focuses on cross-item transitions)
    C = (B.T @ B).tocsr()
    C.setdiag(0.0)
    C.eliminate_zeros()

    item_counts = np.asarray(B.sum(axis=0)).ravel().astype(np.float32)
    inv_sqrt = np.zeros_like(item_counts)
    nz = item_counts > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(item_counts[nz])
    D_inv = sparse.diags(inv_sqrt, dtype=np.float32)
    S = (D_inv @ C @ D_inv).tocsr()

    # Keep only top-M neighbors per item so S stays ultra-sparse & fast
    m = min(cfg.itemcf_neighbors, n_items)
    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []
    indptr, indices, data = S.indptr, S.indices, S.data
    for i in range(n_items):
        st, en = indptr[i], indptr[i + 1]
        length = en - st
        if length == 0:
            continue
        if length > m:
            sub_d = data[st:en]
            top_local = np.argpartition(-sub_d, m - 1)[:m]
            rows_list.append(np.full(m, i, dtype=np.int32))
            cols_list.append(indices[st:en][top_local])
            vals_list.append(sub_d[top_local])
        else:
            rows_list.append(np.full(length, i, dtype=np.int32))
            cols_list.append(indices[st:en])
            vals_list.append(data[st:en])

    if not rows_list or len(warm_users) == 0:
        return pd.DataFrame(columns=["customer_id", "item_idx", "itemcf_score", "itemcf_rank"])

    S_pruned = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_items, n_items),
        dtype=np.float32,
    )

    # Batched sparse scoring: G_inf @ S_pruned (no .toarray() over 27k columns!)
    n_u = len(warm_users)
    k = min(cfg.itemcf_top_k, n_items)
    cust_chunks: List[np.ndarray] = []
    item_chunks: List[np.ndarray] = []
    score_chunks: List[np.ndarray] = []
    rank_chunks: List[np.ndarray] = []

    for st in range(0, n_u, cfg.itemcf_batch_size):
        en = min(st + cfg.itemcf_batch_size, n_u)
        scores_csr = (G_inf[st:en] @ S_pruned).tocsr()
        s_indptr = scores_csr.indptr
        s_indices = scores_csr.indices
        s_data = scores_csr.data
        batch_users = warm_users[st:en]

        b_cust: List[np.ndarray] = []
        b_item: List[np.ndarray] = []
        b_score: List[np.ndarray] = []
        b_rank: List[np.ndarray] = []

        for local_i in range(len(batch_users)):
            r_st, r_en = s_indptr[local_i], s_indptr[local_i + 1]
            length = r_en - r_st
            if length == 0:
                continue
            row_vals = s_data[r_st:r_en]
            row_cols = s_indices[r_st:r_en]
            if length > k:
                top_p = np.argpartition(-row_vals, k - 1)[:k]
                top_v = row_vals[top_p]
                order = np.argsort(-top_v)
                chosen_cols = row_cols[top_p[order]]
                chosen_vals = top_v[order]
            else:
                order = np.argsort(-row_vals)
                chosen_cols = row_cols[order]
                chosen_vals = row_vals[order]
            m_len = len(chosen_cols)
            b_cust.append(np.full(m_len, batch_users[local_i], dtype=np.int32))
            b_item.append(chosen_cols.astype(np.int32))
            b_score.append(chosen_vals.astype(np.float32))
            b_rank.append(np.arange(1, m_len + 1, dtype=np.int16))

        if b_cust:
            cust_chunks.append(np.concatenate(b_cust))
            item_chunks.append(np.concatenate(b_item))
            score_chunks.append(np.concatenate(b_score))
            rank_chunks.append(np.concatenate(b_rank))

    if not cust_chunks:
        return pd.DataFrame(columns=["customer_id", "item_idx", "itemcf_score", "itemcf_rank"])

    out = pd.DataFrame(
        {
            "customer_id": np.concatenate(cust_chunks),
            "item_idx": np.concatenate(item_chunks),
            "itemcf_score": np.concatenate(score_chunks),
            "itemcf_rank": np.concatenate(rank_chunks),
        }
    )
    print(f"  [Item-CF] Built co-occurrence ({cfg.itemcf_window_days}d) & scored {n_u:,} users in {time.time() - t0:.1f}s")
    return out


def compute_local_popularity_30d(
    hist: pd.DataFrame,
    users_df: pd.DataFrame,
    cold_users: np.ndarray,
    cutoff_date: int,
    cfg: Stage1V2Config,
) -> pd.DataFrame:
    """Compute Store (`location`) & Province Popularity 30d for Cold-start users."""
    t0 = time.time()
    if len(cold_users) == 0:
        return pd.DataFrame(columns=["customer_id", "item_idx", "loc_pop_rank_30d"])

    start_key = _subtract_days_date_key(cutoff_date, cfg.pop_window_days - 1)
    recent = hist.loc[
        (hist["date_key"] >= start_key) & (hist["date_key"] <= cutoff_date),
        ["customer_id", "item_idx", "location"],
    ]
    if recent.empty:
        recent = hist[["customer_id", "item_idx", "location"]]

    k = cfg.pop_local_cold_k

    # 1. Top-K per store `location`
    loc_counts = (
        recent.groupby(["location", "item_idx"], sort=False)["customer_id"]
        .nunique()
        .reset_index(name="n_u")
        .sort_values(["location", "n_u"], ascending=[True, False])
    )
    loc_top = loc_counts.groupby("location", sort=False).head(k)
    loc_map: Dict[int, np.ndarray] = {
        int(loc): grp["item_idx"].to_numpy(dtype=np.int32)
        for loc, grp in loc_top.groupby("location", sort=False)
        if len(grp) >= cfg.pop_local_min_items
    }

    # 2. Top-K per `province` (fallback when store has too few recent items)
    user_prov = users_df[["customer_id", "province"]].drop_duplicates("customer_id")
    recent_prov = recent[["customer_id", "item_idx"]].merge(user_prov, on="customer_id", how="left")
    prov_counts = (
        recent_prov.groupby(["province", "item_idx"], observed=True, sort=False)["customer_id"]
        .nunique()
        .reset_index(name="n_u")
        .sort_values(["province", "n_u"], ascending=[True, False])
    )
    prov_top = prov_counts.groupby("province", observed=True, sort=False).head(k)
    prov_map: Dict[str, np.ndarray] = {
        str(prov): grp["item_idx"].to_numpy(dtype=np.int32)
        for prov, grp in prov_top.groupby("province", observed=True, sort=False)
    }

    # Assign store Top-K (or province fallback) to each cold user
    cold_meta = users_df.loc[
        users_df["customer_id"].isin(cold_users), ["customer_id", "location", "province"]
    ].drop_duplicates("customer_id")

    cust_chunks: List[np.ndarray] = []
    item_chunks: List[np.ndarray] = []
    rank_chunks: List[np.ndarray] = []

    # Group by (location, province) to vectorize repeat/tile instead of per-user Python loops
    for (loc, prov), grp in cold_meta.groupby(["location", "province"], observed=True, sort=False):
        top_items = loc_map.get(int(loc))
        if top_items is None:
            top_items = prov_map.get(str(prov))
        if top_items is None or len(top_items) == 0:
            continue
        u_arr = grp["customer_id"].to_numpy(dtype=np.int32)
        m_len = len(top_items)
        cust_chunks.append(np.repeat(u_arr, m_len))
        item_chunks.append(np.tile(top_items, len(u_arr)))
        rank_chunks.append(np.tile(np.arange(1, m_len + 1, dtype=np.int16), len(u_arr)))

    if not cust_chunks:
        return pd.DataFrame(columns=["customer_id", "item_idx", "loc_pop_rank_30d"])

    out = pd.DataFrame(
        {
            "customer_id": np.concatenate(cust_chunks).astype(np.int32),
            "item_idx": np.concatenate(item_chunks).astype(np.int32),
            "loc_pop_rank_30d": np.concatenate(rank_chunks).astype(np.int16),
        }
    )
    print(f"  [Local Pop 30d] Generated store/province Top-{k} for {len(cold_users):,} cold users in {time.time() - t0:.1f}s")
    return out


def merge_candidates_v2(
    warm_users: np.ndarray,
    cold_users: np.ndarray,
    m2_df: pd.DataFrame,
    als_df: pd.DataFrame,
    itemcf_df: pd.DataFrame,
    pop_df: pd.DataFrame,
    local_pop_df: pd.DataFrame,
    user_alpha_df: pd.DataFrame,
    n_items: int,
    cfg: Stage1V2Config,
) -> pd.DataFrame:
    """Memory-efficient union of all 4 Stage 1 v2 sources using int64 composite keys."""
    t0 = time.time()
    stride = np.int64(n_items + 2)

    # Expand Global Pop30d: Top-30 for Warm, Top-50 for Cold
    pop_items_all = pop_df["item_idx"].to_numpy(dtype=np.int32)
    pop_ranks_all = pop_df["pop_rank_30d"].to_numpy(dtype=np.int16)

    k_warm = min(cfg.pop_global_warm_k, len(pop_items_all))
    k_cold = min(cfg.pop_global_cold_k, len(pop_items_all))

    pop_cust = np.concatenate(
        [np.repeat(warm_users, k_warm), np.repeat(cold_users, k_cold)]
    ).astype(np.int32)
    pop_item = np.concatenate(
        [np.tile(pop_items_all[:k_warm], len(warm_users)), np.tile(pop_items_all[:k_cold], len(cold_users))]
    ).astype(np.int32)
    pop_rank = np.concatenate(
        [np.tile(pop_ranks_all[:k_warm], len(warm_users)), np.tile(pop_ranks_all[:k_cold], len(cold_users))]
    ).astype(np.int16)

    def _keys(c_arr: np.ndarray, i_arr: np.ndarray) -> np.ndarray:
        return c_arr.astype(np.int64) * stride + i_arr.astype(np.int64)

    all_key_parts = [_keys(pop_cust, pop_item)]
    for df in (m2_df, als_df, itemcf_df, local_pop_df):
        if not df.empty:
            all_key_parts.append(
                _keys(df["customer_id"].to_numpy(dtype=np.int32), df["item_idx"].to_numpy(dtype=np.int32))
            )

    uniq_keys = np.unique(np.concatenate(all_key_parts))
    del all_key_parts
    n_rows = len(uniq_keys)

    cand_cust = (uniq_keys // stride).astype(np.int32)
    cand_item = (uniq_keys % stride).astype(np.int32)

    # Pre-allocate compact typed arrays
    m2_r_hat = np.zeros(n_rows, dtype=np.float32)
    m2_p_ugp = np.zeros(n_rows, dtype=np.float32)
    m2_s_tpi = np.zeros(n_rows, dtype=np.float32)
    m2_alpha = np.full(n_rows, np.nan, dtype=np.float32)
    m2_rank = np.full(n_rows, -1, dtype=np.int16)

    als_score = np.zeros(n_rows, dtype=np.float32)
    als_rank = np.full(n_rows, -1, dtype=np.int16)

    itemcf_score = np.zeros(n_rows, dtype=np.float32)
    itemcf_rank = np.full(n_rows, -1, dtype=np.int16)

    pop_rank_30d = np.full(n_rows, -1, dtype=np.int16)
    loc_pop_rank_30d = np.full(n_rows, -1, dtype=np.int16)

    from_m2 = np.zeros(n_rows, dtype=np.int8)
    from_als = np.zeros(n_rows, dtype=np.int8)
    from_itemcf = np.zeros(n_rows, dtype=np.int8)
    from_pop = np.zeros(n_rows, dtype=np.int8)
    from_local_pop = np.zeros(n_rows, dtype=np.int8)

    # Scatter Global Pop
    p_pos = np.searchsorted(uniq_keys, _keys(pop_cust, pop_item))
    pop_rank_30d[p_pos] = pop_rank
    from_pop[p_pos] = 1
    del pop_cust, pop_item, pop_rank, p_pos

    # Scatter M²
    if not m2_df.empty:
        pos = np.searchsorted(
            uniq_keys,
            _keys(m2_df["customer_id"].to_numpy(dtype=np.int32), m2_df["item_idx"].to_numpy(dtype=np.int32)),
        )
        m2_r_hat[pos] = m2_df["m2_r_hat"].to_numpy(dtype=np.float32)
        m2_p_ugp[pos] = m2_df["m2_p_ugp"].to_numpy(dtype=np.float32)
        m2_s_tpi[pos] = m2_df["m2_s_tpi"].to_numpy(dtype=np.float32)
        m2_rank[pos] = m2_df["m2_rank"].to_numpy(dtype=np.int16)
        from_m2[pos] = 1
        del pos

    # Fill user-level m2_alpha for ALL candidates of warm users
    if not user_alpha_df.empty:
        ua_sorted = user_alpha_df.sort_values("customer_id")
        ua_keys = ua_sorted["customer_id"].to_numpy(dtype=np.int32)
        ua_vals = ua_sorted["m2_alpha"].to_numpy(dtype=np.float32)
        u_pos = np.searchsorted(ua_keys, cand_cust)
        in_b = u_pos < len(ua_keys)
        matched = np.zeros(n_rows, dtype=bool)
        matched[in_b] = ua_keys[u_pos[in_b]] == cand_cust[in_b]
        m2_alpha[matched] = ua_vals[u_pos[matched]]

    # Scatter ALS
    if not als_df.empty:
        pos = np.searchsorted(
            uniq_keys,
            _keys(als_df["customer_id"].to_numpy(dtype=np.int32), als_df["item_idx"].to_numpy(dtype=np.int32)),
        )
        als_score[pos] = als_df["als_score"].to_numpy(dtype=np.float32)
        als_rank[pos] = als_df["als_rank"].to_numpy(dtype=np.int16)
        from_als[pos] = 1
        del pos

    # Scatter Item-CF
    if not itemcf_df.empty:
        pos = np.searchsorted(
            uniq_keys,
            _keys(itemcf_df["customer_id"].to_numpy(dtype=np.int32), itemcf_df["item_idx"].to_numpy(dtype=np.int32)),
        )
        itemcf_score[pos] = itemcf_df["itemcf_score"].to_numpy(dtype=np.float32)
        itemcf_rank[pos] = itemcf_df["itemcf_rank"].to_numpy(dtype=np.int16)
        from_itemcf[pos] = 1
        del pos

    # Scatter Local Pop 30d
    if not local_pop_df.empty:
        pos = np.searchsorted(
            uniq_keys,
            _keys(
                local_pop_df["customer_id"].to_numpy(dtype=np.int32),
                local_pop_df["item_idx"].to_numpy(dtype=np.int32),
            ),
        )
        loc_pop_rank_30d[pos] = local_pop_df["loc_pop_rank_30d"].to_numpy(dtype=np.int16)
        from_local_pop[pos] = 1
        del pos

    num_sources = (from_m2 + from_als + from_itemcf + from_pop + from_local_pop).astype(np.int8)

    merged = pd.DataFrame(
        {
            "customer_id": cand_cust,
            "item_idx": cand_item,
            "m2_r_hat": m2_r_hat,
            "m2_p_ugp": m2_p_ugp,
            "m2_s_tpi": m2_s_tpi,
            "m2_alpha": m2_alpha,
            "m2_rank": m2_rank,
            "als_score": als_score,
            "als_rank": als_rank,
            "itemcf_score": itemcf_score,
            "itemcf_rank": itemcf_rank,
            "pop_rank_30d": pop_rank_30d,
            "loc_pop_rank_30d": loc_pop_rank_30d,
            "from_m2": from_m2,
            "from_als": from_als,
            "from_itemcf": from_itemcf,
            "from_pop": from_pop,
            "from_local_pop": from_local_pop,
            "num_sources": num_sources,
        }
    )
    print(f"  [Merge v2] Unified {n_rows:,} candidate rows in {time.time() - t0:.1f}s")
    return merged


def _eval_v2_pool(
    candidates: pd.DataFrame,
    labels_df: pd.DataFrame,
    warm_set: set[int],
    n_catalog_items: int,
) -> Dict[str, Any]:
    """Compute Stage 1 v2 pool recall, exclusive per-source hits, imbalance, and coverage."""
    gt_counts = labels_df.set_index("customer_id")["n_items"].astype(np.float64)
    user_hits = candidates.groupby("customer_id", sort=False)["label"].sum()
    user_cands = candidates.groupby("customer_id", sort=False)["label"].size()

    eval_df = pd.DataFrame({"n_gt": gt_counts}).join(
        pd.DataFrame({"n_hits": user_hits, "n_cands": user_cands}), how="left"
    )
    eval_df["n_hits"] = eval_df["n_hits"].fillna(0.0)
    eval_df["n_cands"] = eval_df["n_cands"].fillna(0.0)
    eval_df = eval_df.loc[eval_df["n_gt"] > 0]
    eval_df["recall"] = eval_df["n_hits"] / eval_df["n_gt"]
    eval_df["hit_any"] = (eval_df["n_hits"] > 0).astype(np.float64)
    eval_df["is_warm"] = eval_df.index.isin(warm_set)

    def _stats(sub: pd.DataFrame) -> Dict[str, float]:
        if sub.empty:
            return {"n_users": 0, "pool_recall": 0.0, "hit_rate": 0.0, "avg_candidates": 0.0}
        return {
            "n_users": int(len(sub)),
            "pool_recall": round(float(sub["recall"].mean()), 5),
            "hit_rate": round(float(sub["hit_any"].mean()), 5),
            "avg_candidates": round(float(sub["n_cands"].mean()), 2),
        }

    pos = candidates.loc[candidates["label"] == 1]
    n_pos = int(len(pos))
    n_total = int(len(candidates))

    src_cols = ["from_m2", "from_als", "from_itemcf", "from_pop", "from_local_pop"]
    src_breakdown: Dict[str, Dict[str, Any]] = {}
    for col in src_cols:
        other_sum = pos[[c for c in src_cols if c != col]].sum(axis=1)
        total_hits = int((pos[col] == 1).sum())
        unique_hits = int(((pos[col] == 1) & (other_sum == 0)).sum())
        src_breakdown[col] = {
            "total_hits": total_hits,
            "total_hit_share": round(total_hits / max(n_pos, 1), 4),
            "unique_hits": unique_hits,
            "unique_hit_share": round(unique_hits / max(n_pos, 1), 4),
        }

    merged_unique_items = int(candidates["item_idx"].nunique())
    return {
        "all": _stats(eval_df),
        "warm": _stats(eval_df.loc[eval_df["is_warm"]]),
        "cold": _stats(eval_df.loc[~eval_df["is_warm"]]),
        "total_candidate_rows": n_total,
        "positive_rows": n_pos,
        "positive_rate": round(n_pos / max(n_total, 1), 5),
        "neg_per_pos_ratio": round((n_total - n_pos) / max(n_pos, 1), 2),
        "source_breakdown": src_breakdown,
        "catalog_coverage": {
            "merged_unique_items": merged_unique_items,
            "total_catalog_items": int(n_catalog_items),
            "merged_coverage_rate": round(merged_unique_items / max(n_catalog_items, 1), 4),
        },
    }


def run_stage1_v2_for_split(
    split_name: str,
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    cfg: Optional[Stage1V2Config] = None,
    device: Optional[torch.device] = None,
    evaluate_labels: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run Phase 2 (Step 2A) multi-source Stage 1 for a split and compare against v1."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    cfg = cfg or Stage1V2Config()
    paths.ensure_dirs()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    window = split_cfg.get(split_name)
    if evaluate_labels is None:
        evaluate_labels = split_name != "test"

    t_start = time.time()
    print(f"\n================ STAGE 1 v2 (4 SOURCES): '{split_name.upper()}' ================")
    print(f"Input history: [{window.hist_start} -> {window.hist_end}] | Device={device}")

    purchases = pd.read_parquet(
        paths.purchases_clean_path, columns=["customer_id", "item_idx", "date_key", "location"]
    )
    users_df = pd.read_parquet(
        paths.users_clean_path, columns=["customer_id", "location", "province"]
    )
    with open(paths.id_mappings_path, "rb") as f:
        n_items = int(pickle.load(f)["n_items"])

    labels_df = pd.read_parquet(paths.splits_dir / f"{split_name}_labels.parquet")
    target_customers = np.unique(labels_df["customer_id"].to_numpy(dtype=np.int32))
    hist = get_history(purchases, split_name, split_cfg)
    del purchases

    # 1. Source 1: M²-gp²t Top-80 (reusing saved v1 checkpoint)
    model, gamma = _load_or_train_m2(split_name, hist, n_items, paths, cfg, device)
    warm_users, P_inf, G_inf, user_n_baskets = build_inference_matrices(
        hist=hist, target_customers=target_customers, n_items=n_items, gamma=gamma
    )
    warm_set = set(int(u) for u in warm_users)
    cold_users = target_customers[~np.isin(target_customers, warm_users)]
    print(f"  Target users: {len(target_customers):,} (Warm={len(warm_users):,}, Cold={len(cold_users):,})")

    t_m2 = time.time()
    m2_df, user_alpha_df = score_m2_topk(
        model=model,
        warm_users=warm_users,
        P_inf=P_inf,
        G_inf=G_inf,
        user_n_baskets=user_n_baskets,
        top_k=cfg.m2_top_k,
        batch_size=cfg.infer_batch_size,
        device=device,
    )
    print(f"  [M²-gp²t] Scored Top-{cfg.m2_top_k} for {len(warm_users):,} warm users in {time.time() - t_m2:.1f}s")
    del model, P_inf

    # 2. Source 2: Implicit ALS Top-30
    als_df = train_and_score_als(hist, warm_users, n_items=n_items, cfg=cfg)

    # 3. Source 3: Item-CF Basket Co-occurrence Top-30
    itemcf_df = build_and_score_itemcf(
        hist, cutoff_date=window.cutoff_date, warm_users=warm_users, G_inf=G_inf, n_items=n_items, cfg=cfg
    )
    del G_inf

    # 4. Source 4: Popularity 30d (Global + Local store/province for Cold-start)
    pop_df = compute_popularity_30d(
        hist,
        cutoff_date=window.cutoff_date,
        window_days=cfg.pop_window_days,
        top_k=max(cfg.pop_global_warm_k, cfg.pop_global_cold_k),
    )
    local_pop_df = compute_local_popularity_30d(
        hist, users_df=users_df, cold_users=cold_users, cutoff_date=window.cutoff_date, cfg=cfg
    )
    del hist, users_df

    # 5. Merge all 4 sources
    candidates = merge_candidates_v2(
        warm_users=warm_users,
        cold_users=cold_users,
        m2_df=m2_df,
        als_df=als_df,
        itemcf_df=itemcf_df,
        pop_df=pop_df,
        local_pop_df=local_pop_df,
        user_alpha_df=user_alpha_df,
        n_items=n_items,
        cfg=cfg,
    )
    if evaluate_labels:
        candidates = attach_binary_labels(candidates, labels_df)

    # Save v2 artifacts under `doan_processed/stage1_v2/` (v1 untouched!)
    cand_path = paths.stage1_v2_dir / f"{split_name}_candidates.parquet"
    alpha_path = paths.stage1_v2_dir / f"{split_name}_user_alpha.parquet"
    pop_path = paths.stage1_v2_dir / f"{split_name}_pop30d.parquet"
    candidates.to_parquet(cand_path, index=False, compression=cfg.parquet_compression)
    user_alpha_df.to_parquet(alpha_path, index=False, compression=cfg.parquet_compression)
    pop_df.to_parquet(pop_path, index=False, compression=cfg.parquet_compression)

    report: Dict[str, Any] = {
        "version": "stage1_v2",
        "split": split_name,
        "input_period": f"{window.hist_start} -> {window.hist_end}",
        "config": {
            "m2_top_k": cfg.m2_top_k,
            "als_factors": cfg.als_factors,
            "als_top_k": cfg.als_top_k,
            "itemcf_window_days": cfg.itemcf_window_days,
            "itemcf_top_k": cfg.itemcf_top_k,
            "pop_global_warm_k": cfg.pop_global_warm_k,
            "pop_global_cold_k": cfg.pop_global_cold_k,
            "pop_local_cold_k": cfg.pop_local_cold_k,
        },
        "artifacts": {
            "candidates": str(cand_path),
            "user_alpha": str(alpha_path),
            "pop30d": str(pop_path),
        },
    }

    if evaluate_labels:
        print(f"  [Eval] Evaluating Stage 1 v2 pool & individual sources...")
        pop_items = pop_df["item_idx"].to_numpy(dtype=np.int32)

        def _df_to_recs(df: pd.DataFrame) -> Dict[int, List[int]]:
            if df.empty:
                return {}
            c_arr = df["customer_id"].to_numpy(dtype=np.int32)
            i_arr = df["item_idx"].to_numpy(dtype=np.int32)
            is_new = np.empty(len(c_arr), dtype=bool)
            is_new[0] = True
            is_new[1:] = c_arr[1:] != c_arr[:-1]
            starts = np.flatnonzero(is_new)
            ends = np.append(starts[1:], len(c_arr))
            c_list = c_arr.tolist()
            i_list = i_arr.tolist()
            return {c_list[st]: i_list[st:en] for st, en in zip(starts.tolist(), ends.tolist())}

        als_metrics = _eval_ranked_lists(labels_df, _df_to_recs(als_df), pop_items, warm_set, ks=(10, 30))
        itemcf_metrics = _eval_ranked_lists(labels_df, _df_to_recs(itemcf_df), pop_items, warm_set, ks=(10, 30))
        m2_80_metrics = _eval_ranked_lists(labels_df, _df_to_recs(m2_df), pop_items, warm_set, ks=(10, 50, 80))
        pool_v2 = _eval_v2_pool(candidates, labels_df, warm_set, n_catalog_items=n_items)

        # Compare directly against saved Baseline v1 report (if available)
        v1_report_path = paths.stage1_dir / f"{split_name}_stage1_report.json"
        v1_pool: Dict[str, Any] = {}
        delta_vs_v1: Dict[str, float] = {}
        if v1_report_path.exists():
            with open(v1_report_path, "r", encoding="utf-8") as f:
                v1_rep = json.load(f)
            v1_pool = v1_rep.get("benchmarks", {}).get("stage1_merged_pool", {})
            if v1_pool:
                delta_vs_v1 = {
                    "pool_recall_all": round(pool_v2["all"]["pool_recall"] - v1_pool["all"]["pool_recall"], 5),
                    "pool_recall_warm": round(pool_v2["warm"]["pool_recall"] - v1_pool["warm"]["pool_recall"], 5),
                    "pool_recall_cold": round(pool_v2["cold"]["pool_recall"] - v1_pool["cold"]["pool_recall"], 5),
                    "hit_rate_all": round(pool_v2["all"]["hit_rate"] - v1_pool["all"]["hit_rate"], 5),
                    "avg_candidates_all": round(pool_v2["all"]["avg_candidates"] - v1_pool["all"]["avg_candidates"], 2),
                }

        report["benchmarks"] = {
            "source_m2_top80": m2_80_metrics,
            "source_als_top30": als_metrics,
            "source_itemcf_top30": itemcf_metrics,
            "stage1_v2_merged_pool": pool_v2,
            "stage1_v1_merged_pool": v1_pool,
        }
        report["delta_vs_v1"] = delta_vs_v1

        print(f"\n=== STAGE 1 v2 SUMMARY ({split_name.upper()}) ===")
        print(f"  ALS Top-30     | R@10={als_metrics['all']['recall@10']:.4f} | R@30={als_metrics['all']['recall@30']:.4f} (Warm R@30={als_metrics['warm']['recall@30']:.4f})")
        print(f"  Item-CF Top-30 | R@10={itemcf_metrics['all']['recall@10']:.4f} | R@30={itemcf_metrics['all']['recall@30']:.4f} (Warm R@30={itemcf_metrics['warm']['recall@30']:.4f})")
        print(f"  M² Top-80      | R@10={m2_80_metrics['all']['recall@10']:.4f} | R@80={m2_80_metrics['all']['recall@80']:.4f} (Warm R@80={m2_80_metrics['warm']['recall@80']:.4f})")
        d_str = (
            f" | vs v1: All {delta_vs_v1['pool_recall_all']:+.4f}, "
            f"Warm {delta_vs_v1['pool_recall_warm']:+.4f}, Cold {delta_vs_v1['pool_recall_cold']:+.4f}"
            if delta_vs_v1
            else ""
        )
        print(
            f"  Merged v2      | PoolRecall={pool_v2['all']['pool_recall']:.4f} "
            f"(Warm={pool_v2['warm']['pool_recall']:.4f}, Cold={pool_v2['cold']['pool_recall']:.4f}) "
            f"| AvgCands={pool_v2['all']['avg_candidates']:.1f} | PosRate={pool_v2['positive_rate']:.4%}{d_str}"
        )

    report["total_elapsed_sec"] = round(time.time() - t_start, 2)
    report_path = paths.stage1_v2_dir / f"{split_name}_stage1_v2_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved Stage 1 v2 report to: {report_path} ({report['total_elapsed_sec']}s)")
    return report
